#!/usr/bin/env python3
"""Paraformer-zh (BiCif ONNX) Chinese ASR with per-character timestamps.

No PyTorch: funasr-onnx + onnxruntime only. The model directory must contain
the four files from the release asset (model_quant.onnx, config.yaml, am.mvn,
tokens.json); run install.py to fetch and verify them.

Library use:
    from paraformer_asr import ParaformerASR
    asr = ParaformerASR("model-bicif")
    result = asr.transcribe("line.wav")
    # {"text": str, "chars": [{"ch","start_ms","end_ms"}...],
    #  "tokens": [{"token","start_ms","end_ms"}...], "gated": bool}

CLI use (subprocess isolation, recommended when the host process imports a
real librosa or pins conflicting versions):
    python paraformer_asr.py line.wav --model-dir model-bicif
    # prints one JSON object to stdout

Notes baked in from validation (2026-12-23):
- WavFrontend dither is forced to 0: the default (1.0) makes the same audio
  transcribe non-deterministically across runs.
- Multi-character tokens (e.g. an English word like "VIP") carry one
  timestamp span; it is expanded evenly across the token's characters so
  per-character alignment never sees a missing span.
- Whole-segment energy gate at -35 dBFS RMS: silence / music-only segments
  otherwise produce garbage insertions. The gate only blocks near-silent
  segments; it does not separate speech from loud BGM.
- Timestamps run a median ~50 ms later than faster-whisper word timestamps
  on the same audio; pass ts_offset_ms=-50 if you need whisper-aligned
  timing. Default is 0 (raw model timing).
"""

import argparse
import json
import math
import os
import sys
import types

DEFAULT_GATE_DBFS = -35.0


def _install_librosa_stub():
    """funasr_onnx imports librosa at module load but only uses librosa.load
    for file-path inputs. We always feed ndarrays, so a stub suffices and
    avoids pulling librosa/numba/scikit-learn (~345 MB) into the venv.

    The stub's load() raises instead of silently returning wrong-rate audio.
    If a real librosa is already imported by the host, it is left untouched.
    For full isolation from host imports, use the CLI in a subprocess.
    """
    if "librosa" in sys.modules:
        return
    stub = types.ModuleType("librosa")

    def _load(*args, **kwargs):
        raise RuntimeError(
            "librosa stub: file loading is disabled in paraformer; "
            "pass an ndarray or a wav path to ParaformerASR.transcribe()"
        )

    stub.load = _load
    sys.modules["librosa"] = stub


def _read_wav_16k(path):
    import numpy as np
    import soundfile as sf

    data, rate = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return _to_16k(data, rate)


def _to_16k(data, rate):
    import numpy as np

    data = np.asarray(data, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if rate != 16000:
        n = int(len(data) * 16000 / rate)
        if n <= 0:
            return data[:0]
        data = np.interp(
            np.linspace(0, len(data) - 1, n), np.arange(len(data)), data
        ).astype("float32")
    return data


def expand_tokens(tokens, timestamps, ts_offset_ms=0):
    """Align tokens to timestamp spans; expand multi-char tokens evenly.

    Returns (chars, token_rows). If counts disagree, timestamps are mapped
    proportionally instead of zipping blindly (which silently drops spans).
    """
    token_rows = []
    chars = []
    n_tok, n_ts = len(tokens), len(timestamps)
    for i, tok in enumerate(tokens):
        if n_ts == 0:
            start = end = 0
        elif n_tok == n_ts:
            start, end = timestamps[i]
        else:
            j = min(n_ts - 1, int(i * n_ts / max(n_tok, 1)))
            start, end = timestamps[j]
        start = max(0, int(start) + ts_offset_ms)
        end = max(start, int(end) + ts_offset_ms)
        token_rows.append({"token": tok, "start_ms": start, "end_ms": end})
        if len(tok) <= 1:
            chars.append({"ch": tok, "start_ms": start, "end_ms": end})
        else:
            step = (end - start) / len(tok)
            for k, ch in enumerate(tok):
                cs = int(round(start + k * step))
                ce = int(round(start + (k + 1) * step))
                chars.append({"ch": ch, "start_ms": cs, "end_ms": max(cs, ce)})
    return chars, token_rows


class ParaformerASR:
    def __init__(self, model_dir, threads=1, gate_dbfs=DEFAULT_GATE_DBFS,
                 ts_offset_ms=0):
        if not os.path.isdir(model_dir):
            raise FileNotFoundError(
                f"model dir not found: {model_dir} (run install.py first)")
        for name in ("model_quant.onnx", "config.yaml", "am.mvn", "tokens.json"):
            if not os.path.isfile(os.path.join(model_dir, name)):
                raise FileNotFoundError(
                    f"model file missing: {os.path.join(model_dir, name)}")
        _install_librosa_stub()
        from funasr_onnx import Paraformer

        self._model = Paraformer(
            model_dir, batch_size=1, device_id=-1, quantize=True,
            intra_op_num_threads=threads)
        # Determinism: default dither=1.0 flips results between runs.
        self._model.frontend.opts.frame_opts.dither = 0.0
        self.gate_dbfs = gate_dbfs
        self.ts_offset_ms = ts_offset_ms

    def transcribe(self, audio, sample_rate=16000):
        """audio: wav path (str) or mono/stereo float ndarray."""
        import numpy as np

        if isinstance(audio, (str, os.PathLike)):
            data = _read_wav_16k(str(audio))
        else:
            data = _to_16k(audio, sample_rate)
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if len(data) == 0:
            return {"text": "", "chars": [], "tokens": [], "gated": True,
                    "rms_dbfs": None}
        if not np.all(np.isfinite(data)):
            raise ValueError("audio contains NaN/Inf samples")
        if float(np.max(np.abs(data))) > 1.5:
            raise ValueError(
                "audio amplitude > 1.5; expected float in [-1, 1] "
                "(int16 PCM must be scaled by 1/32768 first)")
        rms = float(np.sqrt(np.mean(data.astype(np.float64) ** 2)))
        dbfs = 20 * math.log10(rms + 1e-12)
        if dbfs < self.gate_dbfs:
            return {"text": "", "chars": [], "tokens": [], "gated": True,
                    "rms_dbfs": round(dbfs, 1)}
        out = self._model(data)
        row = out[0] if out else {}
        preds = row.get("preds", "")
        if isinstance(preds, tuple):
            preds = preds[0]
        tokens = [t for t in str(preds).split(" ") if t]
        timestamps = row.get("timestamp") or []
        chars, token_rows = expand_tokens(tokens, timestamps,
                                          self.ts_offset_ms)
        return {"text": "".join(tokens), "chars": chars,
                "tokens": token_rows, "gated": False,
                "rms_dbfs": round(dbfs, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Paraformer-zh ASR (JSON out)")
    ap.add_argument("wav", help="input wav file")
    ap.add_argument("--model-dir", default=os.environ.get(
        "PARAFORMER_MODEL_DIR", "model-bicif"))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--gate-dbfs", type=float, default=DEFAULT_GATE_DBFS)
    ap.add_argument("--ts-offset-ms", type=int, default=0)
    args = ap.parse_args(argv)
    asr = ParaformerASR(args.model_dir, threads=args.threads,
                        gate_dbfs=args.gate_dbfs,
                        ts_offset_ms=args.ts_offset_ms)
    result = asr.transcribe(args.wav)
    json.dump(result, sys.stdout, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
