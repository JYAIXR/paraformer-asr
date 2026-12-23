#!/usr/bin/env python3
"""Install paraformer: venv + pinned deps + verified model + smoke.

    python3 install.py                # ./.venv + ./model-bicif
    python3 install.py --venv DIR --model-dir DIR
    python3 install.py --verify-only --model-dir DIR   # sha256 check only

Every step fails loudly (non-zero exit); nothing is silently skipped.
Model files are downloaded from ModelScope (official origin) and each is
verified against its pinned sha256. Requires Python 3.10-3.12.
"""

import argparse
import hashlib
import os
import subprocess
import sys
import tarfile
import urllib.request

VERSION = "v0.1.0"
REPO = "JYAIXR/paraformer-asr"
ASSET = f"paraformer-model-bicif-{VERSION}.tar.gz"
MODELSCOPE_BASE = ("https://modelscope.cn/models/iic/"
                   "speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-"
                   "common-vocab8404-onnx/resolve/master")
ASSET_SHA256 = "4739b35ad691d76bf9eeed317bfc12ddb85aac0520a05e25c7b916163e11fb47"
MODEL_FILES = {
    "model_quant.onnx":
        "80fa5c8a87f5ae77ea2dc233ad220b9415343c8681d538e59f019f2acc837694",
    "config.yaml":
        "4f35265cc3c6dd906a2668b62847183e441310d82df6438bace9b8f6dab3bf7d",
    "am.mvn":
        "29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5",
    "tokens.json":
        "2b20c2b12572d682afff84ce1c8d560f67b8b32a4c1f21567411d141ed352127",
}
FUNASR_ONNX = "funasr-onnx==0.4.13"  # installed --no-deps; see README
HERE = os.path.dirname(os.path.abspath(__file__))


def fail(msg):
    print(f"install: ERROR: {msg}", file=sys.stderr)
    raise SystemExit(1)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_model(model_dir):
    for name, want in MODEL_FILES.items():
        path = os.path.join(model_dir, name)
        if not os.path.isfile(path):
            fail(f"model file missing: {path}")
        got = sha256_of(path)
        if got != want:
            fail(f"sha256 mismatch for {name}: got {got}, want {want}")
    print(f"install: model sha256 verified ({len(MODEL_FILES)} files)")


def run(cmd):
    print("install: +", " ".join(cmd))
    r = subprocess.run(cmd)
    if r.returncode != 0:
        fail(f"command failed ({r.returncode}): {' '.join(cmd)}")


def venv_python(venv):
    if os.name == "nt":
        return os.path.join(venv, "Scripts", "python.exe")
    return os.path.join(venv, "bin", "python")


def install_deps(venv):
    py = venv_python(venv)
    if not os.path.isfile(py):
        run([sys.executable, "-m", "venv", venv])
    # funasr-onnx declares librosa et al.; we stub librosa (ndarray input
    # only), so install it without deps and pin the real deps ourselves.
    run([py, "-m", "pip", "install", "--no-deps", FUNASR_ONNX])
    run([py, "-m", "pip", "install", "-r",
         os.path.join(HERE, "requirements.lock")])


def install_model(model_dir, asset_path=None):
    if all(os.path.isfile(os.path.join(model_dir, n))
           and sha256_of(os.path.join(model_dir, n)) == MODEL_FILES[n]
           for n in MODEL_FILES):
        verify_model(model_dir)
        return
    os.makedirs(model_dir, exist_ok=True)
    tar_path = asset_path
    if tar_path is None:
        # Primary source: the four files from ModelScope (official origin),
        # each verified against its pinned sha256 below.
        for name, want in MODEL_FILES.items():
            dest = os.path.join(model_dir, name)
            if os.path.isfile(dest) and sha256_of(dest) == want:
                continue
            url = f"{MODELSCOPE_BASE}/{name}"
            part = dest + ".part"
            print(f"install: downloading {url}")
            try:
                with urllib.request.urlopen(url, timeout=60) as resp, \
                        open(part, "wb") as f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
            except Exception as e:  # noqa: BLE001 - report and stop
                fail(f"download failed for {name} ({e}); fetch the four "
                     "model files manually from ModelScope "
                     "iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-"
                     "common-vocab8404-onnx into "
                     f"{model_dir}, then re-run")
            if sha256_of(part) != want:
                os.remove(part)
                fail(f"sha256 mismatch after download for {name}; "
                     "partial file removed, re-run to retry")
            os.replace(part, dest)
        verify_model(model_dir)
        return
    got = sha256_of(tar_path)
    if got != ASSET_SHA256:
        fail(f"asset sha256 mismatch: got {got}, want {ASSET_SHA256}")
    with tarfile.open(tar_path, "r:gz") as tar:
        names = tar.getnames()
        unexpected = [n for n in names if os.path.basename(n) not in MODEL_FILES]
        if unexpected:
            fail(f"unexpected files in asset: {unexpected}")
        for member in tar.getmembers():
            if not member.isfile():
                fail(f"non-file member in asset: {member.name}")
            member.name = os.path.basename(member.name)
            tar.extract(member, model_dir, filter="data")
    verify_model(model_dir)


def smoke(venv, model_dir):
    py = venv_python(venv)
    wav = os.path.join(HERE, "smoke.wav")
    if not os.path.isfile(wav):  # repo ships smoke.wav.b64 (text-only push)
        import base64
        with open(wav + ".b64", "rb") as f:
            data = base64.b64decode(f.read())
        with open(wav, "wb") as f:
            f.write(data)
    out = subprocess.run(
        [py, os.path.join(HERE, "paraformer_asr.py"),
         wav, "--model-dir", model_dir],
        capture_output=True, text=True)
    if out.returncode != 0:
        fail(f"smoke transcription failed:\n{out.stderr.strip()}")
    import json
    result = json.loads(out.stdout.strip().splitlines()[-1])
    chars = result.get("chars") or []
    if result.get("text") != "今天我们来聊聊怎么做短视频" or not chars:
        fail(f"smoke transcription empty: {result}")
    if any(c["end_ms"] < c["start_ms"] for c in chars):
        fail(f"smoke timestamps malformed: {chars}")
    print(f"install: smoke OK text={result['text']!r} "
          f"chars={len(chars)} first={chars[0]} last={chars[-1]}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--venv", default=os.path.join(HERE, ".venv"))
    ap.add_argument("--model-dir", default=os.path.join(HERE, "model-bicif"))
    ap.add_argument("--asset", default=None,
                    help="local model tarball instead of downloading")
    ap.add_argument("--verify-only", action="store_true",
                    help="only verify model sha256, install nothing")
    ap.add_argument("--skip-smoke", action="store_true")
    args = ap.parse_args(argv)
    if not (3, 10) <= sys.version_info[:2] <= (3, 12):
        fail(f"Python {sys.version_info.major}.{sys.version_info.minor} "
             "unsupported; use Python 3.10-3.12 (pinned deps have no "
             "wheels outside that window)")
    if args.verify_only:
        verify_model(args.model_dir)
        return 0
    install_deps(args.venv)
    install_model(args.model_dir, args.asset)
    if not args.skip_smoke:
        smoke(args.venv, args.model_dir)
    print("install: done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
