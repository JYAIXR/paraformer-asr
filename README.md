# paraformer-asr

中文 ASR 整合包：Paraformer-zh（BiCif ONNX 量化版）+ funasr-onnx + onnxruntime，
**不装 PyTorch**，输出文本 + 逐字时间戳。代码进仓，模型四件套（258 MB）
安装脚本从 ModelScope 官方源下载并逐文件验 sha256（钉死版本内容）。

## 安装

```bash
git clone https://github.com/JYAIXR/paraformer-asr
cd paraformer-asr
python3 install.py            # 建 ./.venv、装钉版依赖、下载模型、冒烟转写（需 Python 3.10–3.12）
```

一条命令装完；任何一步失败都非零退出报错，不静默。装完离线可用。
只验模型完整性：`python3 install.py --verify-only --model-dir model-bicif`。

venv 落盘约 230 MB + 模型 258 MB（Linux x86_64 实测；macOS 13 arm64 钉版已备、未实测，其余平台未验）。`funasr-onnx` 以
`--no-deps` 安装：它声明的 librosa 只用于文件路径加载，本包只喂 ndarray，
用一个会抛错的 stub 顶替，避免拉入 librosa/numba/scikit-learn 全家桶。
macOS 13 的 onnxruntime 钉 1.23.2（≥1.24 无 macOS 13 wheel），Linux 用 1.32.0，
平台标记在 `requirements.lock`。

## 用法

子进程 CLI（推荐：与宿主进程完全隔离，不污染宿主的 librosa/版本地基）：

```bash
.venv/bin/python paraformer_asr.py line.wav --model-dir model-bicif
# {"text": "今天我们来聊聊怎么做短视频", "chars": [{"ch": "今", "start_ms": 90,
#  "end_ms": 210}, ...], "tokens": [...], "gated": false, "rms_dbfs": -18.2}
```

库调用（注意：会往宿主进程注入 librosa stub，宿主之后再 import librosa
会拿到 stub——要么先 import 真 librosa，要么用上面的子进程 CLI；且应在
本包 .venv 的 Python 里跑）：

```python
from paraformer_asr import ParaformerASR
asr = ParaformerASR("model-bicif")          # threads=1, gate_dbfs=-35
result = asr.transcribe("line.wav")          # 或 ndarray + sample_rate=
result["text"], result["chars"]              # 逐字 [{ch, start_ms, end_ms}]
```

内置三件从验证里得来的处理：

- **关 dither**：WavFrontend 默认 dither=1.0，同一音频重跑结果会翻转，强制关死。
- **英文 token 时间戳均分展开**：`VIP` 这类多字 token 只有一个时间段，
  均分到每个字符，逐字对齐不缺段。
- **能量门 -35 dBFS**：整段静音/纯音乐时模型会吐垃圾字，低于门直接返回空
  （`gated: true`）。只挡近静音段，不做人声/BGM 分离。

时间戳比 faster-whisper 词级时间戳系统性晚中位约 50 ms（小样本实测、分布宽，p90 达 +250 ms 以上，-50 只是中位平移），需要对齐 whisper
口径时传 `ts_offset_ms=-50`（CLI `--ts-offset-ms -50`），默认 0 用模型原始时间。

## 与 whisper 的分工

中文配音回听、逐字对齐走本包，QA 干净段走本包、混音段影子验证后定；英文参考片转写留 faster-whisper
（本模型只覆盖普通话）。三轮双跑验证（2026-12-23，生产判定口径：
无漏字无多字 + 拼音音错率 ≤0.1，单线程）Paraformer vs faster-whisper small int8：

| 样本 | 好遍通过 | CER | 逐字对齐匹配 | 速度 |
|---|---|---|---|---|
| AISHELL-1 真人 349 句 | 95.7% vs 75.4% | 1.7% vs 10.0% | 98.3% vs 88.5% | ~14× |
| Fish s3-pro-free 配音 120 句（单音色） | 99.2% vs 87.5% | 0.7% vs 3.2% | 98.2% vs 93.0% | ~15× |
| piper 合成 350 句 | 81.7% vs 64.3% | — | 94.5% vs 86.8% | ~17× |

坏遍（念错/吞字）检出无可测差异（Fish 20/40 vs 18/40；piper 轮 60% vs 64% 略输）；单字念错两边都
抓不住，靠文案侧易错字清单定向复核。已知边界：AISHELL 是朗读体且可能与训练分布同源，真人数字是上界；
Fish/piper 均为单音色；成片 BGM 混音段 QA 未验，接入方先影子并行。
输出无标点、无 ITN（数字为汉字读法）；长音频不切段，整段喂入；
非 16 kHz 输入走线性插值重采样（无抗混叠），精度未验，建议外部先转 16 kHz；
安静人声（整段 RMS < -35 dBFS）会被能量门整段吞掉。

## 模型来源与许可证

模型四件套来自 ModelScope
`iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx`
（阿里达摩院 FunASR / Paraformer，BiCif 版带逐字时间戳；同名普通仓无时间戳，
不要混用），模型卡许可证 Apache-2.0，字节未改动，见 NOTICE。
本包代码 MIT，见 LICENSE。`smoke.wav` 为 piper 合成的冒烟句
「今天我们来聊聊怎么做短视频」。
