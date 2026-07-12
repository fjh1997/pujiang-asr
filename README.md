# 浦江话语音识别（Pujiang ASR）

基于 Whisper + LoRA 的低资源方言 ASR 工程。  
训练/推理机器：`192.168.1.10`（RTX 2060 SUPER 8GB）  
远端路径：`~/projects/pujiang-asr`

## 当前策略

- **任务默认**：浦江话语音 → **普通话文本**（便于标注与落地）
- **基座**：`openai/whisper-small`（8GB 显存可稳训）；效果不够再升 `whisper-medium`
- **微调**：LoRA（PEFT），避免全量微调撑爆显存
- **数据目标**：先 10–20 小时精标，再扩到 50 小时

## 目录

```
pujiang-asr/
├── annotator/               # 浏览器麦克风采集标注台（推荐先用这个）
├── configs/                 # 训练配置与转写规范
├── data/
│   ├── raw/                 # 原始录音（任意格式）
│   ├── wav/                 # 统一后的 16kHz mono wav
│   ├── manifests/           # labels.csv / train/valid/test.jsonl
│   └── lexicon/             # 方言词对照表（可选）
├── scripts/                 # 预处理 / 训练 / 评估 / 推理
├── outputs/                 # checkpoint、日志、评估结果
└── requirements.txt
```

## 采集标注台（麦克风）

```bash
bash annotator/start.sh
# 浏览器打开 http://127.0.0.1:7860
```

朗读或自由说均可；保存后写入 `data/manifests/labels.csv`。  
详见 `annotator/README.md`。

## 服务器快速开始

```bash
ssh catcatyu@192.168.1.10
cd ~/projects/pujiang-asr
source .venv/bin/activate
export HF_ENDPOINT=https://hf-mirror.com

# 1) 把原始音频放进 data/raw/，按规范写 data/manifests/train.jsonl
# 2) 转 wav
python scripts/prepare_audio.py --input-dir data/raw --output-dir data/wav

# 3) 训练前请先停掉占用 GPU 的 asr_server（否则 8GB 不够）
#    pkill -f asr_server.py

# 4) LoRA 训练
python scripts/train_lora.py --config configs/train_lora_8gb.yaml

# 5) 评估 / 试听
python scripts/evaluate.py --config configs/train_lora_8gb.yaml --checkpoint outputs/lora-small/best
python scripts/infer.py --audio path/to/sample.wav --checkpoint outputs/lora-small/best
```

## 本地同步

本仓库与服务器目录应保持一致。改完脚本后可：

```bash
rsync -avz --exclude '.venv' --exclude 'outputs' --exclude 'data/wav' --exclude 'data/raw' \
  "./" catcatyu@192.168.1.10:~/projects/pujiang-asr/
```

## 方言词表（公开摘录）

`data/lexicon/` 里是网上能公开摘到的浦江/婺州相关词条合集（约 850 条），给本地人核实用：

- `dialect_lexicon_verify.csv` — 主核实表（含 `local_ok` / `local_note`）
- `SOURCES.md` — 来源说明与 ISBN

正经大词表仍在纸书里，公开网页没有全文。

## 征集：方言素材与书籍

本项目缺完整浦江方言词库与对照音频。若你手头有下列资料的**电子版、扫描件、摘录或授权可分享的副本**，或愿意帮忙录入/校对，请直接在 GitHub Issues 留言：

→ https://github.com/fjh1997/pujiang-asr/issues

特别希望能找到：

| 资料 | ISBN / 备注 |
|------|-------------|
| 《浙江方言资源典藏·浦江》 | 978-7-308-18917-0 |
| 《吴语婺州方言研究》 | 978-7-100-12271-9 |
| 《浦江方言内涵探究》 | 978-7-5068-3215-1 |
| 《浦江方言集成》（孙善明） | 尚无公开 ISBN；词条最多 |
| 《金华方言词典》 | 978-7-5343-2881-7（婺州参考） |
| 浦江话录音、歌谣、访谈等可标注音频 | 任意格式均可 |

也欢迎：本地人核对词表、补充本字/读音、指出某乡镇说法差异。Issue 里写清书名/来源/能否公开即可，我们会跟进致谢。

## 注意

- 磁盘较紧（根分区约 30GB 可用），模型走 HuggingFace 镜像缓存，勿重复下载大模型
- 训练与现有 `~/asr_server.py`（large-v3）**不能同时占满 GPU**
- **不要把服务器密码写进仓库或脚本**
