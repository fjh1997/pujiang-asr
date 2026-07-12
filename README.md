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

## 注意

- 磁盘较紧（根分区约 30GB 可用），模型走 HuggingFace 镜像缓存，勿重复下载大模型
- 训练与现有 `~/asr_server.py`（large-v3）**不能同时占满 GPU**
- **不要把服务器密码写进仓库或脚本**
