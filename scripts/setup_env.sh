#!/usr/bin/env bash
# 在 192.168.1.10 上初始化训练环境（复用已有 torch，节省磁盘）
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TORCH_SITE="/home/catcatyu/projects/fl-pdp-byzantine/venv/lib/python3.12/site-packages"

if [[ ! -d "$TORCH_SITE/torch" ]]; then
  echo "找不到已有 torch：$TORCH_SITE"
  exit 1
fi

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi

# 复用已有 CUDA torch / nvidia 库
mkdir -p .venv/lib/python3.12/site-packages
echo "$TORCH_SITE" > .venv/lib/python3.12/site-packages/zz_reuse_torch.pth

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"

.venv/bin/pip install -U pip
# 钉死与现有 torch 兼容的版本（勿装 transformers 5.x）
.venv/bin/pip install \
  "transformers==4.46.3" \
  "peft==0.13.2" \
  "accelerate==1.1.1" \
  "huggingface-hub==0.26.5" \
  "tokenizers==0.20.3" \
  "datasets>=2.18.0" \
  "evaluate>=0.4.1" \
  "jiwer>=3.0.0" \
  "librosa>=0.10.0" \
  "soundfile>=0.12.0" \
  "pyyaml>=6.0" \
  "tqdm>=4.66.0" \
  "bitsandbytes>=0.43.0" \
  "sentencepiece>=0.2.0" \
  "protobuf>=4.25.0"

echo "=== 验证 ==="
.venv/bin/python - <<'PY'
import torch
import transformers, peft, datasets, librosa
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0), "mem_gb", round(torch.cuda.get_device_properties(0).total_memory/1024**3, 1))
print("transformers", transformers.__version__)
print("peft", peft.__version__)
print("OK")
PY

echo "环境就绪：$ROOT/.venv"
