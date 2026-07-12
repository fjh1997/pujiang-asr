#!/usr/bin/env bash
# 启动浦江话采集标注台（本机浏览器连麦克风）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PORT="${PORT:-7860}"
HOST="${HOST:-127.0.0.1}"

if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  echo "创建本地虚拟环境 .venv …"
  python3 -m venv "$ROOT/.venv"
fi

PY="$ROOT/.venv/bin/python"
PIP="$ROOT/.venv/bin/pip"

"$PIP" install -q "fastapi>=0.110" "uvicorn[standard]>=0.27" "python-multipart>=0.0.9"

export PJ_ROOT="$ROOT"
echo "标注台: http://${HOST}:${PORT}"
echo "数据写入: $ROOT/data/raw  与  $ROOT/data/manifests/labels.csv"
echo "提示: 若在远程服务器上跑，请用 SSH 端口转发："
echo "  ssh -L ${PORT}:127.0.0.1:${PORT} user@server"
echo "  然后本机浏览器打开 http://127.0.0.1:${PORT}"
exec "$PY" -m uvicorn annotator.app:app --app-dir "$ROOT" --host "$HOST" --port "$PORT"
