# 数据目录说明

## 放哪里

1. 原始录音 → `data/raw/`（可按说话人分子目录，如 `data/raw/S001/`）
2. 运行 `python scripts/prepare_audio.py` → 生成 `data/wav/`
3. 运行 `python scripts/make_manifest.py` → 生成 `data/manifests/*.jsonl`
4. **人工填写** `text` 字段（见 `configs/transcription_guide.md`）
5. 确认 `train.jsonl` / `valid.jsonl` 均有非空文本后再训练

## 阶段目标

| 阶段 | 标注时长 | 说话人数 |
|------|----------|----------|
| 冒烟 | ≥ 30 分钟 | ≥ 2 |
| 第一版 | 10–20 小时 | ≥ 10 |
| 可用 | 50 小时+ | ≥ 20 |

## 注意

- 不要把未脱敏的隐私录音提交到公开仓库
- `train.jsonl.example` 只是格式示例，不能直接训练
