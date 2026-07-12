#!/usr/bin/env python3
"""从 wav 目录生成空白 manifest，便于填转写文本。"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import librosa


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav-dir", type=Path, default=Path("data/wav"))
    parser.add_argument("--out", type=Path, default=Path("data/manifests/all.jsonl"))
    parser.add_argument("--valid-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    wavs = sorted(args.wav_dir.rglob("*.wav"))
    if not wavs:
        raise SystemExit(f"未找到 wav：{args.wav_dir}")

    rows = []
    for wav in wavs:
        duration = float(librosa.get_duration(path=str(wav)))
        rows.append(
            {
                "audio": str(wav).replace("\\", "/"),
                "text": "",
                "speaker": "S000",
                "split": "train",
                "duration": round(duration, 3),
                "meta": {"scene": "unknown", "noisy": False},
            }
        )

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    n = len(rows)
    n_test = max(1, int(n * args.test_ratio)) if n >= 10 else 0
    n_valid = max(1, int(n * args.valid_ratio)) if n >= 10 else 0

    for i, row in enumerate(rows):
        if i < n_test:
            row["split"] = "test"
        elif i < n_test + n_valid:
            row["split"] = "valid"
        else:
            row["split"] = "train"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in sorted(rows, key=lambda r: r["audio"]):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 同时拆成三个文件
    by_split = {"train": [], "valid": [], "test": []}
    for row in rows:
        by_split[row["split"]].append(row)

    for split, items in by_split.items():
        path = args.out.parent / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for row in items:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{split}: {len(items)} -> {path}")

    print(f"总表：{args.out}（请填写 text 字段后再训练）")


if __name__ == "__main__":
    main()
