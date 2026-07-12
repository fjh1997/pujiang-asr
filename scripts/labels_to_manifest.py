#!/usr/bin/env python3
"""把 labels.csv 转成 train/valid/test.jsonl（按说话人划分）。"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, default=Path("data/manifests/labels.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--valid-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.labels.exists():
        raise SystemExit(f"找不到 {args.labels}，请先用标注台录音")

    with args.labels.open("r", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("text") or "").strip()]

    if not rows:
        raise SystemExit("labels.csv 没有有效文本行")

    by_spk: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_spk[r.get("speaker") or "S000"].append(r)

    speakers = sorted(by_spk.keys())
    rng = random.Random(args.seed)
    rng.shuffle(speakers)

    n = len(speakers)
    n_test = max(1, int(n * args.test_ratio)) if n >= 5 else (1 if n >= 3 else 0)
    n_valid = max(1, int(n * args.valid_ratio)) if n >= 5 else (1 if n >= 2 else 0)

    test_sp = set(speakers[:n_test])
    valid_sp = set(speakers[n_test : n_test + n_valid])
    # 若说话人太少，退回按条目划分
    use_item_split = n < 2

    splits = {"train": [], "valid": [], "test": []}
    if use_item_split:
        items = list(rows)
        rng.shuffle(items)
        n_items = len(items)
        nt = max(1, int(n_items * args.test_ratio)) if n_items >= 10 else max(1, n_items // 10 or 0)
        nv = max(1, int(n_items * args.valid_ratio)) if n_items >= 10 else max(1, n_items // 10 or 0)
        for i, r in enumerate(items):
            if i < nt:
                split = "test"
            elif i < nt + nv:
                split = "valid"
            else:
                split = "train"
            splits[split].append(r)
    else:
        for spk, items in by_spk.items():
            if spk in test_sp:
                split = "test"
            elif spk in valid_sp:
                split = "valid"
            else:
                split = "train"
            # 保证 train 非空
            splits[split].extend(items)
        if not splits["train"]:
            # 把 valid 并回 train，留少量 valid
            splits["train"] = splits["valid"]
            splits["valid"] = splits["train"][: max(1, len(splits["train"]) // 10)]
            splits["train"] = splits["train"][len(splits["valid"]) :]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, items in splits.items():
        path = args.out_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for r in items:
                obj = {
                    "audio": f"data/wav/{r['file']}",
                    "text": r["text"].strip(),
                    "speaker": r.get("speaker"),
                    "split": split,
                    "duration": float(r.get("duration") or 0),
                    "meta": {
                        "scene": r.get("scene"),
                        "noisy": str(r.get("noisy")).lower() == "true",
                        "mode": r.get("mode"),
                    },
                }
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        print(f"{split}: {len(items)} -> {path}")


if __name__ == "__main__":
    main()
