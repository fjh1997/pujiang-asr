#!/usr/bin/env python3
"""在标注数据上评测基座 Whisper（未微调）CER。"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import jiwer
import librosa
import torch
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def norm_zh(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"[，。！？、；：,.!?;:\"'“”‘’（）()【】\[\]…—\-]", "", s)
    return s


def char_cer(hyps: list[str], refs: list[str]) -> float:
    # 去标点空白后按字计算
    h = [" ".join(list(norm_zh(x))) for x in hyps]
    r = [" ".join(list(norm_zh(x))) for x in refs]
    return float(jiwer.cer(r, h))


def char_cer_raw(hyps: list[str], refs: list[str]) -> float:
    h = [" ".join(list(re.sub(r"\s+", "", x.strip()))) for x in hyps]
    r = [" ".join(list(re.sub(r"\s+", "", x.strip()))) for x in refs]
    return float(jiwer.cer(r, h))


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", type=str, default="openai/whisper-small")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max_samples", type=int, default=0)
    args = parser.parse_args()

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    rows = read_jsonl(args.manifest)
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    print(f"model={args.model} device={device} n={len(rows)}")
    processor = WhisperProcessor.from_pretrained(args.model, language="chinese", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.model)
    model.to(device)
    model.eval()

    preds, refs, details = [], [], []
    for row in tqdm(rows, desc="asr"):
        audio, _ = librosa.load(row["audio"], sr=16000)
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
        feats = inputs.input_features.to(device)
        with torch.no_grad():
            ids = model.generate(feats, language="chinese", task="transcribe", max_length=225)
        hyp = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        ref = row["text"].strip()
        preds.append(hyp)
        refs.append(ref)
        details.append({"audio": row["audio"], "ref": ref, "hyp": hyp})

    cer_raw = char_cer_raw(preds, refs)
    cer_norm = char_cer(preds, refs)
    print(f"CER_raw={cer_raw:.4f}  CER_norm={cer_norm:.4f}")
    print("--- samples ---")
    for d in details[:15]:
        print(f"REF: {d['ref']}")
        print(f"HYP: {d['hyp']}")
        print("---")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": args.model,
            "n": len(rows),
            "cer_raw": cer_raw,
            "cer_norm": cer_norm,
            "details": details,
        }
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote", args.out)


if __name__ == "__main__":
    main()
