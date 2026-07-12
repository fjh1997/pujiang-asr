#!/usr/bin/env python3
"""在 valid/test manifest 上评估 CER。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import evaluate
import librosa
import torch
import yaml
from peft import PeftModel
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/train_lora_8gb.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--base-model", type=str, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)

    checkpoint = args.checkpoint or Path(cfg.get("infer_checkpoint", "outputs/lora-small/best"))
    manifest = args.manifest or Path(cfg["eval_manifest"])
    base_model = args.base_model or cfg["model_name_or_path"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = WhisperProcessor.from_pretrained(
        checkpoint if (checkpoint / "preprocessor_config.json").exists() else base_model,
        language=cfg["language"],
        task=cfg["task"],
    )
    model = WhisperForConditionalGeneration.from_pretrained(base_model)
    model = PeftModel.from_pretrained(model, checkpoint)
    model = model.merge_and_unload()
    model.to(device)
    model.eval()

    rows = [r for r in read_jsonl(manifest) if (r.get("text") or "").strip()]
    preds, refs = [], []
    for row in tqdm(rows, desc="eval"):
        audio, sr = librosa.load(row["audio"], sr=16000)
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
        input_features = inputs.input_features.to(device)
        with torch.no_grad():
            ids = model.generate(
                input_features,
                language=cfg["language"],
                task=cfg["task"],
                max_length=cfg.get("generation_max_length", 225),
            )
        text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        preds.append(text)
        refs.append(row["text"].strip())

    cer = evaluate.load("cer").compute(predictions=preds, references=refs)
    print(f"samples={len(rows)} CER={cer:.4f}")
    for p, r in list(zip(preds, refs))[:10]:
        print(f"REF: {r}")
        print(f"HYP: {p}")
        print("---")


if __name__ == "__main__":
    main()
