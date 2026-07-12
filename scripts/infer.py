#!/usr/bin/env python3
"""单条 / 批量推理。"""

from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import torch
import yaml
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/lora-small/best"))
    parser.add_argument("--config", type=Path, default=Path("configs/train_lora_8gb.yaml"))
    parser.add_argument("--base-model", type=str, default=None)
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    base_model = args.base_model or cfg["model_name_or_path"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    processor = WhisperProcessor.from_pretrained(
        args.checkpoint if (args.checkpoint / "preprocessor_config.json").exists() else base_model,
        language=cfg["language"],
        task=cfg["task"],
    )
    model = WhisperForConditionalGeneration.from_pretrained(base_model)
    if args.checkpoint.exists():
        model = PeftModel.from_pretrained(model, args.checkpoint)
        model = model.merge_and_unload()
    model.to(device)
    model.eval()

    audio, _ = librosa.load(args.audio, sr=16000)
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        ids = model.generate(
            inputs.input_features.to(device),
            language=cfg["language"],
            task=cfg["task"],
            max_length=cfg.get("generation_max_length", 225),
        )
    print(processor.batch_decode(ids, skip_special_tokens=True)[0].strip())


if __name__ == "__main__":
    main()
