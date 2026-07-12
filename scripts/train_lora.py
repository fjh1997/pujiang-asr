#!/usr/bin/env python3
"""Whisper + LoRA 微调（适配 8GB 消费级显卡）。"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jiwer
import librosa
import numpy as np
import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)


def _cer(preds: list[str], refs: list[str]) -> float:
    def norm(s: str) -> str:
        s = re.sub(r"\s+", "", s.strip().lower())
        s = re.sub(r"[，。！？、；：,.!?;:\"'“”‘’（）()【】\[\]…—\-]", "", s)
        return " ".join(list(s))

    return float(jiwer.cer([norm(x) for x in refs], [norm(x) for x in preds]))


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = (row.get("text") or "").strip()
            if not text:
                raise ValueError(f"{path}:{line_no} text 为空，请先按转写规范填写")
            audio = row["audio"]
            if not Path(audio).exists():
                raise FileNotFoundError(f"{path}:{line_no} 音频不存在：{audio}")
            rows.append({"audio": audio, "text": text})
    if not rows:
        raise ValueError(f"manifest 为空：{path}")
    return rows


def build_dataset(manifest: Path) -> Dataset:
    rows = read_jsonl(manifest)
    return Dataset.from_list(rows)


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        labels = [{"input_ids": f["labels"]} for f in features]

        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(labels, return_tensors="pt")
        labels_tensor = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        if (labels_tensor[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels_tensor = labels_tensor[:, 1:]

        batch["labels"] = labels_tensor
        return batch


class SaveBestCerCallback(TrainerCallback):
    def __init__(self, output_dir: Path):
        self.best_cer = float("inf")
        self.best_dir = output_dir / "best"

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics:
            return
        cer = metrics.get("cer")
        if cer is None:
            return
        if cer < self.best_cer:
            self.best_cer = cer
            model = kwargs.get("model")
            if model is not None:
                self.best_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(self.best_dir)
                print(f"[best] CER={cer:.4f} -> {self.best_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/train_lora_8gb.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    train_ds = build_dataset(Path(cfg["train_manifest"]))
    eval_ds = build_dataset(Path(cfg["eval_manifest"]))

    processor = WhisperProcessor.from_pretrained(
        cfg["model_name_or_path"], language=cfg["language"], task=cfg["task"]
    )

    model_kwargs: dict[str, Any] = {}
    if cfg.get("load_in_8bit"):
        model_kwargs["load_in_8bit"] = True
        model_kwargs["device_map"] = "auto"

    model = WhisperForConditionalGeneration.from_pretrained(
        cfg["model_name_or_path"], **model_kwargs
    )
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.generation_config.language = cfg["language"]
    model.generation_config.task = cfg["task"]

    if cfg.get("gradient_checkpointing", True):
        model.config.use_cache = False

    if cfg.get("load_in_8bit"):
        model = prepare_model_for_kbit_training(model)

    lora = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["target_modules"],
        bias="none",
    )
    model = get_peft_model(model, lora)
    if cfg.get("gradient_checkpointing", True):
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    max_sec = float(cfg.get("max_audio_seconds", 30))

    def encode_rows(ds: Dataset) -> Dataset:
        feats_list, labels_list = [], []
        for row in ds:
            path = row["audio"]
            audio_array, sr = librosa.load(path, sr=16000)
            if len(audio_array) / sr > max_sec:
                audio_array = audio_array[: int(max_sec * sr)]
            feats = processor.feature_extractor(
                audio_array, sampling_rate=16000
            ).input_features[0]
            labels = processor.tokenizer(row["text"]).input_ids
            feats_list.append(feats)
            labels_list.append(labels)
        return Dataset.from_dict({"input_features": feats_list, "labels": labels_list})

    print("encoding train...")
    train_ds = encode_rows(train_ds)
    print("encoding eval...")
    eval_ds = encode_rows(eval_ds)

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    cer_metric_fn = _cer

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids = np.where(label_ids != -100, label_ids, processor.tokenizer.pad_token_id)
        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        return {"cer": cer_metric_fn(pred_str, label_str)}

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    processor.save_pretrained(output_dir)

    eval_strategy = cfg.get("eval_strategy", "steps")
    save_strategy = cfg.get("save_strategy", eval_strategy)
    ta_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": cfg["per_device_train_batch_size"],
        "per_device_eval_batch_size": cfg["per_device_eval_batch_size"],
        "gradient_accumulation_steps": cfg["gradient_accumulation_steps"],
        "learning_rate": float(cfg["learning_rate"]),
        "warmup_ratio": float(cfg.get("warmup_ratio", 0.05)),
        "num_train_epochs": float(cfg["num_train_epochs"]),
        "fp16": bool(cfg.get("fp16", True)),
        "gradient_checkpointing": bool(cfg.get("gradient_checkpointing", True)),
        "logging_steps": int(cfg.get("logging_steps", 10)),
        "eval_strategy": eval_strategy,
        "save_strategy": save_strategy,
        "save_total_limit": int(cfg.get("save_total_limit", 2)),
        "load_best_model_at_end": bool(cfg.get("load_best_model_at_end", True)),
        "metric_for_best_model": cfg.get("metric_for_best_model", "cer"),
        "greater_is_better": bool(cfg.get("greater_is_better", False)),
        "predict_with_generate": bool(cfg.get("predict_with_generate", True)),
        "generation_max_length": int(cfg.get("generation_max_length", 225)),
        "dataloader_num_workers": int(cfg.get("dataloader_num_workers", 2)),
        "report_to": [],
        "remove_unused_columns": False,
        "label_names": ["labels"],
        "seed": int(cfg.get("seed", 42)),
    }
    if eval_strategy == "steps":
        ta_kwargs["eval_steps"] = int(cfg.get("eval_steps", 100))
    if save_strategy == "steps":
        ta_kwargs["save_steps"] = int(cfg.get("save_steps", 100))

    training_args = Seq2SeqTrainingArguments(**ta_kwargs)

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=data_collator,
        tokenizer=processor.feature_extractor,
        compute_metrics=compute_metrics,
        callbacks=[SaveBestCerCallback(output_dir)],
    )

    trainer.train()
    trainer.save_model(str(output_dir / "last"))
    processor.save_pretrained(output_dir / "best")
    processor.save_pretrained(output_dir / "last")
    print("训练完成。最佳适配器目录：", output_dir / "best")


if __name__ == "__main__":
    main()
