#!/usr/bin/env python3
"""对比基座 vs LoRA 在 test manifest 上的 CER。"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import jiwer
import librosa
import torch
import yaml
from peft import PeftModel
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def norm(s: str) -> str:
    s = re.sub(r"\s+", "", s.strip().lower())
    return re.sub(r"[，。！？、；：,.!?;:\"'“”‘’（）()【】\[\]…—\-]", "", s)


def cer(hyps: list[str], refs: list[str]) -> float:
    h = [" ".join(list(norm(x))) for x in hyps]
    r = [" ".join(list(norm(x))) for x in refs]
    return float(jiwer.cer(r, h))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def transcribe(model, processor, path: str, device: str, language: str, task: str) -> str:
    audio, _ = librosa.load(path, sr=16000)
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        ids = model.generate(
            inputs.input_features.to(device),
            language=language,
            task=task,
            max_length=128,
        )
    return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/train_lora_smoke.yaml"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/test.jsonl"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("outputs/finetune_compare.json"))
    args = parser.parse_args()

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base = cfg["model_name_or_path"]
    ckpt = args.checkpoint or Path(cfg.get("infer_checkpoint", "outputs/lora-small-smoke/best"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = read_jsonl(args.manifest)

    processor = WhisperProcessor.from_pretrained(base, language=cfg["language"], task=cfg["task"])

    print("=== baseline ===")
    base_model = WhisperForConditionalGeneration.from_pretrained(base).to(device).eval()
    base_hyps = []
    for r in tqdm(rows, desc="base"):
        base_hyps.append(
            transcribe(base_model, processor, r["audio"], device, cfg["language"], cfg["task"])
        )
    del base_model
    torch.cuda.empty_cache()

    print("=== finetuned ===")
    ft_model = WhisperForConditionalGeneration.from_pretrained(base)
    ft_model = PeftModel.from_pretrained(ft_model, ckpt)
    ft_model = ft_model.merge_and_unload().to(device).eval()
    ft_hyps = []
    for r in tqdm(rows, desc="ft"):
        ft_hyps.append(
            transcribe(ft_model, processor, r["audio"], device, cfg["language"], cfg["task"])
        )

    refs = [r["text"] for r in rows]
    base_cer = cer(base_hyps, refs)
    ft_cer = cer(ft_hyps, refs)
    print(f"test_n={len(rows)}")
    print(f"baseline_CER={base_cer:.4f}")
    print(f"finetuned_CER={ft_cer:.4f}")
    print("---")
    for ref, b, f in zip(refs, base_hyps, ft_hyps):
        print(f"REF: {ref}")
        print(f"BASE: {b}")
        print(f"FT  : {f}")
        print("---")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n": len(rows),
        "baseline_cer": base_cer,
        "finetuned_cer": ft_cer,
        "details": [
            {"ref": a, "baseline": b, "finetuned": c, "audio": r["audio"]}
            for a, b, c, r in zip(refs, base_hyps, ft_hyps, rows)
        ],
    }
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
