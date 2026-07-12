#!/usr/bin/env python3
"""环境冒烟：下载 whisper-small，对合成音频做一次推理。"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def main() -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    root = Path(__file__).resolve().parents[1]
    wav = root / "data" / "wav" / "examples" / "smoke.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)

    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    audio = 0.1 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    sf.write(wav, audio, sr)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} torch={torch.__version__}")

    name = "openai/whisper-small"
    processor = WhisperProcessor.from_pretrained(name, language="chinese", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(name)
    model.to(device)
    model.eval()

    inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
    with torch.no_grad():
        ids = model.generate(inputs.input_features.to(device), language="chinese", task="transcribe")
    text = processor.batch_decode(ids, skip_special_tokens=True)[0]
    print("hyp:", text)
    print("smoke OK")
    print("model cached; next step: put real audio into data/raw and label manifests")


if __name__ == "__main__":
    main()
