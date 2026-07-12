#!/usr/bin/env python3
"""将 data/raw 下音频统一为 16kHz mono wav。"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma", ".mp4"}


def has_ffmpeg() -> bool:
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


def convert_one(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        str(dst),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare 16k mono wav files")
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/wav"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not has_ffmpeg():
        print("错误：未找到 ffmpeg，请先安装：sudo apt install ffmpeg", file=sys.stderr)
        return 1

    if not args.input_dir.exists():
        print(f"错误：输入目录不存在：{args.input_dir}", file=sys.stderr)
        return 1

    files = [p for p in args.input_dir.rglob("*") if p.suffix.lower() in AUDIO_EXTS]
    if not files:
        print(f"未找到音频文件：{args.input_dir}")
        return 0

    ok, skip, fail = 0, 0, 0
    for src in sorted(files):
        rel = src.relative_to(args.input_dir)
        dst = args.output_dir / rel.with_suffix(".wav")
        if dst.exists() and not args.overwrite:
            skip += 1
            continue
        try:
            convert_one(src, dst)
            ok += 1
            print(f"[ok] {src} -> {dst}")
        except subprocess.CalledProcessError as e:
            fail += 1
            err = e.stderr.decode("utf-8", errors="ignore")[-400:]
            print(f"[fail] {src}: {err}", file=sys.stderr)

    print(f"完成：转换 {ok}，跳过 {skip}，失败 {fail}")
    return 0 if fail == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
