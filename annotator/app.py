#!/usr/bin/env python3
"""浦江话采集标注台：浏览器麦克风录音 → data/raw + labels.csv"""

from __future__ import annotations

import csv
import io
import re
import shutil
import subprocess
import tempfile
import threading
import uuid
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_WAV = ROOT / "data" / "wav"
LABELS_CSV = ROOT / "data" / "manifests" / "labels.csv"
SPEAKERS_CSV = ROOT / "data" / "lexicon" / "speakers.csv"
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
STATIC_DIR = Path(__file__).resolve().parent / "static"
# 项目在 /mnt/g 等慢盘时，转码先写本地临时目录再拷贝
TMP_WORK = Path(tempfile.gettempdir()) / "pujiang-asr-work"

LABEL_FIELDS = ["file", "text", "speaker", "scene", "noisy", "mode", "duration", "created_at", "uttr_id"]

_csv_lock = threading.Lock()
_pending_lock = threading.Lock()
_pending_jobs: dict[str, dict[str, Any]] = {}

app = FastAPI(title="浦江话采集标注台")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def ensure_layout() -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    DATA_WAV.mkdir(parents=True, exist_ok=True)
    LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
    if not LABELS_CSV.exists():
        with LABELS_CSV.open("w", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=LABEL_FIELDS).writeheader()
    if not SPEAKERS_CSV.exists():
        with SPEAKERS_CSV.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["speaker_id", "gender", "age_group", "town", "notes"])
            w.writeheader()


def sanitize_speaker(speaker: str) -> str:
    speaker = speaker.strip().upper()
    if not re.fullmatch(r"S\d{3,4}", speaker):
        raise HTTPException(400, "说话人编号格式应为 S001 / S0001")
    return speaker


def read_labels() -> list[dict[str, str]]:
    ensure_layout()
    with LABELS_CSV.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def append_label(row: dict[str, Any]) -> None:
    ensure_layout()
    with _csv_lock:
        with LABELS_CSV.open("a", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=LABEL_FIELDS).writerow(
                {k: row.get(k, "") for k in LABEL_FIELDS}
            )


def _set_pending(uttr_id: str, **kwargs: Any) -> None:
    with _pending_lock:
        cur = _pending_jobs.get(uttr_id, {})
        cur.update(kwargs)
        cur["uttr_id"] = uttr_id
        _pending_jobs[uttr_id] = cur


def _pop_pending(uttr_id: str) -> None:
    with _pending_lock:
        _pending_jobs.pop(uttr_id, None)


def _pending_snapshot() -> list[dict[str, Any]]:
    with _pending_lock:
        return list(_pending_jobs.values())


def process_save_job(
    uttr_id: str,
    speaker: str,
    rel_name: str,
    text: str,
    scene: str,
    mode: str,
    noisy: str,
    raw_bytes: bytes,
    created_at: str,
) -> None:
    _set_pending(uttr_id, status="processing", text=text, speaker=speaker)
    try:
        TMP_WORK.mkdir(parents=True, exist_ok=True)
        (DATA_WAV / speaker).mkdir(parents=True, exist_ok=True)
        (DATA_RAW / speaker).mkdir(parents=True, exist_ok=True)

        wav_path = DATA_WAV / speaker / rel_name
        raw_wav = DATA_RAW / speaker / rel_name

        duration = convert_to_wav16k(raw_bytes, wav_path)
        # 只保留一份 wav 到 raw（不再额外写 webm，减少慢盘写入）
        if raw_wav.resolve() != wav_path.resolve():
            shutil.copyfile(wav_path, raw_wav)

        row = {
            "file": f"{speaker}/{rel_name}",
            "text": text,
            "speaker": speaker,
            "scene": scene,
            "noisy": noisy,
            "mode": mode,
            "duration": str(duration),
            "created_at": created_at,
            "uttr_id": uttr_id,
        }
        append_label(row)
        _pop_pending(uttr_id)
    except Exception as e:  # noqa: BLE001
        _set_pending(uttr_id, status="error", error=str(e))


def wav_duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def convert_to_wav16k(src_bytes: bytes, dst: Path) -> float:
    """先在本地临时盘转码，再拷到目标路径（避免 /mnt/g 上 ffmpeg 极慢）。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    TMP_WORK.mkdir(parents=True, exist_ok=True)

    if src_bytes[:4] == b"RIFF" and src_bytes[8:12] == b"WAVE":
        try:
            return _wav_bytes_to_16k_mono(src_bytes, dst)
        except Exception:
            pass

    with tempfile.NamedTemporaryFile(suffix=".wav", dir=TMP_WORK, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(tmp_path),
        ]
        try:
            subprocess.run(cmd, input=src_bytes, check=True, capture_output=True)
        except FileNotFoundError as e:
            raise RuntimeError("服务器未安装 ffmpeg，请执行: sudo apt install ffmpeg") from e
        except subprocess.CalledProcessError as e:
            err = e.stderr.decode("utf-8", errors="ignore")[-500:]
            raise RuntimeError(f"音频转换失败: {err}") from e
        shutil.copyfile(tmp_path, dst)
        return round(wav_duration_seconds(dst), 3)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _wav_bytes_to_16k_mono(src_bytes: bytes, dst: Path) -> float:
    import audioop

    with wave.open(io.BytesIO(src_bytes), "rb") as wf:
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    if nch > 1:
        frames = audioop.tomono(frames, sw, 0.5, 0.5)
    if rate != 16000:
        frames, _ = audioop.ratecv(frames, sw, 1, rate, 16000, None)
    with wave.open(str(dst), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(sw)
        out.setframerate(16000)
        out.writeframes(frames)
    return round(wav_duration_seconds(dst), 3)


def load_prompts(name: str = "default.txt") -> list[str]:
    path = PROMPTS_DIR / name
    if not path.exists():
        return []
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            lines.append(line)
    return lines


@app.on_event("startup")
def _startup() -> None:
    ensure_layout()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/stats")
def stats() -> dict[str, Any]:
    rows = read_labels()
    total_dur = sum(float(r.get("duration") or 0) for r in rows)
    by_speaker: dict[str, int] = {}
    for r in rows:
        by_speaker[r.get("speaker") or "?"] = by_speaker.get(r.get("speaker") or "?", 0) + 1
    pending = _pending_snapshot()
    active = [p for p in pending if p.get("status") in {"queued", "processing"}]
    errors = [p for p in pending if p.get("status") == "error"]
    # 清理已完成
    for p in pending:
        if p.get("status") == "done":
            _pop_pending(p["uttr_id"])
    return {
        "count": len(rows),
        "duration_sec": round(total_dur, 1),
        "duration_min": round(total_dur / 60, 2),
        "by_speaker": by_speaker,
        "labels_csv": str(LABELS_CSV.relative_to(ROOT)),
        "pending": len(active),
        "errors": errors,
    }


@app.get("/api/pending")
def pending() -> dict[str, Any]:
    items = _pending_snapshot()
    return {
        "pending": len([p for p in items if p.get("status") in {"queued", "processing"}]),
        "items": items,
    }


@app.get("/api/prompts")
def prompts(pack: str = "default.txt") -> dict[str, Any]:
    items = load_prompts(pack)
    packs = sorted(p.name for p in PROMPTS_DIR.glob("*.txt"))
    return {"pack": pack, "packs": packs, "items": items, "total": len(items)}


@app.get("/api/recordings")
def list_recordings(limit: int = 30) -> dict[str, Any]:
    rows = read_labels()
    rows = list(reversed(rows))[: max(1, min(limit, 200))]
    return {"items": rows}


@app.get("/api/audio/{speaker}/{filename}")
def get_audio(speaker: str, filename: str) -> FileResponse:
    speaker = sanitize_speaker(speaker)
    # 优先 wav
    wav = DATA_WAV / speaker / filename
    if wav.suffix.lower() != ".wav":
        wav = DATA_WAV / speaker / Path(filename).with_suffix(".wav").name
    raw = DATA_RAW / speaker / filename
    path = wav if wav.exists() else raw
    if not path.exists():
        # 再试 raw 下同名 wav
        alt = DATA_RAW / speaker / Path(filename).with_suffix(".wav").name
        if alt.exists():
            path = alt
        else:
            raise HTTPException(404, "音频不存在")
    return FileResponse(path)


@app.post("/api/speakers")
async def upsert_speaker(
    speaker_id: str = Form(...),
    gender: str = Form(""),
    age_group: str = Form(""),
    town: str = Form(""),
    notes: str = Form(""),
) -> dict[str, str]:
    speaker_id = sanitize_speaker(speaker_id)
    ensure_layout()
    rows = []
    if SPEAKERS_CSV.exists():
        with SPEAKERS_CSV.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    found = False
    for r in rows:
        if r.get("speaker_id") == speaker_id:
            r.update(
                {
                    "gender": gender,
                    "age_group": age_group,
                    "town": town,
                    "notes": notes,
                }
            )
            found = True
            break
    if not found:
        rows.append(
            {
                "speaker_id": speaker_id,
                "gender": gender,
                "age_group": age_group,
                "town": town,
                "notes": notes,
            }
        )
    with SPEAKERS_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["speaker_id", "gender", "age_group", "town", "notes"])
        w.writeheader()
        w.writerows(rows)
    (DATA_RAW / speaker_id).mkdir(parents=True, exist_ok=True)
    (DATA_WAV / speaker_id).mkdir(parents=True, exist_ok=True)
    return {"ok": "1", "speaker_id": speaker_id}


@app.post("/api/save")
async def save_recording(
    background_tasks: BackgroundTasks,
    audio: UploadFile = File(...),
    speaker: str = Form(...),
    text: str = Form(...),
    scene: str = Form("read"),
    mode: str = Form("read"),
    noisy: str = Form("false"),
) -> JSONResponse:
    speaker = sanitize_speaker(speaker)
    text = text.strip()
    if not text:
        raise HTTPException(400, "转写文本不能为空")
    if scene not in {"read", "dialogue"}:
        raise HTTPException(400, "scene 只能是 read 或 dialogue")
    if mode not in {"read", "free"}:
        raise HTTPException(400, "mode 只能是 read 或 free")

    raw_bytes = await audio.read()
    if len(raw_bytes) < 1000:
        raise HTTPException(400, "录音太短，请重录")

    uttr_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    rel_name = f"{uttr_id}.wav"
    noisy_flag = "true" if noisy.lower() in {"1", "true", "yes"} else "false"
    created_at = datetime.now().isoformat(timespec="seconds")

    item = {
        "file": f"{speaker}/{rel_name}",
        "text": text,
        "speaker": speaker,
        "scene": scene,
        "noisy": noisy_flag,
        "mode": mode,
        "duration": "",
        "created_at": created_at,
        "uttr_id": uttr_id,
    }
    _set_pending(uttr_id, status="queued", text=text, speaker=speaker, file=item["file"])
    background_tasks.add_task(
        process_save_job,
        uttr_id,
        speaker,
        rel_name,
        text,
        scene,
        mode,
        noisy_flag,
        raw_bytes,
        created_at,
    )
    return JSONResponse({"ok": True, "queued": True, "item": item})


@app.post("/api/update_text")
async def update_text(uttr_id: str = Form(...), text: str = Form(...)) -> dict[str, Any]:
    text = text.strip()
    if not text:
        raise HTTPException(400, "文本不能为空")
    rows = read_labels()
    found = False
    for r in rows:
        if r.get("uttr_id") == uttr_id:
            r["text"] = text
            found = True
            break
    if not found:
        raise HTTPException(404, "记录不存在")
    with _csv_lock:
        with LABELS_CSV.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LABEL_FIELDS)
            w.writeheader()
            w.writerows(rows)
    return {"ok": True}


@app.post("/api/delete")
async def delete_recording(uttr_id: str = Form(...)) -> dict[str, Any]:
    rows = read_labels()
    keep = []
    deleted = None
    for r in rows:
        if r.get("uttr_id") == uttr_id:
            deleted = r
        else:
            keep.append(r)
    if not deleted:
        raise HTTPException(404, "记录不存在")
    with _csv_lock:
        with LABELS_CSV.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LABEL_FIELDS)
            w.writeheader()
            w.writerows(keep)

    speaker = deleted.get("speaker", "")
    fname = Path(deleted.get("file", "")).name
    for base in (DATA_RAW, DATA_WAV):
        for p in (base / speaker / fname, base / speaker / fname.replace(".wav", ".webm")):
            if p.exists():
                p.unlink()
    return {"ok": True, "deleted": deleted}


@app.get("/api/export_jsonl")
def export_jsonl() -> JSONResponse:
    """预览将要生成的训练 manifest 行（不写盘）。"""
    rows = read_labels()
    out = []
    for r in rows:
        out.append(
            {
                "audio": f"data/wav/{r['file']}",
                "text": r["text"],
                "speaker": r["speaker"],
                "split": "train",
                "duration": float(r.get("duration") or 0),
                "meta": {
                    "scene": r.get("scene"),
                    "noisy": r.get("noisy") == "true",
                    "mode": r.get("mode"),
                },
            }
        )
    return JSONResponse({"count": len(out), "items": out})
