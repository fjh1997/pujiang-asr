#!/usr/bin/env python3
import json
import os
import re
from pathlib import Path

import jiwer


def norm(s: str) -> str:
    s = re.sub(r"\s+", "", s.strip().lower())
    return re.sub(r"[，。！？、；：,.!?;:\"'“”‘’（）()【】\[\]…—\-]", "", s)


def summarize(path: str) -> None:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    details = data["details"]
    cers = []
    for d in details:
        r = " ".join(list(norm(d["ref"])))
        h = " ".join(list(norm(d["hyp"])))
        cers.append(1.0 if not h else float(jiwer.cer(r, h)))
    cers_sorted = sorted(cers)
    print(f"file={path}")
    print(f"n={len(details)} overall_cer_norm={data.get('cer_norm', 'n/a')}")
    print(f"mean_utt_cer={sum(cers)/len(cers):.4f} median={cers_sorted[len(cers)//2]:.4f}")
    print(f"utt_cer<=0.5: {sum(c<=0.5 for c in cers)}/{len(cers)}")
    print(f"utt_cer<=0.3: {sum(c<=0.3 for c in cers)}/{len(cers)}")
    idx = sorted(range(len(cers)), key=lambda i: cers[i])
    print("BEST 5:")
    for i in idx[:5]:
        print(f"  cer={cers[i]:.2f} REF={details[i]['ref']} | HYP={details[i]['hyp'][:80]}")
    print("WORST 3:")
    for i in idx[-3:]:
        print(f"  cer={cers[i]:.2f} REF={details[i]['ref']} | HYP={details[i]['hyp'][:80]}")


def eval_faster_whisper() -> None:
    from faster_whisper import WhisperModel

    root = Path("/home/catcatyu/projects/pujiang-asr")
    rows = [
        json.loads(l)
        for l in (root / "data/manifests/eval_all.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    nv = "/home/catcatyu/projects/fl-pdp-byzantine/venv/lib/python3.12/site-packages/nvidia"
    os.environ["LD_LIBRARY_PATH"] = f"{nv}/cublas/lib:{nv}/cudnn/lib:" + os.environ.get(
        "LD_LIBRARY_PATH", ""
    )
    print("loading faster-whisper large-v3...")
    model = WhisperModel("large-v3", device="cuda", compute_type="float16")
    preds, refs = [], []
    for r in rows:
        segs, _ = model.transcribe(str(root / r["audio"]), language="zh", beam_size=1)
        hyp = "".join(s.text for s in segs).strip()
        preds.append(hyp)
        refs.append(r["text"])
    h = [" ".join(list(norm(x))) for x in preds]
    rf = [" ".join(list(norm(x))) for x in refs]
    cer = float(jiwer.cer(rf, h))
    print(f"faster-whisper large-v3 CER_norm={cer:.4f}")
    for i in range(min(12, len(rows))):
        print("REF:", refs[i])
        print("HYP:", preds[i][:120])
        print("---")
    out = {
        "model": "faster-whisper-large-v3",
        "cer_norm": cer,
        "details": [{"ref": a, "hyp": b, "audio": r["audio"]} for a, b, r in zip(refs, preds, rows)],
    }
    outp = root / "outputs/baseline_fw_largev3.json"
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", outp)
    # attach cer_norm for summarize compatibility
    summarize(str(outp)) if False else None
    cers = []
    for a, b in zip(refs, preds):
        r = " ".join(list(norm(a)))
        h2 = " ".join(list(norm(b)))
        cers.append(1.0 if not h2 else float(jiwer.cer(r, h2)))
    print(f"mean_utt_cer={sum(cers)/len(cers):.4f} median={sorted(cers)[len(cers)//2]:.4f}")
    print(f"utt_cer<=0.5: {sum(c<=0.5 for c in cers)}/{len(cers)}")


if __name__ == "__main__":
    summarize("/home/catcatyu/projects/pujiang-asr/outputs/baseline_small_all.json")
    print("\n==== large-v3 ====")
    eval_faster_whisper()
