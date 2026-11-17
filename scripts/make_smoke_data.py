"""Build a tiny *real* Sinhala dataset to smoke-test the pipeline.

    python scripts/make_smoke_data.py --n-train 32 --n-dev 8

Source: ``IshanSuga/sinhala-bank-speech`` (100 short Sinhala banking-domain
utterances with transcripts, ~10 minutes). Real speech, real Sinhala text with
ZWJ conjuncts and punctuation — enough to validate decoding, feature
extraction, tokenisation, the training loop and the evaluator without a 15 GB
download.

This dataset is only used for plumbing tests. It is never part of a release
and never part of a benchmark.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sinhala_asr import audio as A  # noqa: E402
from sinhala_asr.manifests import Utterance, write_jsonl  # noqa: E402

BASE = "https://huggingface.co/datasets/IshanSuga/sinhala-bank-speech/resolve/main"
META = f"{BASE}/bank_sinhala_dataset.json"


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "sinhala-whisper-smoke"})
    with urllib.request.urlopen(req) as resp:
        return resp.read()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "data" / "smoke"))
    p.add_argument("--n-train", type=int, default=32)
    p.add_argument("--n-dev", type=int, default=8)
    args = p.parse_args()

    out = Path(args.out)
    (out / "manifests").mkdir(parents=True, exist_ok=True)

    meta = json.loads(fetch(META))
    keys = sorted(meta, key=lambda k: int(k))
    need = args.n_train + args.n_dev
    if len(keys) < need:
        raise SystemExit(f"need {need} clips, dataset has {len(keys)}")

    rows: list[Utterance] = []
    for i, key in enumerate(keys[:need]):
        item = meta[key]
        fname = item["newfn"]
        raw = fetch(f"{BASE}/sinhala-bank-audio/{fname}")
        y = A.load_audio_from_bytes(raw, 16_000)
        split = "train" if i < args.n_train else "dev"
        dst = out / "audio" / split / f"bank_{key}.flac"
        A.save_flac(dst, y, 16_000)
        rows.append(
            Utterance(
                id=f"bank_{key}",
                source="smoke_bank",
                text=item["sinhala"],
                audio=str(dst),
                duration=round(len(y) / 16_000, 3),
                speaker="bank_speaker_00",
                split=split,
                license="unknown-smoke-only",
            )
        )
        print(f"  {i + 1}/{need} {fname}")

    for split in ("train", "dev"):
        sel = [r for r in rows if r.split == split]
        path = out / "manifests" / f"{split}.jsonl"
        n = write_jsonl(path, sel)
        print(f"[smoke] {path}: {n} rows, {sum(r.duration for r in sel):.1f}s")


if __name__ == "__main__":
    main()
