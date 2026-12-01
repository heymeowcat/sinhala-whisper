"""Publish the `SinhalaASR-Bench` evaluation set to the Hub.

    python scripts/make_bench.py --manifests data/manifests --repo heymeowcat/SinhalaASR-Bench

Reads the frozen test manifests produced by ``prepare split``, embeds the audio
as parquet shards, and adds the metadata a benchmark needs to be trustworthy:
the exact split definition, the exact text normaliser, and per-track counts.

The point is that someone else can ``load_dataset("heymeowcat/SinhalaASR-Bench")``
and get the same WER we report, without trusting our numbers or our code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TRACK_BY_SOURCE = {
    "openslr52": "read",
    "commonvoice": "community",
    "wild": "wild",
}


def file_sha256(path: Path, limit: int = 1 << 20) -> str:
    """Hash the first MiB: enough to detect a swapped file, cheap on 200k rows."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read(limit))
    return h.hexdigest()


def build(manifest_dir: Path) -> list[dict]:
    from sinhala_asr.manifests import read_jsonl
    from sinhala_asr.text import canonical_label, normalize_for_eval

    test_path = manifest_dir / "test.jsonl"
    if not test_path.exists():
        raise SystemExit(f"missing {test_path}; run `prepare split` first")
    rows = list(read_jsonl(test_path))

    out = []
    for r in rows:
        track = TRACK_BY_SOURCE.get(r["source"], r["source"])
        audio = Path(r["audio"])
        if not audio.exists():
            raise SystemExit(f"missing audio for {r['id']}: {audio}")
        out.append(
            {
                "id": r["id"],
                "track": track,
                "source": r["source"],
                "speaker": r.get("speaker", "unknown"),
                "duration": float(r.get("duration") or 0.0),
                "text": canonical_label(r["text"]),
                "text_eval": normalize_for_eval(r["text"]),
                "audio_sha256_1mb": file_sha256(audio),
                "audio": str(audio),
            }
        )
    return out


def main() -> None:
    from sinhala_asr import configure_stdio

    configure_stdio()
    p = argparse.ArgumentParser()
    p.add_argument("--manifests", default="data/manifests")
    p.add_argument("--repo", default="heymeowcat/SinhalaASR-Bench")
    p.add_argument("--private", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="build locally, do not push")
    p.add_argument("--out", default="data/bench")
    p.add_argument(
        "--predictions",
        default=None,
        help="predictions.jsonl to publish next to the references (per-utterance hypotheses)",
    )
    p.add_argument("--prediction-name", default=None, help="file stem, e.g. whisper-small-sinhala")
    args = p.parse_args()

    from datasets import Audio, Dataset, DatasetDict, Features, Value

    rows = build(Path(args.manifests))
    tracks = sorted({r["track"] for r in rows})
    print(f"[bench] {len(rows):,} utterances, {sum(r['duration'] for r in rows) / 3600:.1f} h")

    features = Features(
        {
            "id": Value("string"),
            "track": Value("string"),
            "source": Value("string"),
            "speaker": Value("string"),
            "duration": Value("float32"),
            "text": Value("string"),
            "text_eval": Value("string"),
            "audio_sha256_1mb": Value("string"),
            "audio": Audio(sampling_rate=16_000, decode=False),
        }
    )

    splits = DatasetDict()
    for track in tracks:
        sel = [r for r in rows if r["track"] == track]
        ds = Dataset.from_list(sel, features=features)
        splits[track] = ds
        print(f"  {track:10s} {len(sel):6,} utts  {sum(r['duration'] for r in sel) / 3600:6.2f} h")

    # One pooled split so a leaderboard has a single headline number.
    splits["all"] = Dataset.from_list(rows, features=features)

    stats = {
        "tracks": {
            t: {
                "utterances": len(splits[t]),
                "hours": round(sum(r["duration"] for r in rows if t == "all" or r["track"] == t) / 3600, 3),
                "sources": sorted({r["source"] for r in rows if t == "all" or r["track"] == t}),
            }
            for t in splits
        },
        "text_normalisation": "sinhala_asr.text.normalize_for_eval",
    }
    print(json.dumps(stats, indent=2))

    preds = Path(args.predictions) if args.predictions else None
    pred_name = args.prediction_name or (preds.stem if preds else None)

    if args.dry_run:
        local = Path(args.out)
        splits.save_to_disk(str(local))
        (local / "bench_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        if preds:
            (local / "predictions").mkdir(exist_ok=True)
            shutil.copy2(preds, local / "predictions" / f"{pred_name}.jsonl")
            print(f"[bench] predictions -> predictions/{pred_name}.jsonl")
        print(f"[bench] dry run -> {local}")
        return

    splits.push_to_hub(args.repo, private=args.private, max_shard_size="500MB")
    if preds:
        from huggingface_hub import HfApi

        HfApi().upload_file(
            path_or_fileobj=str(preds),
            path_in_repo=f"predictions/{pred_name}.jsonl",
            repo_id=args.repo,
            repo_type="dataset",
        )
        print(f"[bench] predictions -> predictions/{pred_name}.jsonl")
    print(f"[bench] pushed -> https://huggingface.co/datasets/{args.repo}")


if __name__ == "__main__":
    main()
