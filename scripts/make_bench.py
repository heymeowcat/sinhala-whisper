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


def card_body(repo: str, stats: dict, pred_name: str | None) -> str:
    tracks = stats["tracks"]
    rows = "\n".join(
        f"| `{t}` | {v['utterances']:,} | {v['hours']:.2f} | {', '.join(v['sources'])} |"
        for t, v in tracks.items()
    )
    total = sum(v["utterances"] for v in tracks.values())
    hours = sum(v["hours"] for v in tracks.values())
    if len(tracks) == 1:
        split_note = f"This release has a single split, `{next(iter(tracks))}`."
    else:
        split_note = (
            "`all` is the union of the per-track splits and is the split to use\n"
            "for a single headline number."
        )
    predictions = (
        f"Per-utterance hypotheses for the released `whisper-small-sinhala` model\n"
        f"are in [`predictions/{pred_name}.jsonl`](predictions/{pred_name}.jsonl):\n"
        f"one JSON object per utterance with `id`, `source`, `ref` and `hyp` (raw\n"
        f"text, before normalisation), in the same order as the `read` split.\n"
        f"Normalising both sides with `normalize_for_eval` and scoring them\n"
        f"reproduces the number on the model card.\n"
        if pred_name
        else ""
    )
    return f"""# SinhalaASR-Bench

A frozen Sinhala evaluation set, released so that WER numbers on Sinhala can be
recomputed instead of taken on trust. The audio is redistributed here with
per-utterance text and the exact normalisation used for scoring.

{split_note} {total:,} utterances, {hours:.2f} hours.

| Split | Utterances | Hours | Sources |
| --- | ---: | ---: | --- |
{rows}

Every row carries `id`, `track`, `source`, `speaker`, `duration`, `text`
(the corpus transcript), `text_eval` (the transcript after normalisation, i.e.
exactly what the scorer compares against) and `audio_sha256_1mb` (the first MiB
of the source file, so a swapped recording is detectable).

## Scoring

Normalisation is `sinhala_asr.text.normalize_for_eval`: NFC, strip punctuation
and diacritic-only marks, collapse whitespace, lowercase Latin. Sinhala word
boundaries are inconsistent across annotators, so WER alone overstates errors;
report CER and whitespace-free CER (`CER-ns`) as well.

```python
from datasets import load_dataset

ds = load_dataset("{repo}", split="read")
print(ds[0]["text_eval"], ds[0]["duration"])
```

{predictions}
## Licence and attribution

The audio and transcripts come from [OpenSLR-52](https://www.openslr.org/52/)
(Sinhala read speech), which is licensed CC-BY-SA-4.0; this release is
therefore CC-BY-SA-4.0 as well. Attribute OpenSLR-52 and keep the same licence
on redistributions.

Nothing here is a leaderboard. There is no ranked list of systems and no claim
about which model is best — only the data and the scorer needed to check a
claim.
"""


def write_card(repo: str, stats: dict, pred_name: str | None) -> None:
    """Merge our prose into the README that `push_to_hub` generated.

    The generated front matter carries the `configs`/`data_files` mapping the
    dataset viewer needs; rewriting the body while keeping that block is safer
    than hand-writing paths that may not match the shards on disk.
    """
    import yaml
    from huggingface_hub import HfApi, hf_hub_download

    meta: dict = {}
    try:
        path = hf_hub_download(repo_id=repo, filename="README.md", repo_type="dataset")
        text = Path(path).read_text(encoding="utf-8")
        if text.startswith("---"):
            meta = yaml.safe_load(text.split("---", 2)[1]) or {}
    except Exception as exc:  # no generated card yet: publish prose anyway
        print(f"[bench] could not read generated README ({type(exc).__name__})")
    meta.update(
        {
            "pretty_name": "SinhalaASR-Bench",
            "license": "cc-by-sa-4.0",
            "language": ["si"],
            "task_categories": ["automatic-speech-recognition"],
            "tags": ["speech", "sinhala", "asr", "benchmark"],
        }
    )
    front_matter = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True)
    card = f"---\n{front_matter}---\n\n{card_body(repo, stats, pred_name)}"
    HfApi().upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo,
        repo_type="dataset",
    )
    print("[bench] dataset card -> README.md")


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

    # One pooled split so a leaderboard has a single headline number. With a
    # single track it would be a byte-identical copy of that track, doubling
    # the download for nothing, so only add it when there is something to pool.
    if len(tracks) > 1:
        splits["all"] = Dataset.from_list(rows, features=features)
    else:
        print("[bench] single track: skipping the duplicate `all` split")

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
        (local / "README.preview.md").write_text(
            card_body(args.repo, stats, pred_name), encoding="utf-8"
        )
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
    from huggingface_hub import HfApi

    HfApi().upload_file(
        path_or_fileobj=json.dumps(stats, indent=2).encode(),
        path_in_repo="bench_stats.json",
        repo_id=args.repo,
        repo_type="dataset",
    )
    write_card(args.repo, stats, pred_name)
    print(f"[bench] pushed -> https://huggingface.co/datasets/{args.repo}")


if __name__ == "__main__":
    main()
