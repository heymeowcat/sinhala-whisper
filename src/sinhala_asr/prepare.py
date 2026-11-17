"""Data preparation CLI.

Steps, in order:

    python -m sinhala_asr.prepare openslr52 --raw data/raw/slr52 --out data/manifests/raw_slr52.jsonl
    python -m sinhala_asr.prepare hf commonvoice --out data/manifests/raw_cv.jsonl
    python -m sinhala_asr.prepare combine --raw data/manifests --out data/manifests
    python -m sinhala_asr.prepare split   --raw data/manifests --out data/manifests
    python -m sinhala_asr.prepare decode  --manifests data/manifests --out data/processed
    python -m sinhala_asr.prepare qc      --manifests data/manifests --out reports/qc.md

``decode`` rewrites the ``audio`` field to point at 16 kHz mono FLAC, which cuts
disk use and makes every training epoch cheap to read.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import audio as A
from . import configure_stdio
from .manifests import (
    Utterance,
    assign_splits,
    dataset_hash,
    index_openslr52,
    load_manifests,
    read_jsonl,
    summarize_splits,
    write_jsonl,
)
from .text import canonical_label, label_issue_flags

DEFAULT_SR = 16_000


# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #
def cmd_openslr52(args: argparse.Namespace) -> None:
    corrections: dict[str, str] = {}
    if args.corrections:
        for line in Path(args.corrections).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                corrections[parts[0].strip()] = "\t".join(parts[1:]).strip()

    rows = index_openslr52(
        args.raw,
        args.tsv,
        corrections=corrections or None,
    )
    # Cheap duration probe on a sample keeps indexing fast on 200k files.
    rows = _probe_durations(rows, sample=args.probe_sample)
    n = write_jsonl(args.out, rows)
    print(f"[openslr52] wrote {n} rows -> {args.out}")


def cmd_hf(args: argparse.Namespace) -> None:
    from datasets import Audio, load_dataset

    if args.corpus == "commonvoice":
        ds = load_dataset(
            args.repo,
            "si",
            split=None,
            trust_remote_code=False,
            token=os.environ.get("HF_TOKEN"),
        )
        text_key, speaker_key = "sentence", "client_id"
        source, lic = "commonvoice", "CC0-1.0"
    else:
        raise SystemExit(f"unknown corpus {args.corpus!r}")

    out: list[Utterance] = []
    for split_name, split_ds in ds.items():
        if split_name in {"other", "invalidated", "validated"} and args.corpus == "commonvoice":
            continue
        split_ds = split_ds.cast_column("audio", Audio(sampling_rate=None))
        for idx, row in enumerate(split_ds):
            text = row.get(text_key) or ""
            if not text.strip():
                continue
            utt_id = f"{source}_{split_name}_{idx:07d}"
            out.append(
                Utterance(
                    id=utt_id,
                    source=source,
                    text=text,
                    audio="",  # filled by `decode --from-hf`
                    speaker=str(row.get(speaker_key, "unknown")) if speaker_key else "unknown",
                    license=lic,
                    split=split_name,
                    meta={"hf_corpus": args.corpus, "hf_split": split_name, "hf_index": idx},
                )
            )
    n = write_jsonl(args.out, out)
    print(f"[{source}] wrote {n} rows -> {args.out}")


def _probe_durations(rows: list[Utterance], sample: int = 0) -> list[Utterance]:
    """Fill in durations. Sampling is enough for split sizing; decode fills the rest."""
    import soundfile as sf

    todo = rows if sample <= 0 else rows[:sample]
    for r in todo:
        try:
            info = sf.info(r.audio)
            r.duration = info.frames / float(info.samplerate)
        except Exception:
            r.duration = 0.0
    if sample > 0 and len(rows) > sample:
        est = sum(r.duration for r in todo) / max(1, len(todo))
        for r in rows[sample:]:
            r.duration = est
    return rows


# --------------------------------------------------------------------------- #
# Combine / split
# --------------------------------------------------------------------------- #
def cmd_combine(args: argparse.Namespace) -> None:
    raw = sorted(Path(args.raw).glob("raw_*.jsonl"))
    if not raw:
        raise SystemExit(f"no raw_*.jsonl in {args.raw}")
    rows: list[dict] = []
    for p in raw:
        chunk = list(read_jsonl(p))
        print(f"  {p.name}: {len(chunk)}")
        rows.extend(chunk)
    out = Path(args.out) / "all.jsonl"
    write_jsonl(out, rows)
    print(f"[combine] {len(rows)} utterances -> {out}")


def cmd_split(args: argparse.Namespace) -> None:
    rows = [Utterance(**{k: v for k, v in r.items() if k in Utterance.__dataclass_fields__})
            for r in read_jsonl(Path(args.raw) / "all.jsonl")]
    if args.freeze:
        frozen = json.loads(Path(args.freeze).read_text(encoding="utf-8"))
        by_id = {r.id: r for r in rows}
        for split_name, ids in frozen.items():
            for i in ids:
                if i in by_id:
                    by_id[i].split = split_name
    else:
        assign_splits(rows, seed=args.seed, test_frac=args.test_frac, dev_frac=args.dev_frac)

    out = Path(args.out)
    names = ("train", "dev", "test")
    for name in names:
        write_jsonl(out / f"{name}.jsonl", (r for r in rows if r.split == name))
    print(summarize_splits(rows))

    # Publishable, tiny, human-diffable split definition.
    frozen_out = {n: sorted(r.id for r in rows if r.split == n) for n in names}
    (out / "splits.json").write_text(json.dumps(frozen_out, indent=0), encoding="utf-8")
    print(f"[split] fingerprint train={dataset_hash(r.to_json() for r in rows if r.split == 'train')}")
    print(f"[split] wrote {out}/splits.json ({sum(len(v) for v in frozen_out.values())} ids)")


# --------------------------------------------------------------------------- #
# Decode
# --------------------------------------------------------------------------- #
def _decode_one(job: tuple[str, str, str, bool]) -> tuple[str, str, float, float, str]:
    """(src, dst, text, trim) -> (src, dst, duration, snr, error)."""
    src, dst, _text, do_trim = job
    try:
        y = A.load_audio(src, DEFAULT_SR)
        if do_trim:
            y = A.trim_silence(y, DEFAULT_SR)
        if y.size == 0:
            return src, dst, 0.0, 0.0, "empty_audio"
        y = A.normalize_peak(y, -3.0)
        A.save_flac(dst, y, DEFAULT_SR)
        return src, dst, A.duration_s(y, DEFAULT_SR), A.estimate_snr_db(y, DEFAULT_SR), ""
    except Exception as exc:  # noqa: BLE001 - one bad file must not kill the run
        return src, dst, 0.0, 0.0, f"{type(exc).__name__}: {exc}"


def _probe_ready(job: tuple[str, str, str, bool]) -> tuple[str, str, float, float, str]:
    """(src, dst, text, trim) -> duration/SNR for a file already in target format."""
    src, dst, _text, do_trim = job
    try:
        import soundfile as sf

        info = sf.info(src)
        if info.samplerate != DEFAULT_SR or info.channels != 1:
            return src, dst, 0.0, 0.0, "needs_decode"
        y = A.load_audio(src, DEFAULT_SR)
        return src, src, A.duration_s(y, DEFAULT_SR), A.estimate_snr_db(y, DEFAULT_SR), ""
    except Exception as exc:  # noqa: BLE001
        return src, dst, 0.0, 0.0, f"{type(exc).__name__}: {exc}"


def cmd_decode(args: argparse.Namespace) -> None:
    from datasets import Audio, load_dataset

    manifest_dir = Path(args.manifests)
    out_root = Path(args.out)
    rows: list[dict] = []
    for name in ("train", "dev", "test"):
        p = manifest_dir / f"{name}.jsonl"
        if p.exists():
            rows.extend(read_jsonl(p))
    if not rows:
        raise SystemExit(f"no manifests in {manifest_dir}")

    # Rows produced by `hf` have an empty audio path; resolve them from the
    # Hugging Face dataset once and cache the decoded FLAC.
    hf_rows = [r for r in rows if not r.get("audio")]
    if hf_rows:
        _materialize_hf(hf_rows, out_root, args)

    jobs: list[tuple[str, str, str, bool] | None] = []
    done: dict[str, tuple[float, float, str]] = {}
    for r in rows:
        src = r.get("audio")
        if not src or not Path(src).exists():
            continue
        dst = out_root / r["source"] / f"{Path(src).stem}.flac"
        if dst.exists() and dst.stat().st_size > 0 and not args.overwrite:
            try:
                import soundfile as sf

                info = sf.info(str(dst))
                done[src] = (info.frames / float(info.samplerate), 0.0, str(dst))
            except Exception:
                done[src] = (float(r.get("duration") or 0.0), 0.0, str(dst))
            jobs.append(None)
            continue
        jobs.append((src, str(dst), r["text"], not args.no_trim))

    todo = [j for j in jobs if j is not None]
    print(f"[decode] {len(todo)} files to decode into {out_root}")
    errors: list[str] = []

    # A file already in target format only needs a probe, not a rewrite.
    # OpenSLR-52 ships 16 kHz mono PCM16 FLAC, so this saves 14 GB of copies.
    probe: list[tuple[str, str, str, bool]] = []
    rest: list[tuple[str, str, str, bool]] = []
    if args.in_place:
        probe = todo
    else:
        rest = list(todo)

    if probe:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, (src, dst, dur, snr, err) in enumerate(
                ex.map(_probe_ready, probe, chunksize=64), 1
            ):
                if err == "needs_decode":
                    rest.append((src, dst, "", not args.no_trim))
                elif err:
                    errors.append(f"{src}\t{err}")
                else:
                    done[src] = (dur, snr, src)
                if i % 5000 == 0 or i == len(probe):
                    print(f"  probe {i}/{len(probe)}  errors={len(errors)}")

    if rest:
        print(f"[decode] re-encoding {len(rest)} files -> {out_root}")
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(_decode_one, j) for j in rest]
            for i, fut in enumerate(as_completed(futures), 1):
                src, dst, dur, snr, err = fut.result()
                if err:
                    errors.append(f"{src}\t{err}")
                else:
                    done[src] = (dur, snr, dst)
                if i % 500 == 0 or i == len(futures):
                    print(f"  {i}/{len(futures)}  errors={len(errors)}")

    for r in rows:
        src = r.get("audio") or r.get("meta", {}).get("cached_audio", "")
        if src in done:
            dur, snr, path = done[src]
            r["audio"] = path
            r["duration"] = round(dur, 3)
            r.setdefault("meta", {})["snr_db"] = round(snr, 1)
            r["sampling_rate"] = DEFAULT_SR

    for name in ("train", "dev", "test"):
        sel = [r for r in rows if r["split"] == name]
        write_jsonl(manifest_dir / f"{name}.jsonl", sel)

    if errors:
        (manifest_dir / "decode_errors.tsv").write_text("\n".join(errors), encoding="utf-8")
        print(f"[decode] {len(errors)} failures written to {manifest_dir / 'decode_errors.tsv'}")
    print(f"[decode] done -> {manifest_dir}")


def _materialize_hf(rows: list[dict], out_root: Path, args: argparse.Namespace) -> None:
    """Decode the Hugging Face-hosted corpora once into local FLAC."""
    from datasets import Audio, load_dataset

    corpora = sorted({r["meta"]["hf_corpus"] for r in rows})
    for corpus in corpora:
        if corpus != "commonvoice":
            raise SystemExit(f"unsupported hf corpus {corpus!r}")
        ds = load_dataset(args.cv_repo, "si", split=None, token=os.environ.get("HF_TOKEN"))

        subset = [r for r in rows if r["meta"]["hf_corpus"] == corpus]
        for split_name in sorted({r["meta"]["hf_split"] for r in subset}):
            split_ds = ds[split_name].cast_column("audio", Audio(sampling_rate=None))
            wanted = {
                r["meta"]["hf_index"]: r
                for r in subset
                if r["meta"]["hf_split"] == split_name
            }
            for idx in sorted(wanted):
                target = wanted[idx]
                dst = out_root / "hf_cache" / corpus / f"{target['id']}.flac"
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    y = A.load_audio_from_array(split_ds[idx]["audio"], target_sr=DEFAULT_SR)
                    A.save_flac(dst, y, DEFAULT_SR)
                target["audio"] = str(dst)
                target.setdefault("meta", {})["cached_audio"] = str(dst)


# --------------------------------------------------------------------------- #
# QC
# --------------------------------------------------------------------------- #
def cmd_qc(args: argparse.Namespace) -> None:
    manifest_dir = Path(args.manifests)
    rows: list[dict] = []
    for name in ("train", "dev", "test"):
        p = manifest_dir / f"{name}.jsonl"
        if p.exists():
            rows.extend(read_jsonl(p))
    if not rows:
        raise SystemExit("no manifests to QC")

    flags: Counter = Counter()
    by_source: Counter = Counter()
    for r in rows:
        by_source[r["source"]] += 1
        for f in label_issue_flags(r["text"]):
            flags[f] += 1

    durs = [r.get("duration", 0.0) for r in rows if r.get("duration")]
    lines = ["# Label QC report", ""]
    lines.append(f"- utterances: {len(rows):,}")
    lines.append(f"- audio hours: {sum(durs) / 3600:,.1f}")
    if durs:
        import statistics

        lines.append(f"- median duration: {statistics.median(durs):.2f}s")
        lines.append(f"- p99 duration: {sorted(durs)[int(0.99 * len(durs)) - 1]:.2f}s")
        over30 = sum(1 for d in durs if d > 30.0)
        lines.append(f"- clips over 30s (need chunking): {over30:,}")
    lines += ["", "## Sources", "", "| source | utts |", "| --- | --- |"]
    lines += [f"| {s} | {n:,} |" for s, n in by_source.most_common()]
    lines += ["", "## Label flags", "", "| flag | utts | share |", "| --- | --- | --- |"]
    for f, n in flags.most_common():
        lines.append(f"| {f} | {n:,} | {100 * n / len(rows):.2f}% |")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:40]))
    print(f"\n[qc] report -> {out}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sw-prepare", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("openslr52", help="index OpenSLR-52 (the 224h Sinhala corpus)")
    a.add_argument("--raw", default="data/raw/slr52")
    a.add_argument("--tsv", default="data/raw/slr52/utt_spk_text.tsv")
    a.add_argument("--corrections", default=None, help="TSV of utt_id\\tcorrected_text")
    a.add_argument("--probe-sample", type=int, default=2000)
    a.add_argument("--out", default="data/manifests/raw_slr52.jsonl")
    a.set_defaults(func=cmd_openslr52)

    b = sub.add_parser("hf", help="index Common Voice-si")
    b.add_argument("corpus", choices=["commonvoice"])
    b.add_argument("--repo", default="mozilla-foundation/common_voice_17_0")
    b.add_argument("--out", required=True)
    b.set_defaults(func=cmd_hf)

    c = sub.add_parser("combine")
    c.add_argument("--raw", default="data/manifests")
    c.add_argument("--out", default="data/manifests")
    c.set_defaults(func=cmd_combine)

    d = sub.add_parser("split")
    d.add_argument("--raw", default="data/manifests")
    d.add_argument("--out", default="data/manifests")
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--test-frac", type=float, default=0.05)
    d.add_argument("--dev-frac", type=float, default=0.02)
    d.add_argument("--freeze", default=None, help="splits.json to reuse verbatim")
    d.set_defaults(func=cmd_split)

    e = sub.add_parser("decode")
    e.add_argument("--manifests", default="data/manifests")
    e.add_argument("--out", default="data/processed")
    e.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    e.add_argument("--no-trim", action="store_true")
    e.add_argument("--overwrite", action="store_true")
    e.add_argument(
        "--in-place",
        action="store_true",
        help="probe duration/SNR only, keep audio where it is (for corpora already in 16 kHz mono FLAC)",
    )
    e.add_argument("--cv-repo", default="mozilla-foundation/common_voice_17_0")
    e.set_defaults(func=cmd_decode)

    f = sub.add_parser("qc")
    f.add_argument("--manifests", default="data/manifests")
    f.add_argument("--out", default="reports/qc.md")
    f.set_defaults(func=cmd_qc)
    return p


def main(argv: list[str] | None = None) -> None:
    configure_stdio()
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
