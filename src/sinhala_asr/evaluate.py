"""Evaluate a Whisper checkpoint on a Sinhala test manifest.

    python -m sinhala_asr.evaluate --model runs/turbo/final --manifests data/manifests --split test

Writes ``predictions.jsonl``, ``metrics.json`` and ``report.md`` so a result in
a model card can always be traced back to concrete hypotheses.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import audio as A
from . import configure_stdio
from .inference import Transcriber, chunk_long_audio
from .manifests import read_jsonl
from .scoring import aggregate, aggregate_by_source, markdown_report, save_json, score_utterances


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sw-eval")
    p.add_argument("--model", default=None, help="HF id or local checkpoint dir")
    p.add_argument(
        "--predictions",
        default=None,
        help="re-score an existing predictions.jsonl instead of running a model "
        "(same hypotheses, new normalisation — no GPU needed)",
    )
    p.add_argument("--manifests", default="data/manifests")
    p.add_argument("--split", default="test", choices=["test", "dev", "train"])
    p.add_argument("--manifest", default=None, help="explicit jsonl instead of --split")
    p.add_argument("--source", default=None, help="only score this source (e.g. fleurs)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-beams", type=int, default=1)
    p.add_argument("--device", default=None)
    p.add_argument("--chunk-long", action="store_true", help="split >28 s audio at silence")
    p.add_argument("--drop-latin", action="store_true",
                   help="diagnostic: delete Latin words before scoring instead of normalising")
    p.add_argument("--strip-joiners", action="store_true", help="diagnostic: ignore ZWJ/ZWNJ")
    p.add_argument("--out-dir", default="reports")
    p.add_argument("--name", default=None)
    return p


def main(argv: list[str] | None = None) -> None:
    configure_stdio()
    args = build_parser().parse_args(argv)

    if args.predictions:
        # Re-scoring path: same hypotheses, new normalisation. Lets a change to
        # the metric be applied to an existing baseline without re-running a
        # model, which is the difference between "the numbers changed" and
        # "the model changed".
        manifest = Path(args.predictions)
        preds = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not preds:
            raise SystemExit(f"no predictions in {manifest}")
        if args.limit:
            preds = preds[: args.limit]
        print(f"[eval] re-scoring {len(preds)} saved hypotheses from {manifest}")
    else:
        if not args.model:
            raise SystemExit("--model is required unless --predictions is given")
        manifest = Path(args.manifest) if args.manifest else Path(args.manifests) / f"{args.split}.jsonl"
        rows = [r for r in read_jsonl(manifest) if r.get("text")]
        if args.source:
            wanted = {s.strip() for s in args.source.split(",")}
            rows = [r for r in rows if r.get("source") in wanted]
        if args.limit:
            rows = rows[: args.limit]
        if not rows:
            raise SystemExit(f"no rows selected from {manifest}")

        from tqdm import tqdm

        tr = Transcriber(
            args.model,
            device=args.device,
            batch_size=args.batch_size,
            num_beams=args.num_beams,
        )
        print(f"[eval] {len(rows)} utterances from {manifest} on {tr.device} ({tr.dtype})")

        preds: list[dict] = []
        buf_waves: list = []
        buf_rows: list[dict] = []

        def flush() -> None:
            if not buf_rows:
                return
            hyps = tr.transcribe_arrays(buf_waves)
            for row, hyp in zip(buf_rows, hyps):
                preds.append({"id": row["id"], "source": row["source"], "ref": row["text"], "hyp": hyp})
            buf_waves.clear()
            buf_rows.clear()

        with tqdm(total=len(rows), unit="utt") as bar:
            for row in rows:
                y = A.load_audio(row["audio"], 16_000)
                if args.chunk_long:
                    for chunk in chunk_long_audio(y):
                        buf_waves.append(chunk)
                        buf_rows.append(row)
                else:
                    buf_waves.append(y[: 30 * 16_000])
                    buf_rows.append(row)
                bar.update(1)
                if len(buf_waves) >= args.batch_size:
                    flush()
            flush()

        # Chunked rows appear once per chunk; merge their hypotheses in order.
        if args.chunk_long:
            merged: dict[str, dict] = {}
            order: list[str] = []
            for p in preds:
                if p["id"] not in merged:
                    merged[p["id"]] = dict(p)
                    order.append(p["id"])
                else:
                    merged[p["id"]]["hyp"] = (merged[p["id"]]["hyp"] + " " + p["hyp"]).strip()
            preds = [merged[i] for i in order]

    scores = score_utterances(
        preds,
        keep_latin=not args.drop_latin,
        strip_joiners_flag=args.strip_joiners,
    )
    overall = aggregate(scores)
    by_source = aggregate_by_source(scores)

    # Comparability matrix. Public Sinhala numbers almost never say whether they
    # strip ZWJ/ZWNJ or drop Latin words, and both swing WER by several points.
    # Reporting all three costs one extra pass over the hypotheses and removes
    # the excuse for an incomparable table.
    diagnostics: dict[str, dict] = {}
    if not args.strip_joiners:
        diagnostics["joiners_insensitive"] = aggregate(
            score_utterances(preds, keep_latin=not args.drop_latin, strip_joiners_flag=True)
        )
    if not args.drop_latin:
        n_latin = sum(1 for p in preds if any(c.isascii() and c.isalpha() for c in p["hyp"]))
        if n_latin:
            diagnostics["latin_dropped"] = aggregate(
                score_utterances(preds, keep_latin=False, strip_joiners_flag=args.strip_joiners)
            )
    if diagnostics:
        diagnostics["_utts_with_latin_hyp"] = sum(
            1 for p in preds if any(c.isascii() and c.isalpha() for c in p["hyp"])
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or (Path(args.model).name if args.model else manifest.parent.name) or "model"

    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for s in scores:
            fh.write(
                json.dumps(
                    {"id": s.id, "source": s.source, "ref": s.ref, "hyp": s.hyp},
                    ensure_ascii=False,
                )
                + "\n"
            )

    extra = {
        "batch_size": args.batch_size,
        "num_beams": args.num_beams,
        "chunk_long": args.chunk_long,
        "drop_latin": args.drop_latin,
        "strip_joiners": args.strip_joiners,
    }
    if args.predictions:
        extra["rescored_from"] = str(manifest)
    payload = {"model": args.model or f"rescored:{manifest}", "manifest": str(manifest),
               "overall": overall, "by_source": by_source, "settings": extra,
               "diagnostics": diagnostics}
    save_json(out_dir / "metrics.json", payload)
    (out_dir / "report.md").write_text(
        markdown_report(name, str(manifest), overall, by_source, extra, diagnostics),
        encoding="utf-8",
    )

    print(json.dumps({"overall": overall, "by_source": by_source}, indent=2, ensure_ascii=False))
    print(f"[eval] wrote {out_dir}/report.md")


if __name__ == "__main__":
    main(sys.argv[1:])
