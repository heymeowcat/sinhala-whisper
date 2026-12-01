"""Analyse a predictions.jsonl: what went wrong, not just how much.

    python scripts/error_analysis.py reports/zs_turbo_slr52/predictions.jsonl

Answers the questions a WER number cannot:

* **Wrong script.** Whisper occasionally decodes Sinhala as Tibetan, Devanagari
  or Cyrillic. A 400% WER and a 400% WER made of Tibetan are different failures.
* **Repetition loops.** The classic Whisper failure on under-represented
  languages: one n-gram repeated forever. Costs WER quadratically and is
  invisible in a corpus average.
* **Where the errors concentrate.** Per-utterance WER buckets, plus the worst
  examples with reference and hypothesis side by side, which is what goes in the
  model card.

Read-only; prints a markdown report.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SCRIPT_RANGES = [
    ("sinhala", 0x0D80, 0x0DFF),
    ("devanagari", 0x0900, 0x097F),
    ("bengali", 0x0980, 0x09FF),
    ("gurmukhi", 0x0A00, 0x0A7F),
    ("gujarati", 0x0A80, 0x0AFF),
    ("tamil", 0x0B80, 0x0BFF),
    ("telugu", 0x0C00, 0x0C7F),
    ("kannada", 0x0C80, 0x0CFF),
    ("malayalam", 0x0D00, 0x0D7F),
    ("thai", 0x0E00, 0x0E7F),
    ("tibetan", 0x0F00, 0x0FFF),
    ("myanmar", 0x1000, 0x109F),
    ("cyrillic", 0x0400, 0x04FF),
    ("arabic", 0x0600, 0x06FF),
    ("hebrew", 0x0590, 0x05FF),
    ("greek", 0x0370, 0x03FF),
    ("hangul", 0xAC00, 0xD7AF),
    ("hiragana", 0x3040, 0x309F),
    ("katakana", 0x30A0, 0x30FF),
    ("han", 0x4E00, 0x9FFF),
]


def script_of(ch: str) -> str | None:
    o = ord(ch)
    for name, lo, hi in SCRIPT_RANGES:
        if lo <= o <= hi:
            return name
    if ch.isascii() and ch.isalpha():
        return "latin"
    return None


def dominant_script(text: str) -> str:
    counts: collections.Counter[str] = collections.Counter()
    for ch in text:
        s = script_of(ch)
        if s:
            counts[s] += 1
    if not counts:
        return "<no letters>"
    return counts.most_common(1)[0][0]


def loop_length(words: list[str], max_n: int = 4, min_repeats: int = 3) -> int:
    """Longest n-gram repeated at least ``min_repeats`` times, else 0."""
    for n in range(max_n, 0, -1):
        if len(words) < n * min_repeats:
            continue
        grams = collections.Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
        top = grams.most_common(1)[0] if grams else ((), 0)
        if top[1] >= min_repeats:
            return n
    return 0


def main() -> None:
    from sinhala_asr import configure_stdio
    from sinhala_asr.scoring import score_utterances

    configure_stdio()
    p = argparse.ArgumentParser()
    p.add_argument("preds", help="predictions.jsonl from evaluate.py")
    p.add_argument("--title", default=None)
    p.add_argument("--worst", type=int, default=8, help="how many worst utterances to quote")
    p.add_argument("--out", default=None, help="write markdown here instead of stdout")
    args = p.parse_args()

    rows = [json.loads(line) for line in Path(args.preds).read_text(encoding="utf-8").splitlines() if line.strip()]
    n = len(rows)
    scores = score_utterances(rows)
    per_utt = {s.id: s for s in scores}

    scripts = collections.Counter(dominant_script(r["hyp"]) for r in rows)
    loops = 0
    loop_examples = []
    for r in rows:
        nrep = loop_length(r["hyp"].split())
        if nrep:
            loops += 1
            if len(loop_examples) < 3:
                loop_examples.append(r)

    buckets = collections.Counter()
    for s in scores:
        w = s.utt_wer
        if s.ref_words == 0:
            key = "no reference words"
        elif w <= 0.1:
            key = "0-10%"
        elif w <= 0.25:
            key = "10-25%"
        elif w <= 0.5:
            key = "25-50%"
        elif w <= 1.0:
            key = "50-100%"
        else:
            key = ">100%"
        buckets[key] += 1

    order = ["0-10%", "10-25%", "25-50%", "50-100%", ">100%", "no reference words"]
    # Quote utterances long enough for a word error to mean something: a
    # two-word reference at 200% is usually a segmentation difference, not a
    # recognition failure, and it swamps the list.
    candidates = [s for s in scores if s.ref_words >= 6]
    if len(candidates) < args.worst:
        candidates = [s for s in scores if s.ref_words]
    worst = sorted(
        candidates,
        key=lambda s: (s.utt_wer, s.ref_words),
        reverse=True,
    )[: args.worst]

    total = sum(s.ref_words for s in scores)
    errors = sum(s.errors for s in scores)
    lines = [
        f"# Error analysis: {args.title or Path(args.preds).parent.name}",
        "",
        f"- utterances: {n:,}",
        f"- corpus WER: {100.0 * errors / max(1, total):.2f}% ({errors:,} errors / {total:,} reference words)",
        "",
        "## Script of the hypothesis",
        "",
        "| dominant script | utts | share |",
        "| --- | ---: | ---: |",
    ]
    for name, count in scripts.most_common():
        lines.append(f"| {name} | {count:,} | {100.0 * count / n:.1f}% |")
    lines += [
        "",
        "Non-Sinhala here is not accent noise. It means the model decided the audio",
        "was a different language, so every token is wrong and no downstream",
        "normalisation can rescue it.",
        "",
        "## Degenerate output",
        "",
        f"- utterances containing a repeated n-gram (>=3x): {loops:,} ({100.0 * loops / n:.1f}%)",
    ]
    for r in loop_examples:
        lines.append(f"  - `{r['hyp'][:70]}...`")
    lines += ["", "## Per-utterance WER distribution", "", "| WER band | utts | share |", "| --- | ---: | ---: |"]
    for key in order:
        if buckets.get(key):
            c = buckets[key]
            lines.append(f"| {key} | {c:,} | {100.0 * c / n:.1f}% |")
    lines += ["", "## Worst utterances", ""]
    for s in worst:
        lines.append(f"- `{s.id}` — WER {100.0 * s.utt_wer:.0f}%, ref {s.ref_words} words")
        lines.append(f"  - ref: `{s.ref}`")
        lines.append(f"  - hyp: `{s.hyp[:200]}`")

    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"[analysis] -> {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
