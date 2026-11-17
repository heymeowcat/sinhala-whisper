"""WER/CER scoring with per-source breakdown and bootstrap confidence intervals.

Errors are counted from jiwer's per-sentence alignments so corpus-level and
per-utterance rates agree. Confidence intervals bootstrap over utterances.
"""

from __future__ import annotations

import dataclasses
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .text import normalize_for_eval, strip_joiners


@dataclasses.dataclass
class UttScore:
    id: str
    source: str
    ref: str
    hyp: str
    ref_words: int
    sub: int
    dele: int
    ins: int
    # CER with whitespace, and CER after removing it (METHOD.md).
    ref_chars: int
    char_errors: int
    ref_chars_ns: int
    char_errors_ns: int

    @property
    def errors(self) -> int:
        return self.sub + self.dele + self.ins

    @property
    def utt_wer(self) -> float:
        return self.errors / self.ref_words if self.ref_words else float("nan")


def _count_alignments(alignments) -> tuple[int, int, int, int]:
    """(sub, del, ins, hits) from one sentence's list of alignment chunks."""
    sub = dele = ins = hits = 0
    for ch in alignments:
        span = ch.ref_end_idx - ch.ref_start_idx
        hyp_span = ch.hyp_end_idx - ch.hyp_start_idx
        if ch.type == "equal":
            hits += span
        elif ch.type == "substitute":
            sub += span
        elif ch.type == "delete":
            dele += span
        elif ch.type == "insert":
            ins += hyp_span
    return sub, dele, ins, hits


def score_utterances(
    rows: Iterable[dict],
    *,
    keep_latin: bool = True,
    strip_joiners_flag: bool = False,
) -> list[UttScore]:
    """``rows`` need ``id``, ``source``, ``ref``, ``hyp``."""
    import jiwer

    prepared: list[tuple[dict, str, str]] = []
    for row in rows:
        r_n = normalize_for_eval(row["ref"], keep_latin=keep_latin)
        h_n = normalize_for_eval(row["hyp"], keep_latin=keep_latin)
        if strip_joiners_flag:
            r_n, h_n = strip_joiners(r_n), strip_joiners(h_n)
        if not r_n:
            continue
        prepared.append((row, r_n, h_n))
    if not prepared:
        return []

    refs = [r for _, r, _ in prepared]
    hyps = [h for _, _, h in prepared]

    word_out = jiwer.process_words(refs, hyps)
    char_out = jiwer.process_characters(refs, hyps)
    # Same hypotheses, whitespace ignored. Computed separately rather than by
    # subtracting space operations, because jiwer aligns the stripped strings
    # differently and the honest number is the one the alignment gives.
    refs_ns = ["".join(r.split()) for r in refs]
    hyps_ns = ["".join(h.split()) for h in hyps]
    char_ns_out = jiwer.process_characters(refs_ns, hyps_ns)

    scores: list[UttScore] = []
    for i, (row, r_n, h_n) in enumerate(prepared):
        s_w, d_w, i_w, h_w = _count_alignments(word_out.alignments[i])
        s_c, d_c, i_c, _ = _count_alignments(char_out.alignments[i])
        s_n, d_n, i_n, _ = _count_alignments(char_ns_out.alignments[i])
        scores.append(
            UttScore(
                id=str(row["id"]),
                source=str(row.get("source", "unknown")),
                ref=r_n,
                hyp=h_n,
                ref_words=s_w + d_w + h_w,
                sub=s_w,
                dele=d_w,
                ins=i_w,
                ref_chars=len(r_n),
                char_errors=s_c + d_c + i_c,
                ref_chars_ns=len(refs_ns[i]),
                char_errors_ns=s_n + d_n + i_n,
            )
        )
    return scores


def aggregate(scores: Sequence[UttScore], *, n_boot: int = 1000, seed: int = 0) -> dict:
    if not scores:
        return {"n": 0, "wer": float("nan"), "cer": float("nan"), "cer_nospace": float("nan")}
    err = np.array([s.errors for s in scores], dtype=np.float64)
    refw = np.array([s.ref_words for s in scores], dtype=np.float64)
    cerr = np.array([s.char_errors for s in scores], dtype=np.float64)
    refc = np.array([s.ref_chars for s in scores], dtype=np.float64)
    nserr = np.array([s.char_errors_ns for s in scores], dtype=np.float64)
    nrefc = np.array([s.ref_chars_ns for s in scores], dtype=np.float64)

    wer = float(err.sum() / max(refw.sum(), 1))
    cer = float(cerr.sum() / max(refc.sum(), 1))
    cer_ns = float(nserr.sum() / max(nrefc.sum(), 1))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(scores), size=(n_boot, len(scores)))
    w_boot = err[idx].sum(axis=1) / np.maximum(refw[idx].sum(axis=1), 1)
    c_boot = cerr[idx].sum(axis=1) / np.maximum(refc[idx].sum(axis=1), 1)
    ns_boot = nserr[idx].sum(axis=1) / np.maximum(nrefc[idx].sum(axis=1), 1)

    # Per-utterance median is the number that answers "how often is this good?",
    # which a corpus-level mean over 10% catastrophic clips cannot.
    ns_utt = [s.char_errors_ns / max(1, s.ref_chars_ns) for s in scores]
    wc_mismatch = np.mean([len(s.ref.split()) != len(s.hyp.split()) for s in scores])

    return {
        "n": len(scores),
        "wer": round(100 * wer, 2),
        "wer_ci95": [
            round(100 * float(np.percentile(w_boot, 2.5)), 2),
            round(100 * float(np.percentile(w_boot, 97.5)), 2),
        ],
        "cer": round(100 * cer, 2),
        "cer_ci95": [
            round(100 * float(np.percentile(c_boot, 2.5)), 2),
            round(100 * float(np.percentile(c_boot, 97.5)), 2),
        ],
        "cer_nospace": round(100 * cer_ns, 2),
        "cer_nospace_ci95": [
            round(100 * float(np.percentile(ns_boot, 2.5)), 2),
            round(100 * float(np.percentile(ns_boot, 97.5)), 2),
        ],
        "cer_nospace_median": round(100 * float(np.median(ns_utt)), 2),
        "word_count_mismatch_rate": round(100 * float(wc_mismatch), 2),
        "ref_words": int(refw.sum()),
        "errors": int(err.sum()),
        "empty_hyp_rate": round(100 * float(np.mean([len(s.hyp.strip()) == 0 for s in scores])), 2),
    }


def aggregate_by_source(scores: Sequence[UttScore]) -> dict[str, dict]:
    grouped: dict[str, list[UttScore]] = defaultdict(list)
    for s in scores:
        grouped[s.source].append(s)
    return {src: aggregate(v) for src, v in sorted(grouped.items())}


def markdown_report(
    model_name: str,
    manifest: str,
    overall: dict,
    by_source: dict[str, dict],
    extra: dict | None = None,
    diagnostics: dict[str, dict] | None = None,
) -> str:
    lines = [f"# Evaluation: `{model_name}`", "", f"Test manifest: `{manifest}`", ""]
    lines += [
        "| test set | utts | WER % | 95% CI | CER % | 95% CI | CER-ns % | empty hyp % |",
        "| --- | ---: | ---: | --- | ---: | --- | ---: | ---: |",
    ]
    for src, m in by_source.items():
        lines.append(
            f"| {src} | {m['n']:,} | {m['wer']:.2f} | {m['wer_ci95'][0]:.2f}-{m['wer_ci95'][1]:.2f} "
            f"| {m['cer']:.2f} | {m['cer_ci95'][0]:.2f}-{m['cer_ci95'][1]:.2f} "
            f"| {m['cer_nospace']:.2f} | {m['empty_hyp_rate']:.2f} |"
        )
    lines.append(
        f"| **all** | {overall['n']:,} | **{overall['wer']:.2f}** | "
        f"{overall['wer_ci95'][0]:.2f}-{overall['wer_ci95'][1]:.2f} | {overall['cer']:.2f} | "
        f"{overall['cer_ci95'][0]:.2f}-{overall['cer_ci95'][1]:.2f} | {overall['cer_nospace']:.2f} | "
        f"{overall['empty_hyp_rate']:.2f} |"
    )
    lines += [
        "",
        f"`CER-ns` is character error rate with all whitespace removed from both sides.",
        f"Median per-utterance CER-ns: **{overall['cer_nospace_median']:.2f}%**. Utterances whose",
        f"hypothesis has a different word count than the reference: "
        f"**{overall['word_count_mismatch_rate']:.1f}%**.",
        "",
        "Read those together. Sinhala word boundaries are not consistently annotated —",
        "`අපගේ` and `අප ගේ` are the same word written two ways — so a system can lose",
        "large WER on segmentation alone while getting every character right. WER stays",
        "the headline number because that is what published Sinhala results report, but",
        "CER-ns is the one that says how much of the text is actually wrong.",
    ]
    if diagnostics:
        lines += [
            "",
            "## Comparability matrix",
            "",
            "The same hypotheses scored under the normalisations other Sinhala",
            "papers use. Differences here are not model quality; they are the",
            "cost of a normalisation choice, and they are several WER points wide.",
            "",
            "| scoring rule | WER % | CER % | empty hyp % |",
            "| --- | ---: | ---: | ---: |",
            f"| primary | {overall['wer']:.2f} | {overall['cer']:.2f} | {overall['empty_hyp_rate']:.2f} |",
        ]
        labels = {
            "joiners_insensitive": "ZWJ/ZWNJ stripped",
            "latin_dropped": "Latin words deleted",
        }
        for key, m in diagnostics.items():
            if key.startswith("_"):
                continue
            label = labels.get(key, key)
            lines.append(
                f"| {label} | {m['wer']:.2f} | {m['cer']:.2f} | {m['empty_hyp_rate']:.2f} |"
            )
        n_latin = diagnostics.get("_utts_with_latin_hyp")
        if n_latin:
            lines += [
                "",
                f"- hypotheses containing Latin characters: {n_latin:,} "
                f"({100.0 * n_latin / max(1, overall['n']):.1f}%)",
            ]
    if extra:
        lines += ["", "## Inference settings", ""]
        for k, v in extra.items():
            lines.append(f"- {k}: `{v}`")
    return "\n".join(lines) + "\n"


def save_json(path: str | Path, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
