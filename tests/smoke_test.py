"""Fast checks for the parts that do not need torch.

    python tests/smoke_test.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sinhala_asr.manifests import Utterance, assign_splits, summarize_splits  # noqa: E402
from sinhala_asr.scoring import aggregate, aggregate_by_source, markdown_report, score_utterances  # noqa: E402
from sinhala_asr.text import (  # noqa: E402
    canonical_label,
    has_sinhala,
    label_issue_flags,
    normalize_for_eval,
    sinhala_ratio,
    strip_joiners,
)

ZWJ = "\u200d"


def test_normalisation() -> None:
    raw = "  ශ්‍රී ලංකාව ,  ලස්සන   රටකි . "
    canon = canonical_label(raw)
    assert canon == "ශ්‍රී ලංකාව, ලස්සන රටකි."
    # Idempotent
    assert canonical_label(canon) == canon
    # ZWJ conjunct survives
    assert ZWJ in canon
    assert strip_joiners(canon) != canon

    # Decimals must not be split
    assert canonical_label("2.2 ලීටර්") == "2.2 ලීටර්"

    # Eval normalisation removes punctuation and lowercases Latin only
    ev = normalize_for_eval("හෙලෝ, YouTube එකේ!")
    assert ev == "හෙලෝ youtube එකේ", ev
    # Sinhala is untouched (no case), joiners preserved
    assert ZWJ in normalize_for_eval(f"ශ්{ZWJ}රී")

    assert has_sinhala("abc සිංහල")
    assert not has_sinhala("only english")
    assert 0.9 < sinhala_ratio("සිංහල භාෂාව") <= 1.0

    flags = label_issue_flags("සිංහල  පදය")
    assert "double_space" in flags
    assert "empty" in label_issue_flags("")
    assert "zwj" in label_issue_flags(f"ශ්{ZWJ}රී")
    print("  text: ok")


def test_scoring() -> None:
    rows = [
        {"id": "a", "source": "read", "ref": "මම පාසල් යනවා", "hyp": "මම පාසල් යනවා"},
        {"id": "b", "source": "read", "ref": "මම පාසල් යනවා", "hyp": "මම ගෙදර යනවා"},
        {"id": "c", "source": "news", "ref": "එය ලස්සනයි", "hyp": ""},
    ]
    scores = score_utterances(rows)
    assert len(scores) == 3
    assert scores[0].errors == 0
    assert scores[1].errors == 1  # one substitution
    assert scores[2].errors == 2  # two deletions
    overall = aggregate(scores)
    # 3 errors over 3+3+2 = 8 reference words
    assert abs(overall["wer"] - 37.5) < 0.01, overall["wer"]
    assert overall["n"] == 3
    by_src = aggregate_by_source(scores)
    assert by_src["read"]["wer"] == round(100 * 1 / 6, 2)
    assert by_src["news"]["empty_hyp_rate"] == 100.0
    md = markdown_report("test", "test.jsonl", overall, by_src, {"num_beams": 1})
    assert "| **all** |" in md
    print("  scoring: ok")


def test_splits() -> None:
    rows = []
    for spk in range(20):
        for i in range(10):
            rows.append(
                Utterance(
                    id=f"u{spk}_{i}",
                    source="openslr52",
                    text=f"වචන {i}",
                    audio=f"/x/{spk}_{i}.flac",
                    speaker=f"slr52_spk{spk}",
                    duration=5.0,
                )
            )
    assign_splits(rows, seed=7, test_frac=0.2, dev_frac=0.1)
    train_spk = {r.speaker for r in rows if r.split == "train"}
    test_spk = {r.speaker for r in rows if r.split == "test"}
    dev_spk = {r.speaker for r in rows if r.split == "dev"}
    assert not (train_spk & test_spk), "speaker leakage train/test"
    assert not (train_spk & dev_spk), "speaker leakage train/dev"
    assert not (dev_spk & test_spk), "speaker leakage dev/test"
    assert len(test_spk) == 4, len(test_spk)

    # Determinism
    rows2 = [Utterance(**{**r.__dict__}) for r in rows]
    for r in rows2:
        r.split = "train"
    assign_splits(rows2, seed=7, test_frac=0.2, dev_frac=0.1)
    assert [(r.id, r.split) for r in rows] == [(r.id, r.split) for r in rows2]

    # Single-speaker corpora fall back to hash split instead of exploding
    single = [
        Utterance(id=f"s{i}", source="solo", text="x", audio="/x", speaker="only", duration=1.0)
        for i in range(100)
    ]
    assign_splits(single, seed=1, test_frac=0.2, dev_frac=0.1)
    assert len({r.split for r in single}) >= 2
    print("  splits: ok")
    print("  " + summarize_splits(rows).replace("\n", "\n  "))


def test_manifest_roundtrip(tmp: Path = ROOT / "reports" / "_smoke") -> None:
    from sinhala_asr.manifests import read_jsonl, write_jsonl

    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / "rows.jsonl"
    rows = [Utterance(id="1", source="x", text="  හෙලෝ  ලෝකය  ", audio="a.flac")]
    write_jsonl(path, rows)
    got = list(read_jsonl(path))
    assert got[0]["text"] == "හෙලෝ ලෝකය"
    json.dumps(got)
    print("  manifests: ok")


if __name__ == "__main__":
    for fn in (test_normalisation, test_scoring, test_splits, test_manifest_roundtrip):
        print(f"{fn.__name__}:")
        fn()
    print("all smoke tests passed")
