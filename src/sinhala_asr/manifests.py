"""Unified manifests and reproducible, speaker-disjoint splits.

A *manifest* is a JSONL file, one utterance per line::

    {"id": "...", "source": "openslr52", "split": "train", "text": "...",
     "audio": "processed/openslr52/abc.flac", "duration": 4.21,
     "speaker": "spk_0123", "sampling_rate": 16000, "license": "CC-BY-SA-4.0"}

Everything downstream (feature extraction, training, evaluation, the public
benchmark release) reads manifests and nothing else. That is deliberate: it
means the splits can be published as a small text file and anyone can
reproduce a number without re-downloading or re-splitting anything.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Iterator

from .text import canonical_label

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus", ".sph"}


@dataclasses.dataclass
class Utterance:
    id: str
    source: str
    text: str
    audio: str
    duration: float = 0.0
    speaker: str = "unknown"
    split: str = "train"
    sampling_rate: int = 16_000
    license: str = "unknown"
    meta: dict = dataclasses.field(default_factory=dict)

    def to_json(self) -> dict:
        d = dataclasses.asdict(self)
        d["text"] = canonical_label(self.text)
        return d


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #
def write_jsonl(path: str | Path, rows: Iterable[Utterance | dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            d = row.to_json() if isinstance(row, Utterance) else row
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_manifests(paths: Iterable[str | Path]) -> list[dict]:
    rows: list[dict] = []
    for p in paths:
        rows.extend(read_jsonl(p))
    return rows


# --------------------------------------------------------------------------- #
# Raw corpus indexing
# --------------------------------------------------------------------------- #
def scan_audio_files(root: str | Path) -> dict[str, Path]:
    """Map file stem -> path for every audio file under ``root``.

    Stems are the join key because the Sinhala corpora are inconsistent about
    directory layout but consistent about the file name being the utterance id.
    """
    root = Path(root)
    found: dict[str, Path] = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            if p.stem in found:
                # Same id in two dirs: keep the first, but make it visible.
                print(f"[warn] duplicate stem {p.stem!r}: {found[p.stem]} vs {p}")
                continue
            found[p.stem] = p
    return found


def read_openslr52_tsv(tsv: str | Path) -> dict[str, tuple[str, str]]:
    """Parse ``utt_spk_text.tsv`` -> {utt_id: (speaker_id, transcript)}.

    The file is unheadered TSV: ``fileid \t userid \t transcription``.
    Some mirrors ship a header row; detect and skip it.
    """
    out: dict[str, tuple[str, str]] = {}
    with Path(tsv).open("r", encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            line = line.rstrip("\n").rstrip("\r")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            utt, spk, text = parts[0].strip(), parts[1].strip(), "\t".join(parts[2:])
            if i == 0 and utt.lower() in {"fileid", "file_id", "id"}:
                continue
            if not utt or not text.strip():
                continue
            out[utt] = (spk, text)
    return out


def index_openslr52(
    audio_root: str | Path,
    tsv: str | Path,
    *,
    min_duration: float = 0.3,
    max_duration: float = 30.0,
    corrections: dict[str, str] | None = None,
) -> list[Utterance]:
    """Join the SLR52 audio tree with its transcript TSV."""
    audio_by_stem = scan_audio_files(audio_root)
    tsv_rows = read_openslr52_tsv(tsv)
    print(f"[openslr52] {len(audio_by_stem)} audio files, {len(tsv_rows)} transcript rows")

    out: list[Utterance] = []
    missing_audio = 0
    for utt, (spk, text) in tsv_rows.items():
        path = audio_by_stem.get(utt)
        if path is None:
            missing_audio += 1
            continue
        if corrections and utt in corrections:
            text = corrections[utt]
        out.append(
            Utterance(
                id=f"slr52_{utt}",
                source="openslr52",
                text=text,
                audio=str(path),
                speaker=f"slr52_{spk}",
                license="CC-BY-SA-4.0",
            )
        )
    if missing_audio:
        print(f"[openslr52] {missing_audio} transcript rows had no audio file")
    return out


def index_simple_dir(
    root: str | Path,
    audio_paths: dict[str, Path],
    texts: dict[str, str],
    *,
    source: str,
    speaker: str = "unknown",
    license: str = "unknown",
) -> list[Utterance]:
    """Generic join used by CV/FLEURS/custom corpora: id -> (audio, text)."""
    out: list[Utterance] = []
    for utt_id, text in texts.items():
        path = audio_paths.get(utt_id)
        if path is None:
            continue
        out.append(
            Utterance(
                id=f"{source}_{utt_id}",
                source=source,
                text=text,
                audio=str(path),
                speaker=speaker,
                license=license,
            )
        )
    return out


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
def _stable_bucket(key: str, seed: int, mod: int = 10_000) -> int:
    h = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big") % mod


def assign_splits(
    rows: list[Utterance],
    *,
    seed: int = 42,
    test_frac: float = 0.05,
    dev_frac: float = 0.02,
) -> list[Utterance]:
    """Assign train/dev/test, keeping every speaker on exactly one side.

    Speaker leakage is the single biggest cause of optimistically wrong WER
    numbers in Sinhala ASR write-ups. Splitting by utterance hash is easier
    but leaks: the same talker in train and test inflates results.
    """
    by_source: dict[str, list[Utterance]] = defaultdict(list)
    for r in rows:
        by_source[r.source].append(r)

    for source, items in by_source.items():
        speakers: dict[str, list[Utterance]] = defaultdict(list)
        for r in items:
            speakers[r.speaker].append(r)

        order = sorted(speakers)  # deterministic
        rng = random.Random(f"{seed}:{source}")
        rng.shuffle(order)

        n_utts = sum(len(v) for v in speakers.values())
        target_test = n_utts * test_frac
        target_dev = n_utts * dev_frac
        test_s, dev_s = set(), set()
        acc = 0
        for spk in order:
            if acc < target_test:
                test_s.add(spk)
                acc += len(speakers[spk])
        acc = 0
        for spk in order:
            if spk in test_s:
                continue
            if acc < target_dev:
                dev_s.add(spk)
                acc += len(speakers[spk])

        # Corpora with a single speaker (or very few) cannot be split
        # speaker-disjointly; fall back to utterance-hash splitting and say so.
        if len(speakers) < 3:
            print(f"[split] {source}: only {len(speakers)} speaker(s), splitting by utterance hash")
            for r in items:
                b = _stable_bucket(r.id, seed)
                r.split = "test" if b < test_frac * 10_000 else ("dev" if b < (test_frac + dev_frac) * 10_000 else "train")
            continue

        for spk, spk_rows in speakers.items():
            split = "test" if spk in test_s else ("dev" if spk in dev_s else "train")
            for r in spk_rows:
                r.split = split
    return rows


def summarize_splits(rows: Iterable[Utterance]) -> str:
    counts: Counter = Counter()
    hours: Counter = Counter()
    for r in rows:
        counts[(r.source, r.split)] += 1
        hours[(r.source, r.split)] += r.duration
    lines = [f"{'source':<18}{'split':<8}{'utts':>9}{'hours':>9}"]
    for (source, split), n in sorted(counts.items()):
        lines.append(f"{source:<18}{split:<8}{n:>9}{hours[(source, split)] / 3600:>9.1f}")
    return "\n".join(lines)


def find_split_files(manifest_dir: str | Path) -> dict[str, Path]:
    d = Path(manifest_dir)
    return {s: d / f"{s}.jsonl" for s in ("train", "dev", "test") if (d / f"{s}.jsonl").exists()}


def dataset_hash(rows: Iterable[dict], keys: tuple[str, ...] = ("id", "text")) -> str:
    """Fingerprint of the reference text, for 'which split was this?' questions."""
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda x: x["id"]):
        h.update("|".join(str(r.get(k, "")) for k in keys).encode("utf-8"))
    return h.hexdigest()[:16]


_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def safe_id(s: str) -> str:
    return _SAFE.sub("_", s)[:120]
