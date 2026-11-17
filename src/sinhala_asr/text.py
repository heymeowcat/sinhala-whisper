"""Sinhala text handling: label canonicalisation and WER-safe normalisation.

Two different normalisations are needed and mixing them up is one of the most
common reasons Sinhala ASR numbers are not comparable across papers:

``canonical_label``
    Used when building training targets. It preserves orthography that carries
    meaning (ZWJ/ZWNJ, geminates, vowel length) and only removes noise.

``normalize_for_eval``
    Used when scoring. It removes things no ASR system can be expected to
    predict reliably (punctuation, casing, extra spaces) so WER is comparable.

Sinhala orthography notes
-------------------------
* ``ZWJ``  U+200D  is *meaningful*: it forms conjuncts such as
  ``ක්‍ර`` (rakaransaya) and ``ශ්‍රී``. Never strip it blindly.
* ``ZWNJ`` U+200C  is *meaningful*: it blocks a conjunct (e.g. ``ක්‌ර``).
* Geminate consonants and long vowels are contrastive. "Fixing" them changes
  the word. The OpenSLR-52 transcripts are known to contain errors of exactly
  this kind (Warusawithana et al. measured ~15.9% WER impact), so label quality
  is a first-class concern for this project, not an afterthought.
* Sinhala has no case. Latin script inside Sinhala sentences is code-switching
  and must be kept, not deleted.
"""

from __future__ import annotations

import re
import unicodedata

ZWJ = "\u200d"
ZWNJ = "\u200c"

SINHALA_RANGE = (0x0D80, 0x0DFF)

# Characters that are pure presentation noise in transcribed data.
_NOISE_CHARS = dict.fromkeys(
    [
        "\u00ad",  # soft hyphen
        "\ufeff",  # BOM / zero width no-break space
        "\u200b",  # zero width space
        "\u200e",  # LRM
        "\u200f",  # RLM
        "\u202a",
        "\u202b",
        "\u202c",
        "\u202d",
        "\u202e",
    ]
)

# Typographic variants -> ASCII equivalents.
_VARIANTS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u00ab": '"',
        "\u00bb": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\u00a0": " ",
        "\u2007": " ",
        "\u202f": " ",
        "\u2009": " ",
        "\u200a": " ",
        "\u3000": " ",
    }
)

# Whitespace plus invisible separators that Windows/Excel exports love.
_SPACE_RE = re.compile(r"[\s\u200b\u200c\u200d\ufeff]+")
# ZWJ/ZWNJ need their own handling: they are not whitespace for us.
_SPACE_NO_JOINER_RE = re.compile(r"[^\S\u200b\u200c\u200d\ufeff]+|\u200b|\ufeff")
_MULTI_PUNCT_RE = re.compile(r"([.,!?;:])\1+")
_LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")
_SINHALA_CHAR_RE = re.compile(r"[\u0D80-\u0DFF]")
_DIGIT_RE = re.compile(r"\d+")

# Whisper emits these when it is confused; they are never valid transcripts.
_HALLUCINATION_PATTERNS = [
    re.compile(r"^\s*(සම්පූර්ණ|උපසිරැසි|subtitles? by|thanks? for watching).*$", re.I),
]


def _strip_noise(text: str) -> str:
    text = text.translate(_NOISE_CHARS)
    text = text.replace("\x00", "")
    return text


def _collapse_spaces(text: str) -> str:
    """Collapse whitespace, drop spaces before punctuation, keep joiners intact."""
    text = re.sub(r"[ \t\r\n\f\v]+", " ", text)
    text = re.sub(r" +([,.;:!?])", r"\1", text)
    return text.strip()


def canonical_label(text: str) -> str:
    """Normalise a transcript for use as a training target.

    Idempotent. Does not change spelling, does not remove punctuation that the
    speaker plausibly produced, does not touch ZWJ/ZWNJ.
    """
    if text is None:
        return ""
    text = _strip_noise(str(text))
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_VARIANTS)
    # Drop characters that are literally invisible in the source but survive
    # copy/paste from web pages.
    text = text.replace("\u200b", "")
    text = _MULTI_PUNCT_RE.sub(r"\1", text)
    text = _collapse_spaces(text)
    # A trailing space after the final punctuation is what the reference
    # formatters produce, but it adds noise to the tokenizer; drop it.
    text = text.rstrip(" ")
    return text


def normalize_for_eval(text: str, *, keep_latin: bool = True) -> str:
    """Normalisation applied to both references and hypotheses before scoring.

    * NFKC so composed/decomposed Sinhala compare equal.
    * Punctuation removed (Whisper's punctuation is not a WER target here).
    * Latin lowercased when ``keep_latin`` so ``YouTube``/``youtube`` match.
    * ZWJ/ZWNJ preserved: they are orthographic, not punctuation.
    """
    if text is None:
        return ""
    text = _strip_noise(str(text))
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_VARIANTS)

    # Remove punctuation but keep joiners, letters, digits.
    text = re.sub(r"[.,!?;:\"()\[\]{}<>/\\|@#$%^&*_=+~`]", " ", text)
    text = text.replace("-", " ")
    if not keep_latin:
        text = _LATIN_WORD_RE.sub(" ", text)

    # Keep ZWJ/ZWNJ glued to their neighbours; collapse everything else.
    text = re.sub(r"[ \t\r\n\f\v]+", " ", text)
    text = text.strip()
    if keep_latin:
        text = _lower_latin(text)
    return text


def _lower_latin(text: str) -> str:
    """Lowercase only the Latin segments, leaving Sinhala untouched."""
    return _LATIN_WORD_RE.sub(lambda m: m.group(0).lower(), text)


def strip_joiners(text: str) -> str:
    """Diagnostic only: score with and without joiners to size their effect."""
    return text.replace(ZWJ, "").replace(ZWNJ, "")


def has_sinhala(text: str) -> bool:
    return bool(_SINHALA_CHAR_RE.search(text))


def sinhala_ratio(text: str) -> float:
    """Share of non-space characters that are Sinhala script."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    return sum(1 for c in chars if _SINHALA_CHAR_RE.match(c)) / len(chars)


def latin_words(text: str) -> list[str]:
    return _LATIN_WORD_RE.findall(text)


def digits(text: str) -> list[str]:
    return _DIGIT_RE.findall(text)


def looks_like_hallucination(text: str) -> bool:
    return any(p.match(text) for p in _HALLUCINATION_PATTERNS)


def label_issue_flags(text: str) -> list[str]:
    """Cheap heuristics used to triage label quality across a corpus.

    These are *flags for review*, never automatic rewrites. Sinhala spelling
    errors from OpenSLR-52 are overwhelmingly geminate/length errors, which is
    exactly why they are dangerous to "fix" with a regex.
    """
    flags: list[str] = []
    if not text:
        return ["empty"]
    if text != text.strip():
        flags.append("leading_trailing_space")
    if "  " in text:
        flags.append("double_space")
    if "\u200b" in text or "\ufeff" in text:
        flags.append("invisible_chars")
    if re.search(r"[A-Za-z]", text) and not _LATIN_WORD_RE.search(text):
        flags.append("latin_fragment")
    if _DIGIT_RE.search(text):
        flags.append("has_digits")
    if sinhala_ratio(text) < 0.5:
        flags.append("mostly_latin")
    if re.search(r"[^\u0D80-\u0DFF\u200c\u200d\sA-Za-z0-9.,!?;:'\"()\-%]", text):
        flags.append("unusual_chars")
    if ZWJ in text:
        flags.append("zwj")
    if text.count(ZWJ) > 8:
        flags.append("many_zwj")
    return flags
