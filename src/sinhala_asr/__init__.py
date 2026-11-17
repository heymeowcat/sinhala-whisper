"""Sinhala Whisper: data preparation, fine-tuning, evaluation and export."""

from __future__ import annotations

import sys

__version__ = "0.1.0"


def configure_stdio() -> None:
    """Make Windows consoles print Sinhala instead of crashing on cp1252."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
