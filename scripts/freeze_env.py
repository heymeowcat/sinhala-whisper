"""Print the exact environment the released model was trained and evaluated in."""

from __future__ import annotations

import importlib.metadata as md
import json
import sys
from pathlib import Path

PINS = [
    "torch",
    "torchaudio",
    "transformers",
    "datasets",
    "accelerate",
    "jiwer",
    "soundfile",
    "librosa",
    "numpy",
    "huggingface-hub",
    "safetensors",
    "peft",
    "pyarrow",
    "tokenizers",
]

versions = {}
for dist in md.distributions():
    name = dist.metadata["Name"]
    if name:
        versions[name.lower().replace("_", "-")] = dist.version

lines = [
    "# Exact versions used for the released model (Python %s)." % sys.version.split()[0],
    "# Generated with: python scripts/freeze_env.py",
    "#",
    "# Install with: pip install -c constraints.txt -e .",
    "",
]
for name in PINS:
    version = versions.get(name)
    lines.append(f"{name}=={version}" if version else f"# {name}: not installed")

out = Path(__file__).resolve().parents[1] / "constraints.txt"
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(out)
for name in PINS:
    print(f"  {name:16s} {versions.get(name, '-')}")
print(json.dumps({"python": sys.version.split()[0], "packages": len(versions)}))
