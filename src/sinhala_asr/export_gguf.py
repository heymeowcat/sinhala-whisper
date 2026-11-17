"""Export a Whisper checkpoint to GGUF for whisper.cpp / llama.cpp.

    python -m sinhala_asr.export_gguf --model runs/small-lora/final --out dist/small-q5_0.gguf

This shells out to ``convert_hf_to_gguf.py`` from a llama.cpp checkout, because
the GGUF Whisper layout is defined there and re-implementing it would drift.
Set ``--llama-cpp`` to the checkout, or let the script find ``LLAMA_CPP_DIR``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

QUANTS = ["f16", "bf16", "q8_0", "q6_k", "q5_1", "q5_0", "q4_1", "q4_0"]


def find_converter(llama_cpp: str | None) -> Path:
    roots = []
    if llama_cpp:
        roots.append(Path(llama_cpp))
    if os.environ.get("LLAMA_CPP_DIR"):
        roots.append(Path(os.environ["LLAMA_CPP_DIR"]))
    roots += [Path.cwd() / "llama.cpp", Path.cwd().parent / "llama.cpp"]
    for root in roots:
        for name in ("convert_hf_to_gguf.py", "convert-h5-to-gguf.py"):
            p = root / name
            if p.exists():
                return p
    raise SystemExit(
        "could not find convert_hf_to_gguf.py; pass --llama-cpp <path to llama.cpp checkout> "
        "or set LLAMA_CPP_DIR"
    )


def convert(model: str, out: Path, quant: str, llama_cpp: str | None) -> None:
    converter = find_converter(llama_cpp)
    out.parent.mkdir(parents=True, exist_ok=True)

    # The converter reads the HF directory; make sure the feature extractor
    # config it looks for is present (transformers 5 renamed it).
    model_path = Path(model)
    if not (model_path / "preprocessor_config.json").exists() or not (
        model_path / "tokenizer.json"
    ).exists():
        from transformers import WhisperProcessor

        WhisperProcessor.from_pretrained(model).save_pretrained(str(model_path))

    # f16 first (the converter's native output), then quantise with llama-quantize.
    fp16 = out.with_name(out.stem.split("-")[0] + "-f16.gguf")
    cmd = [
        sys.executable,
        str(converter),
        "--outfile",
        str(fp16),
        "--outtype",
        "f16",
        str(model_path),
    ]
    print("[gguf]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

    if quant == "f16":
        if fp16 != out:
            shutil.move(str(fp16), str(out))
        print(f"[gguf] wrote {out}")
        return

    quantize = _find_quantize(converter.parent)
    if quantize is None:
        raise SystemExit(
            "convert_hf_to_gguf.py produced f16 but llama-quantize was not found; "
            f"run it yourself: llama-quantize {fp16} {out} {quant}"
        )
    subprocess.run([str(quantize), str(fp16), str(out), quant], check=True)
    print(f"[gguf] wrote {out} ({quant})")


def _find_quantize(root: Path) -> Path | None:
    for rel in ("build/bin/llama-quantize", "build/bin/quantize", "llama-quantize", "quantize"):
        for cand in (root / rel, root / (rel + ".exe")):
            if cand.exists():
                return cand
    found = shutil.which("llama-quantize")
    return Path(found) if found else None


def main(argv: list[str] | None = None) -> None:
    from . import configure_stdio

    configure_stdio()
    p = argparse.ArgumentParser(prog="sw-export-gguf")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True, help="output .gguf path, e.g. dist/small-q5_0.gguf")
    p.add_argument("--quant", default="q5_0", choices=QUANTS)
    p.add_argument("--llama-cpp", default=None, help="path to a llama.cpp checkout")
    args = p.parse_args(argv)

    out = Path(args.out)
    if out.suffix.lower() != ".gguf":
        out = out.with_suffix(".gguf")
    convert(args.model, out, args.quant, args.llama_cpp)


if __name__ == "__main__":
    main(sys.argv[1:])
