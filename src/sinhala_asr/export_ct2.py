"""Export a fine-tuned checkpoint to CTranslate2 (faster-whisper).

    python -m sinhala_asr.export_ct2 --model runs/turbo/final --out dist/turbo-ct2 --quant int8_float16

CTranslate2 is what most people actually deploy (faster-whisper, WhisperX,
Subtitle Edit, many mobile wrappers), so shipping it matters more than shipping
another 3 GB safetensors file.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


def convert(model: str, out: str, quantization: str) -> None:
    from ctranslate2.converters import TransformersConverter

    model_path = Path(model)
    # CT2 requires preprocessor_config.json; newer transformers versions only
    # write processor_config.json. Regenerate the file if it is missing.
    if (model_path / "model.safetensors").exists() and not (model_path / "preprocessor_config.json").exists():
        from transformers import WhisperProcessor

        WhisperProcessor.from_pretrained(model).feature_extractor.save_pretrained(str(model_path))

    out_path = Path(out)
    out_path.mkdir(parents=True, exist_ok=True)
    conv = TransformersConverter(
        model,
        copy_files=["tokenizer.json", "preprocessor_config.json", "generation_config.json"],
    )
    conv.convert(str(out_path), quantization=quantization, force=True)
    print(f"[ct2] wrote {out_path} ({quantization})")


def validate(model_dir: str, manifest: str, limit: int) -> dict:
    """Transcribe a few clips with faster-whisper to catch export drift.

    Audio is decoded by us and handed over as a float32 array: faster-whisper
    shells out to PyAV, and PyAV/ffmpeg builds disagree often enough on
    Windows that relying on them would make the export check itself flaky.
    """
    from faster_whisper import WhisperModel

    from . import audio as A
    from .manifests import read_jsonl
    from .scoring import aggregate, score_utterances

    model = WhisperModel(model_dir, device="auto", compute_type="int8")
    rows = list(read_jsonl(manifest))[:limit]
    out = []
    for r in rows:
        y = A.load_audio(r["audio"])
        segments, info = model.transcribe(y, language="si", task="transcribe", beam_size=1)
        hyp = " ".join(s.text.strip() for s in segments)
        out.append({"id": r["id"], "source": r.get("source", "unknown"), "ref": r["text"], "hyp": hyp})
    scores = score_utterances(out)
    agg = aggregate(scores, n_boot=200)
    return {
        "n": len(out),
        "wer": agg.get("wer"),
        "cer": agg.get("cer"),
        "samples": out,
    }


def main(argv: list[str] | None = None) -> None:
    from . import configure_stdio

    configure_stdio()
    p = argparse.ArgumentParser(prog="sw-export-ct2")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--quant", default="int8_float16",
                   choices=["float32", "float16", "bfloat16", "int8", "int8_float16", "int8_float32"])
    p.add_argument("--validate-manifest", default=None)
    p.add_argument("--validate-limit", type=int, default=8)
    p.add_argument("--report", default=None)
    args = p.parse_args(argv)

    convert(args.model, args.out, args.quant)

    src = Path(args.model)
    for name in ("README.md",):
        if (src / name).exists():
            shutil.copy2(src / name, Path(args.out) / name)

    if args.validate_manifest:
        result = validate(args.out, args.validate_manifest, args.validate_limit)
        payload = json.dumps(result, indent=2, ensure_ascii=False)
        if args.report:
            Path(args.report).write_text(payload, encoding="utf-8")
        print(payload)
    print("[ct2] done")


if __name__ == "__main__":
    main(sys.argv[1:])
