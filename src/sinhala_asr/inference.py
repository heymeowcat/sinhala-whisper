"""Batched Whisper inference used by evaluation and by release validation."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch

from . import audio as A


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if device.type == "cuda":
        return torch.float16
    return torch.float32


def infer_processor_base(model_path: str | Path) -> str | None:
    """Base model id inferred from a checkpoint's architecture, if needed."""
    import json
    from pathlib import Path

    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.exists():
        return None
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("_name_or_path"):
        return str(cfg["_name_or_path"])

    d_model = cfg.get("d_model")
    dec_layers = cfg.get("decoder_layers")
    mel_bins = cfg.get("num_mel_bins", 80)
    table = {
        (384, 4): "openai/whisper-tiny",
        (512, 6): "openai/whisper-base",
        (768, 12): "openai/whisper-small",
        (1024, 24): "openai/whisper-medium",
    }
    if (d_model, dec_layers) == (1280, 32):
        return "openai/whisper-large-v3" if mel_bins == 128 else "openai/whisper-large-v2"
    if (d_model, dec_layers) == (1280, 4):
        return "openai/whisper-large-v3-turbo"
    return table.get((d_model, dec_layers))


class Transcriber:
    def __init__(
        self,
        model_path: str,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        batch_size: int = 8,
        num_beams: int = 1,
        language: str = "si",
        attn_implementation: str | None = None,
    ) -> None:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.device = torch.device(device) if device else pick_device()
        self.dtype = dtype or pick_dtype(self.device)
        self.batch_size = batch_size
        self.num_beams = num_beams

        kwargs = {"low_cpu_mem_usage": True}
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation
        self.processor = self._load_processor(model_path, language)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_path, **kwargs)
        self.model.to(self.device, dtype=self.dtype)
        self.model.eval()

        # Short-form decoding: the language/task prefix is supplied per call, so
        # the legacy forced decoder ids must go. Everything else stays at the
        # Whisper defaults on purpose — `suppress_tokens` is what stops the model
        # from emitting musical symbols and endless ", , , ," runs, and clearing
        # it (a popular copy-paste) measurably breaks degenerate outputs.
        self.model.generation_config.forced_decoder_ids = None
        self.model.generation_config.language = language
        self.model.generation_config.task = "transcribe"
        self.language = language

    # ------------------------------------------------------------------ #
    @staticmethod
    def _load_processor(model_path: str, language: str):
        """Load the processor, falling back to the inferred base model."""
        from transformers import WhisperProcessor

        try:
            return WhisperProcessor.from_pretrained(model_path, language=language, task="transcribe")
        except (OSError, ValueError):
            base = infer_processor_base(model_path)
            if not base:
                raise
            return WhisperProcessor.from_pretrained(base, language=language, task="transcribe")

    # ------------------------------------------------------------------ #
    def transcribe_arrays(self, waves: Sequence[np.ndarray]) -> list[str]:
        return [t for chunk in self._batches(waves) for t in self._generate(chunk)]

    def transcribe_files(self, paths: Sequence[str], *, trim: bool = False) -> list[str]:
        waves = []
        for p in paths:
            y = A.load_audio(p, 16_000)
            if trim:
                y = A.trim_silence(y, 16_000)
            waves.append(y)
        return self.transcribe_arrays(waves)

    @torch.inference_mode()
    def _generate(self, waves: Sequence[np.ndarray]) -> list[str]:
        feats = self.processor.feature_extractor(
            list(waves), sampling_rate=16_000, return_tensors="pt"
        ).input_features.to(self.device, dtype=self.dtype)
        out = self.model.generate(
            feats,
            language=self.language,
            task="transcribe",
            # Timestamps give generation a stopping point; without them
            # Whisper can loop on the final token. They are stripped below.
            return_timestamps=True,
            num_beams=self.num_beams,
            # Sinhala tokenises at ~2-3 tokens per word, so 225 tokens is under
            # 30 s of speech. 440 matches what training used as the label cap.
            max_new_tokens=440,
        )
        return self.processor.batch_decode(out, skip_special_tokens=True)

    def _batches(self, waves: Sequence[np.ndarray]) -> Iterator[Sequence[np.ndarray]]:
        for i in range(0, len(waves), self.batch_size):
            yield waves[i : i + self.batch_size]


def chunk_long_audio(y: np.ndarray, sr: int = 16_000, max_s: float = 28.0) -> list[np.ndarray]:
    """Split audio > ``max_s`` at the quietest point near each boundary.

    Whisper degrades on long inputs; naive 30 s cuts also slice words in half,
    which produces fake errors. Cutting at a low-energy frame costs a little
    accuracy and avoids that.
    """
    limit = int(max_s * sr)
    if len(y) <= limit:
        return [y]

    chunks: list[np.ndarray] = []
    start = 0
    search = int(2.0 * sr)
    while start < len(y):
        end = min(start + limit, len(y))
        if end < len(y):
            lo = max(start + int(0.5 * sr), end - search)
            seg = y[lo:end]
            if seg.size > 0:
                frame = 400
                n = max(1, seg.size // frame)
                energy = np.array(
                    [np.mean(seg[i * frame : (i + 1) * frame] ** 2) for i in range(n)]
                )
                cut = lo + int(np.argmin(energy)) * frame
                if cut > start + int(0.5 * sr):
                    end = cut
        chunks.append(y[start:end])
        start = end
    return chunks
