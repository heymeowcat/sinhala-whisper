"""Torch dataset and collator for Whisper fine-tuning.

Audio is decoded from prepared 16 kHz FLAC files. Mel features are computed on
the fly with ``audio.whisper_log_mel``; cached mels are ~1.5 MB per utterance.
Labels are tokenised once at construction, dropping utterances over Whisper's
decoder token limit. Augmentation is SpecAugment plus optional speed and noise.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from . import audio as A
from .text import canonical_label


class WhisperDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        processor,
        *,
        max_audio_s: float = 30.0,
        max_label_tokens: int = 440,
        speed_prob: float = 0.0,
        speed_range: tuple[float, float] = (0.9, 1.1),
        noise_prob: float = 0.0,
        noise_snr_db: tuple[float, float] = (15.0, 30.0),
        prepend_prefix: bool = True,
        fast_mel: bool = True,
        seed: int = 0,
        verbose: bool = True,
    ) -> None:
        self.processor = processor
        self.fe = processor.feature_extractor
        self.tok = processor.tokenizer
        self.speed_prob = speed_prob
        self.speed_range = speed_range
        self.noise_prob = noise_prob
        self.noise_snr_db = noise_snr_db
        self.prepend_prefix = prepend_prefix
        self.fast_mel = fast_mel
        self.seed = seed
        self.epoch = 0
        self.prefix_ids = _prefix_token_ids(self.tok) if prepend_prefix else []
        self.eot_id = int(self.tok.convert_tokens_to_ids("<|endoftext|>"))

        self.rows: list[dict] = []
        self.labels: list[list[int]] = []
        self.texts: list[str] = []
        n_long = n_tokens = n_empty = n_audio_missing = 0
        for r in rows:
            dur = float(r.get("duration") or 0.0)
            if dur > max_audio_s:
                n_long += 1
                continue
            if not r.get("audio") or not Path(r["audio"]).exists():
                n_audio_missing += 1
                continue
            text = canonical_label(r.get("text", ""))
            if not text:
                n_empty += 1
                continue
            ids = self.tok(text, add_special_tokens=False).input_ids
            # Without the terminator the model is never trained to stop and
            # hallucinates until the length cap. The tokenizer's own
            # add_special_tokens path is not used because the prefix is built
            # explicitly below.
            ids.append(self.eot_id)
            if len(ids) + len(self.prefix_ids) > max_label_tokens:
                n_tokens += 1
                continue
            self.rows.append(r)
            self.labels.append(ids)
            self.texts.append(text)

        self.dropped = {
            "too_long_audio": n_long,
            "too_many_tokens": n_tokens,
            "empty_text": n_empty,
            "missing_audio": n_audio_missing,
        }
        if verbose and any(self.dropped.values()):
            print(f"[dataset] kept {len(self.rows)}/{len(rows)}, dropped {self.dropped}")

    def set_epoch(self, epoch: int) -> None:
        """Reseed the augmentation for a new epoch.

        Without this the per-utterance RNG key ``{seed}:{epoch}:{id}`` never
        changes, so the same 20% of clips get the same speed factor on every
        epoch: that is a fixed perturbation, not augmentation. Harmless-looking,
        completely useless.
        """
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        y = A.load_audio(row["audio"], 16_000)
        if y.size < 400:
            y = np.pad(y, (0, 400 - y.size))
        y = _fit_30s(y, 16_000)

        rng = random.Random(f"{self.seed}:{self.epoch}:{row['id']}")
        if self.speed_prob > 0 and rng.random() < self.speed_prob:
            speed = rng.uniform(*self.speed_range)
            y = A.speed_perturb(y, 16_000, speed)
            y = _fit_30s(y, 16_000)

        if self.noise_prob > 0 and rng.random() < self.noise_prob:
            y = _add_noise(y, rng.uniform(*self.noise_snr_db), rng)

        if self.fast_mel:
            feats = A.whisper_log_mel(y, self.fe)
        else:
            feats = self.fe(y, sampling_rate=16_000, return_tensors="np").input_features[0]

        labels = self.prefix_ids + self.labels[idx] if self.prefix_ids else self.labels[idx]

        return {
            "input_features": feats.astype(np.float32),
            "labels": np.asarray(labels, dtype=np.int64),
            "text": self.texts[idx],
            "id": row["id"],
            "source": row["source"],
        }


def _prefix_token_ids(tok) -> list[int]:
    """Explicit <|startoftranscript|><|si|><|transcribe|><|notimestamps|>."""
    ids = []
    for token in ("<|startoftranscript|>", "<|si|>", "<|transcribe|>", "<|notimestamps|>"):
        tid = tok.convert_tokens_to_ids(token)
        if tid is None or tid == tok.unk_token_id:
            raise ValueError(f"tokenizer has no token {token!r}")
        ids.append(int(tid))
    return ids


def _fit_30s(y: np.ndarray, sr: int) -> np.ndarray:
    n = 30 * sr
    return y[:n] if y.size > n else y


def _add_noise(y: np.ndarray, snr_db: float, rng: random.Random) -> np.ndarray:
    if y.size == 0:
        return y
    sig_power = float(np.mean(y**2)) or 1e-8
    noise_power = sig_power / (10 ** (snr_db / 10))
    noise = np.random.default_rng(rng.randrange(2**32)).normal(0, np.sqrt(noise_power), y.shape)
    return (y + noise).astype(np.float32)


class DataCollatorWhisper:
    """Pad labels, build decoder inputs, stack already-30 s features."""

    def __init__(self, processor, *, pad_to_multiple_of: int = 8) -> None:
        self.tok = processor.tokenizer
        self.fe = processor.feature_extractor
        self.pad_to_multiple_of = pad_to_multiple_of
        self.decoder_start_token_id = self.tok.convert_tokens_to_ids("<|startoftranscript|>")
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eot_token

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch: dict[str, torch.Tensor] = {}

        input_features = [{"input_features": f["input_features"]} for f in features]
        batch["input_features"] = self.fe.pad(
            input_features, return_tensors="pt", return_attention_mask=False
        ).input_features

        label_features = [{"input_ids": [int(x) for x in f["labels"]]} for f in features]
        labels_batch = self.tok.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch["attention_mask"] == 0, -100)

        # The start-of-transcript token is a context token, not a prediction
        # target: the decoder input starts with it and the labels omit it.
        if (labels[:, 0] == self.decoder_start_token_id).all().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        batch["decoder_input_ids"] = shift_tokens_right(
            labels, self.tok.pad_token_id, self.decoder_start_token_id
        )
        return batch


def shift_tokens_right(
    input_ids: torch.Tensor, pad_token_id: int, decoder_start_token_id: int
) -> torch.Tensor:
    shifted = input_ids.new_zeros(input_ids.shape)
    shifted[:, 1:] = input_ids[:, :-1].clone()
    shifted[:, 0] = decoder_start_token_id
    return shifted.masked_fill(shifted == -100, pad_token_id)


def rows_for_split(manifest_dir: str | Path, split: str) -> list[dict]:
    from .manifests import read_jsonl

    p = Path(manifest_dir) / f"{split}.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"missing manifest {p}")
    return [r for r in read_jsonl(p) if r.get("text")]
