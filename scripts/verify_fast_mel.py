"""Show that mel-ing only the real audio equals mel-ing the 30 s padded audio.

WhisperFeatureExtractor pads every clip to 30 s *before* the STFT, so a 4 s
utterance costs the same 155 ms as a 30 s one. The padding region is digital
silence, whose mel is a constant, so the spectrum of the tail can be synthesised
instead of computed — but only if the result is bit-for-bit what the model was
trained on. This script measures the difference on real clips.

    python scripts/verify_fast_mel.py --manifests data/scratch --n 30
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np


def fast_mel(y: np.ndarray, fe, n_frames: int = 3000) -> np.ndarray:
    """Whisper log-mel for ``y``, padded to ``n_frames`` the cheap way.

    Identical to ``fe(y_padded_to_30s)``: the STFT is computed only over frames
    that overlap real samples, and everything past that is the mel of silence,
    which is a single constant per frame because the clamp is global.
    """
    import torch

    hop = fe.hop_length
    n_fft = fe.n_fft
    # A trailing zero block stops the tail frames from using reflect padding,
    # matching the 30 s buffer, where the tail simply continues into zeros.
    y2 = np.concatenate([y.astype(np.float32, copy=False), np.zeros(n_fft, dtype=np.float32)])
    wav = torch.from_numpy(y2)
    window = torch.hann_window(n_fft)
    stft = torch.stft(wav, n_fft, hop, window=window, return_complex=True)
    mags = (stft[..., :-1].abs() ** 2).contiguous()
    if mags.shape[-1] > n_frames:
        mags = mags[..., :n_frames]
    mel_filters = torch.from_numpy(fe.mel_filters).to(torch.float32)
    mel = (mel_filters.T @ mags).clamp(min=1e-10).log10()
    peak = float(mel.max())
    mel = torch.maximum(mel, torch.tensor(peak - 8.0))
    # Silence, exactly as the 30 s path would compute it.
    pad_val = max(-10.0, peak - 8.0)
    got = mel.shape[-1]
    if got < n_frames:
        tail = torch.full((mel.shape[0], n_frames - got), pad_val)
        mel = torch.cat([mel, tail], dim=-1)
    return ((mel + 4.0) / 4.0).numpy()


def main() -> None:
    from sinhala_asr import configure_stdio

    configure_stdio()
    p = argparse.ArgumentParser()
    p.add_argument("--manifests", default="data/scratch")
    p.add_argument("--n", type=int, default=30)
    args = p.parse_args()

    from transformers import WhisperProcessor

    from sinhala_asr.audio import load_audio

    proc = WhisperProcessor.from_pretrained("openai/whisper-small", language="si", task="transcribe")
    fe = proc.feature_extractor

    rows = []
    with open(Path(args.manifests) / "train.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) >= args.n:
                break

    print(f"{'id':22s} {'sec':>5s} {'stock ms':>9s} {'fast ms':>8s} {'maxdiff':>9s} {'frames>1e-4':>11s}")
    worst = 0.0
    t_stock = t_fast = 0.0
    for r in rows:
        y = load_audio(r["audio"], 16_000)
        y30 = np.pad(y, (0, 30 * 16_000 - y.size)) if y.size < 30 * 16_000 else y[: 30 * 16_000]

        t0 = time.perf_counter()
        ref = fe(y30, sampling_rate=16_000, return_tensors="np").input_features[0]
        t1 = time.perf_counter()
        got = fast_mel(y, fe)
        t2 = time.perf_counter()

        diff = np.abs(ref - got)
        bad_frames = int((diff.max(axis=0) > 1e-4).sum())
        worst = max(worst, float(diff.max()))
        t_stock += t1 - t0
        t_fast += t2 - t1
        print(f"{r['id']:22s} {y.size / 16000:5.2f} {1000 * (t1 - t0):9.1f} {1000 * (t2 - t1):8.1f} {diff.max():9.2e} {bad_frames:11d}")

    n = len(rows)
    print()
    print(f"mean stock {1000 * t_stock / n:7.1f} ms   mean fast {1000 * t_fast / n:7.1f} ms   speedup {t_stock / max(t_fast, 1e-9):.1f}x")
    print(f"worst max |diff| over all clips: {worst:.3e}")


if __name__ == "__main__":
    main()
