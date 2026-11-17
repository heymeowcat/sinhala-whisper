"""Audio helpers: decode anything to 16 kHz mono, trim silence, measure level."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

TARGET_SR = 16_000


def load_audio(path: str | Path, sr: int = TARGET_SR) -> np.ndarray:
    """Load audio as mono float32 at ``sr``. soundfile fast path, librosa fallback."""
    try:
        import soundfile as sf

        data, orig_sr = sf.read(str(path), dtype="float32", always_2d=True)
        y = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    except Exception:
        import librosa

        y, orig_sr = librosa.load(str(path), sr=None, mono=True)
    if orig_sr != sr:
        y = resample(y, orig_sr, sr)
    return np.ascontiguousarray(y.astype(np.float32))


def save_flac(path: str | Path, y: np.ndarray, sr: int = TARGET_SR) -> None:
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, sr, format="FLAC", subtype="PCM_16")


def load_audio_from_array(audio: dict, target_sr: int = TARGET_SR) -> np.ndarray:
    """Normalise a Hugging Face ``Audio`` dict into mono float32 at ``target_sr``."""
    y = np.asarray(audio["array"], dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    orig_sr = int(audio["sampling_rate"])
    return np.ascontiguousarray(resample(y, orig_sr, target_sr))


def load_audio_from_bytes(raw: bytes, target_sr: int = TARGET_SR) -> np.ndarray:
    """Decode in-memory bytes (wav/mp3/flac/ogg) without touching the disk.

    ``datasets`` >= 4 needs ``torchcodec`` for audio columns, which is fragile
    on Windows; reading the bytes ourselves keeps the pipeline portable.
    """
    import io

    import soundfile as sf

    try:
        y, orig_sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    except Exception:
        # Formats libsndfile does not know (some mp3 builds) go through a
        # temp file so ffmpeg/audioread backends can pick them up.
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".audio", delete=False) as fh:
            fh.write(raw)
            tmp = fh.name
        try:
            import librosa

            y, orig_sr = librosa.load(tmp, sr=None, mono=False)
        finally:
            Path(tmp).unlink(missing_ok=True)
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    return np.ascontiguousarray(resample(y, int(orig_sr), target_sr))


def duration_s(y: np.ndarray, sr: int = TARGET_SR) -> float:
    return len(y) / float(sr)


def peak_dbfs(y: np.ndarray, eps: float = 1e-8) -> float:
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    return 20.0 * math.log10(max(peak, eps))


def rms_dbfs(y: np.ndarray, eps: float = 1e-8) -> float:
    if y.size == 0:
        return -100.0
    rms = float(np.sqrt(np.mean(np.square(y, dtype=np.float64))))
    return 20.0 * math.log10(max(rms, eps))


def normalize_peak(y: np.ndarray, target_dbfs: float = -3.0) -> np.ndarray:
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak < 1e-6:
        return y
    gain = 10 ** (target_dbfs / 20.0) / peak
    return (y * gain).astype(np.float32)


def trim_silence(
    y: np.ndarray,
    sr: int = TARGET_SR,
    top_db: float = 35.0,
    pad_ms: int = 100,
    max_trim_ratio: float = 0.6,
) -> np.ndarray:
    """Trim leading/trailing silence, guarded so a bad VAD never deletes speech.

    If trimming would remove more than ``max_trim_ratio`` of the clip we keep
    the original: that behaviour means the detector found no trustworthy
    speech region, and losing data is worse than keeping silence.
    """
    if y.size == 0:
        return y
    import librosa

    frame_length, hop = 1024, 256
    _, (start_f, end_f) = librosa.effects.trim(
        y, top_db=top_db, frame_length=frame_length, hop_length=hop
    )
    pad = int(sr * pad_ms / 1000)
    start = max(0, int(start_f) * hop - pad)
    end = min(len(y), int(end_f) * hop + pad)
    if end <= start or (end - start) < (1 - max_trim_ratio) * len(y):
        return y
    return np.ascontiguousarray(y[start:end])


def is_clipped(y: np.ndarray, thresh: float = 0.999) -> bool:
    if y.size == 0:
        return False
    return float(np.mean(np.abs(y) >= thresh)) > 1e-3


def estimate_snr_db(y: np.ndarray, sr: int = TARGET_SR) -> float:
    """Very rough SNR: speech frames vs the quietest 10% of frames."""
    if y.size < sr // 4:
        return 0.0
    frame = 400
    hop = 160
    n = 1 + (len(y) - frame) // hop
    if n < 5:
        return 0.0
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    frames = y[idx]
    energy = 10 * np.log10(np.mean(frames**2, axis=1) + 1e-10)
    noise = float(np.percentile(energy, 10))
    speech = float(np.percentile(energy, 90))
    return max(0.0, speech - noise)


def speed_perturb(y: np.ndarray, sr: int, speed: float) -> np.ndarray:
    """Change tempo without changing pitch (what ASR augmentation wants)."""
    if abs(speed - 1.0) < 1e-3:
        return y
    import librosa

    return librosa.effects.time_stretch(y, rate=speed).astype(np.float32)


def resample(y: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return y
    import librosa

    return librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr, res_type="soxr_hq")


def whisper_log_mel(y: np.ndarray, fe, n_frames: int = 3000) -> np.ndarray:
    """Whisper log-mel of ``y`` padded to ``n_frames``.

    Equivalent to ``fe(np.pad(y, 30 s), ...)`` but computes the STFT only over
    frames containing real audio. Verified bit-identical by
    ``scripts/verify_fast_mel.py``.
    """
    import torch

    hop, n_fft = int(fe.hop_length), int(fe.n_fft)
    # Trailing zeros keep the last frames looking into silence rather than the
    # reflect padding torch.stft would otherwise apply at the end of the clip.
    padded = np.concatenate([y.astype(np.float32, copy=False), np.zeros(n_fft, dtype=np.float32)])
    window = torch.hann_window(n_fft)
    stft = torch.stft(torch.from_numpy(padded), n_fft, hop, window=window, return_complex=True)
    mags = (stft[..., :-1].abs() ** 2).contiguous()
    if mags.shape[-1] > n_frames:
        mags = mags[..., :n_frames]
    filters = torch.from_numpy(fe.mel_filters).to(torch.float32)
    mel = (filters.T @ mags).clamp(min=1e-10).log10()
    peak = float(mel.max())
    mel = torch.maximum(mel, torch.tensor(peak - 8.0, dtype=mel.dtype))
    pad_val = max(-10.0, peak - 8.0)
    got = mel.shape[-1]
    if got < n_frames:
        mel = torch.cat([mel, torch.full((mel.shape[0], n_frames - got), pad_val, dtype=mel.dtype)], dim=-1)
    return ((mel + 4.0) / 4.0).numpy()
