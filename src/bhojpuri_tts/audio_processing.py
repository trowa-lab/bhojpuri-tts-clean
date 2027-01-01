"""Acoustic filtering, quality scoring, and audio standardization for TTS."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from math import gcd
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from bhojpuri_tts.config import AudioConfig

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class AudioProcessResult:
    """Processed waveform and extracted acoustic quality metrics."""

    passed: bool
    wav: np.ndarray | None = None
    sample_rate: int = 24000
    duration: float = 0.0
    snr_db: float = 0.0
    rms: float = 0.0
    clip_ratio: float = 0.0
    dnsmos_ovrl: float | None = None
    audio_sha1: str = ""
    reason: str | None = None


def to_mono_float32(wav: np.ndarray) -> np.ndarray:
    """Convert waveform to contiguous 1-D float32 mono array."""
    arr = np.asarray(wav)
    if arr.ndim == 2:
        # Handle both (samples, channels) and (channels, samples)
        if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=1)
    elif arr.ndim > 2:
        raise ValueError(f"Unsupported audio array shape: {arr.shape}")

    if np.issubdtype(arr.dtype, np.integer):
        max_val = float(np.iinfo(arr.dtype).max)
        arr = arr.astype(np.float32) / max_val
    else:
        arr = arr.astype(np.float32)
    return np.ascontiguousarray(arr)


def remove_dc_offset(wav: np.ndarray) -> np.ndarray:
    """Subtract mean to remove DC bias before energy/SNR checks."""
    if wav.size == 0:
        return wav
    return (wav - float(np.mean(wav))).astype(np.float32)


def compute_rms(wav: np.ndarray) -> float:
    """Compute root-mean-square energy of waveform."""
    if wav.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))


def compute_clipping_ratio(wav: np.ndarray, threshold: float = 0.99) -> float:
    """Fraction of samples hitting near full-scale."""
    if wav.size == 0:
        return 1.0
    return float(np.mean(np.abs(wav) >= threshold))


def estimate_snr_db(
    wav: np.ndarray,
    sr: int,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
) -> float:
    """
    Estimate SNR (dB) via 90th-percentile (speech) vs 10th-percentile (noise floor)
    short-time frame energy. Returns 0.0 for ultra-short clips.
    """
    frame_len = max(1, int(round(sr * frame_ms / 1000.0)))
    hop_len = max(1, int(round(sr * hop_ms / 1000.0)))
    if wav.size < frame_len:
        return 0.0

    n_frames = 1 + (wav.size - frame_len) // hop_len
    frames = np.lib.stride_tricks.as_strided(
        wav,
        shape=(n_frames, frame_len),
        strides=(wav.strides[0] * hop_len, wav.strides[0]),
    )
    power = np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12
    noise_floor = float(np.percentile(power, 10))
    speech_level = float(np.percentile(power, 90))
    if speech_level <= noise_floor:
        return 0.0
    return float(10.0 * np.log10(speech_level / noise_floor))


def resample_audio(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """High-quality rational polyphase resampling to target_sr."""
    if orig_sr == target_sr or wav.size == 0:
        return wav.astype(np.float32)
    g = gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    return resample_poly(wav, up, down).astype(np.float32)


def trim_silence_with_padding(
    wav: np.ndarray,
    sr: int,
    *,
    top_db: float = 30.0,
    pad_sec: float = 0.15,
) -> np.ndarray:
    """
    Trim leading/trailing dead silence while preserving `pad_sec` on both ends.
    Uses librosa when installed, otherwise falls back to a frame-RMS trimmer.
    """
    if wav.size == 0:
        return wav

    try:
        import librosa

        _, (start_idx, end_idx) = librosa.effects.trim(wav, top_db=top_db)
    except ImportError:
        frame_len = max(1, int(round(0.02 * sr)))
        hop_len = max(1, int(round(0.01 * sr)))
        if wav.size < frame_len:
            return wav
        n_frames = 1 + (wav.size - frame_len) // hop_len
        frames = np.lib.stride_tricks.as_strided(
            wav,
            shape=(n_frames, frame_len),
            strides=(wav.strides[0] * hop_len, wav.strides[0]),
        )
        rms_frames = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
        peak_rms = float(np.max(rms_frames))
        thresh = peak_rms * (10.0 ** (-top_db / 20.0))
        active = np.flatnonzero(rms_frames >= thresh)
        if active.size == 0:
            return np.zeros(0, dtype=np.float32)
        start_idx = int(active[0]) * hop_len
        end_idx = min(wav.size, int(active[-1]) * hop_len + frame_len)

    pad = int(round(pad_sec * sr))
    start = max(0, int(start_idx) - pad)
    end = min(wav.size, int(end_idx) + pad)
    return wav[start:end].astype(np.float32)


def apply_fade(wav: np.ndarray, sr: int, fade_ms: float = 5.0) -> np.ndarray:
    """Apply a short half-cosine fade-in/fade-out to prevent edge clicks."""
    fade_samples = int(round(sr * fade_ms / 1000.0))
    if fade_samples <= 0 or wav.size < 2 * fade_samples:
        return wav
    out = wav.copy()
    t = np.linspace(0.0, np.pi / 2.0, fade_samples, dtype=np.float32)
    out[:fade_samples] *= np.sin(t)
    out[-fade_samples:] *= np.cos(t)
    return out


def normalize_loudness(
    wav: np.ndarray,
    sr: int,
    *,
    target_lufs: float = -23.0,
    peak_limit_dbfs: float = -1.0,
) -> np.ndarray:
    """
    Normalize integrated loudness to `target_lufs` via pyloudnorm (falling back
    to RMS matching if unavailable) and peak-limit at `peak_limit_dbfs`.
    """
    if wav.size == 0:
        return wav

    out = wav.astype(np.float32)
    try:
        import pyloudnorm as pyln

        meter = pyln.Meter(sr)
        loudness = meter.integrated_loudness(out)
        if np.isfinite(loudness):
            out = pyln.normalize.loudness(out, loudness, target_lufs).astype(np.float32)
    except ImportError:
        rms = compute_rms(out)
        target_rms = 10.0 ** (target_lufs / 20.0)
        if rms > 1e-8:
            out = out * (target_rms / rms)
    except ValueError:
        # Clip shorter than pyloudnorm block size (0.4s)
        pass

    peak = float(np.max(np.abs(out)))
    max_peak = 10.0 ** (peak_limit_dbfs / 20.0)
    if peak > max_peak and peak > 0.0:
        out = out * (max_peak / peak)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def compute_audio_sha1(wav: np.ndarray) -> str:
    """Stable hash of quantized PCM16 samples for duplicate detection."""
    pcm16 = np.clip(wav * 32767.0, -32768.0, 32767.0).astype(np.int16)
    return hashlib.sha1(pcm16.tobytes()).hexdigest()


def load_dnsmos_scorer(enabled: bool) -> Any | None:
    """Optionally load `speechmos.dnsmos` when installed and requested."""
    if not enabled:
        return None
    try:
        from speechmos import dnsmos  # type: ignore[import-not-found]

        logger.info("Loaded speechmos DNSMOS scorer.")
        return dnsmos
    except ImportError:
        logger.warning(
            "DNSMOS requested but `speechmos` is not installed. "
            "Install with `pip install -e .[dnsmos]`. Continuing with SNR proxy only."
        )
        return None


def process_audio_clip(
    raw_wav: np.ndarray,
    orig_sr: int,
    cfg: AudioConfig,
    *,
    min_snr_db: float | None = None,
    min_dnsmos_ovrl: float | None = None,
    dnsmos_scorer: Any | None = None,
) -> AudioProcessResult:
    """Run full acoustic validation, scoring, trimming, resampling, and normalization."""
    if orig_sr <= 0:
        return AudioProcessResult(passed=False, reason="audio_invalid_sr")

    wav = to_mono_float32(raw_wav)
    if wav.size == 0 or not np.all(np.isfinite(wav)):
        return AudioProcessResult(passed=False, reason="audio_invalid_or_empty")

    # Measure clipping BEFORE DC-offset removal so asymmetric clipped peaks aren't masked.
    clip_ratio = compute_clipping_ratio(wav)
    if clip_ratio > cfg.max_clip_ratio:
        return AudioProcessResult(
            passed=False,
            rms=round(compute_rms(wav), 6),
            clip_ratio=round(clip_ratio, 6),
            reason="audio_clipped",
        )

    wav = remove_dc_offset(wav)
    rms = compute_rms(wav)
    if rms < cfg.min_rms:
        return AudioProcessResult(passed=False, rms=round(rms, 6), reason="audio_too_quiet")

    snr_threshold = cfg.min_snr_db if min_snr_db is None else min_snr_db
    snr_db = estimate_snr_db(wav, orig_sr)
    if snr_db < snr_threshold:
        return AudioProcessResult(
            passed=False,
            rms=round(rms, 6),
            clip_ratio=round(clip_ratio, 6),
            snr_db=round(snr_db, 2),
            reason="audio_low_snr",
        )

    dnsmos_ovrl: float | None = None
    if dnsmos_scorer is not None:
        wav_16k = resample_audio(wav, orig_sr, 16000)
        # Polyphase resampling can slightly overshoot [-1, 1]; speechmos strictly asserts bounds.
        wav_16k = np.clip(wav_16k, -1.0, 1.0).astype(np.float32)
        score = dnsmos_scorer.run(wav_16k, sr=16000)
        dnsmos_ovrl = float(score["ovrl_mos"])
        dnsmos_threshold = cfg.min_dnsmos_ovrl if min_dnsmos_ovrl is None else min_dnsmos_ovrl
        if dnsmos_ovrl < dnsmos_threshold:
            return AudioProcessResult(
                passed=False,
                rms=round(rms, 6),
                clip_ratio=round(clip_ratio, 6),
                snr_db=round(snr_db, 2),
                dnsmos_ovrl=round(dnsmos_ovrl, 3),
                reason="audio_low_dnsmos",
            )

    trimmed = trim_silence_with_padding(
        wav, orig_sr, top_db=cfg.trim_top_db, pad_sec=cfg.pad_sec
    )
    if trimmed.size == 0:
        return AudioProcessResult(passed=False, reason="audio_all_silence")

    dur_after_trim = trimmed.size / float(orig_sr)
    if dur_after_trim < cfg.min_duration_sec or dur_after_trim > cfg.max_duration_sec:
        return AudioProcessResult(
            passed=False,
            duration=round(dur_after_trim, 3),
            snr_db=round(snr_db, 2),
            rms=round(rms, 6),
            clip_ratio=round(clip_ratio, 6),
            dnsmos_ovrl=round(dnsmos_ovrl, 3) if dnsmos_ovrl is not None else None,
            reason="audio_duration_out_of_range",
        )

    out = resample_audio(trimmed, orig_sr, cfg.target_sr)
    out = apply_fade(out, cfg.target_sr, fade_ms=cfg.fade_ms)
    out = normalize_loudness(
        out,
        cfg.target_sr,
        target_lufs=cfg.target_lufs,
        peak_limit_dbfs=cfg.peak_limit_dbfs,
    )

    return AudioProcessResult(
        passed=True,
        wav=out,
        sample_rate=cfg.target_sr,
        duration=round(out.size / float(cfg.target_sr), 3),
        snr_db=round(snr_db, 2),
        rms=round(compute_rms(out), 6),
        clip_ratio=round(clip_ratio, 6),
        dnsmos_ovrl=round(dnsmos_ovrl, 3) if dnsmos_ovrl is not None else None,
        audio_sha1=compute_audio_sha1(out),
    )
