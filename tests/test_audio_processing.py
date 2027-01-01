"""Unit tests for audio quality filtering and standardization."""

import numpy as np

from bhojpuri_tts.audio_processing import (
    apply_fade,
    compute_clipping_ratio,
    compute_rms,
    estimate_snr_db,
    normalize_loudness,
    process_audio_clip,
    remove_dc_offset,
    resample_audio,
    to_mono_float32,
    trim_silence_with_padding,
)
from bhojpuri_tts.config import AudioConfig


def _make_clean_speech_like_signal(sr: int = 16000, duration_sec: float = 4.0) -> np.ndarray:
    """Create a synthetic bursty speech-like sine wave with quiet pauses."""
    rng = np.random.default_rng(123)
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    sig = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    # Add short quiet gaps to create realistic speech/silence energy separation
    mask = np.ones_like(sig)
    mask[: int(0.4 * sr)] = 0.0
    mask[-int(0.4 * sr) :] = 0.0
    mask[int(1.8 * sr) : int(2.2 * sr)] = 0.0
    noise = 0.002 * rng.standard_normal(sig.shape)
    return (sig * mask + noise).astype(np.float32)


def test_to_mono_float32_handles_stereo_both_layouts():
    stereo_ch_last = np.ones((100, 2), dtype=np.float32) * 0.5
    stereo_ch_first = np.ones((2, 100), dtype=np.float32) * 0.5
    assert to_mono_float32(stereo_ch_last).shape == (100,)
    assert to_mono_float32(stereo_ch_first).shape == (100,)


def test_remove_dc_offset_centers_signal():
    sig = np.ones(1000, dtype=np.float32) * 0.3
    centered = remove_dc_offset(sig)
    assert abs(float(np.mean(centered))) < 1e-6


def test_clipping_and_snr_metrics():
    clean = _make_clean_speech_like_signal()
    assert compute_clipping_ratio(clean) == 0.0
    assert estimate_snr_db(clean, 16000) > 20.0

    clipped = np.ones(1000, dtype=np.float32)
    assert compute_clipping_ratio(clipped) == 1.0


def test_resample_trim_fade_and_normalize():
    sig = _make_clean_speech_like_signal(sr=16000, duration_sec=4.0)
    trimmed = trim_silence_with_padding(sig, 16000, top_db=30.0, pad_sec=0.15)
    assert trimmed.size < sig.size
    assert trimmed.size > int(3.0 * 16000)

    up = resample_audio(trimmed, 16000, 24000)
    assert abs(up.size - int(round(trimmed.size * 24000 / 16000))) <= 2

    faded = apply_fade(up, 24000, fade_ms=5.0)
    assert abs(float(faded[0])) < 1e-5
    assert abs(float(faded[-1])) < 1e-5

    norm = normalize_loudness(faded, 24000, target_lufs=-23.0, peak_limit_dbfs=-1.0)
    assert float(np.max(np.abs(norm))) <= 10.0 ** (-1.0 / 20.0) + 1e-5
    assert compute_rms(norm) > 0.0


def test_process_audio_clip_accepts_clean_and_rejects_bad():
    cfg = AudioConfig(target_sr=24000, min_duration_sec=2.0, max_duration_sec=12.0, min_snr_db=15.0)
    clean = _make_clean_speech_like_signal(sr=16000, duration_sec=4.0)
    res = process_audio_clip(clean, 16000, cfg)
    assert res.passed is True
    assert res.sample_rate == 24000
    assert res.wav is not None
    assert len(res.audio_sha1) == 40

    # Reject NaN audio
    bad = clean.copy()
    bad[10] = np.nan
    assert process_audio_clip(bad, 16000, cfg).reason == "audio_invalid_or_empty"

    # Reject quiet audio
    quiet = np.zeros(16000 * 3, dtype=np.float32)
    assert process_audio_clip(quiet, 16000, cfg).reason == "audio_too_quiet"

    # Reject asymmetrically clipped audio (checks clipping BEFORE DC offset removal)
    asym_clipped = np.full(16000 * 3, 1.0, dtype=np.float32)
    asym_clipped[:100] = -0.2
    assert process_audio_clip(asym_clipped, 16000, cfg).reason == "audio_clipped"

    # Reject clipped audio
    clipped = np.full(16000 * 3, 1.0, dtype=np.float32)
    clipped[::2] = -1.0
    assert process_audio_clip(clipped, 16000, cfg).reason == "audio_clipped"

    # Reject short clip after trim
    short = _make_clean_speech_like_signal(sr=16000, duration_sec=1.2)
    assert process_audio_clip(short, 16000, cfg).reason == "audio_duration_out_of_range"


def test_process_audio_clip_clips_input_before_dnsmos():
    class StrictDnsmos:
        def run(self, wav, sr):
            assert sr == 16000
            assert float(np.max(np.abs(wav))) <= 1.0
            return {"ovrl_mos": 3.5}

    cfg = AudioConfig(
        target_sr=24000,
        min_duration_sec=2.0,
        max_duration_sec=12.0,
        min_snr_db=10.0,
        max_clip_ratio=1.0,
        min_dnsmos_ovrl=3.0,
    )
    # Slightly exceed [-1, 1] to verify clipping guard before calling DNSMOS.
    sig = _make_clean_speech_like_signal(sr=16000, duration_sec=4.0) * 5.0
    res = process_audio_clip(sig, 16000, cfg, dnsmos_scorer=StrictDnsmos())
    assert res.passed is True
    assert res.dnsmos_ovrl == 3.5
