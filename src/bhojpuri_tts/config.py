"""Typed configuration loading and validation for the Bhojpuri TTS pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ProjectConfig:
    dataset_repo: str = "trowa-lab/bhojpuri-tts-real-clean"
    seed: int = 42


@dataclass(slots=True)
class StorageConfig:
    output_dir: Path = Path("./outputs/bhojpuri_tts_clean")
    cache_dir: Path = Path("./outputs/hf_cache")
    temp_dir: Path = Path("./outputs/temp")


@dataclass(slots=True)
class AudioConfig:
    target_sr: int = 24000
    subtype: str = "PCM_16"
    target_lufs: float = -23.0
    peak_limit_dbfs: float = -1.0
    trim_top_db: float = 30.0
    pad_sec: float = 0.15
    fade_ms: float = 5.0
    min_duration_sec: float = 2.5
    max_duration_sec: float = 12.0
    min_rms: float = 0.005
    max_clip_ratio: float = 0.005
    min_snr_db: float = 15.0
    use_dnsmos: bool = False
    min_dnsmos_ovrl: float = 3.1


@dataclass(slots=True)
class TextConfig:
    min_words: int = 3
    min_chars: int = 10
    min_devanagari_ratio: float = 0.80
    max_repetition_ratio: float = 0.50
    max_consecutive_repeats: int = 1  # 1 rejects any consecutive repeat (e.g. 'रुपिया रुपिया')
    reject_digits: bool = False
    normalize_punctuation: bool = True


@dataclass(slots=True)
class SplitsConfig:
    eval_max_clips: int = 50
    eval_preferred_sources: list[str] = field(default_factory=lambda: ["rural_women_bhojpuri"])
    eval_preferred_splits: list[str] = field(default_factory=lambda: ["benchmark"])
    hindi_ratio: float = 0.07
    deduplicate_text: bool = True
    deduplicate_audio_hash: bool = True


@dataclass(slots=True)
class SourceConfig:
    name: str
    enabled: bool = True
    repo_id: str = ""
    hf_config: str = ""
    local_dir: str = ""
    splits: list[str] = field(default_factory=lambda: ["train"])
    languages: list[str] = field(default_factory=lambda: ["bho"])
    min_snr_db: float | None = None
    min_dnsmos_ovrl: float | None = None
    speaker_prefix: str = ""
    license: str = ""
    max_samples: int = 0
    configs: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class PipelineConfig:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    text: TextConfig = field(default_factory=TextConfig)
    splits: SplitsConfig = field(default_factory=SplitsConfig)
    sources: dict[str, SourceConfig] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate parameter ranges and cross-field constraints."""
        if self.audio.target_sr <= 0:
            raise ValueError(f"target_sr must be > 0, got {self.audio.target_sr}")
        if self.audio.min_duration_sec < 0 or self.audio.max_duration_sec <= 0:
            raise ValueError("min_duration_sec must be >= 0 and max_duration_sec must be > 0.")
        if self.audio.min_duration_sec >= self.audio.max_duration_sec:
            raise ValueError(
                f"min_duration_sec ({self.audio.min_duration_sec}) must be < "
                f"max_duration_sec ({self.audio.max_duration_sec})."
            )
        if not (0.0 <= self.audio.max_clip_ratio <= 1.0):
            raise ValueError("max_clip_ratio must be in [0.0, 1.0].")
        if self.audio.pad_sec < 0 or self.audio.fade_ms < 0:
            raise ValueError("pad_sec and fade_ms must be >= 0.")
        if not (0.0 <= self.text.min_devanagari_ratio <= 1.0):
            raise ValueError("min_devanagari_ratio must be in [0.0, 1.0].")
        if not (0.0 <= self.text.max_repetition_ratio <= 1.0):
            raise ValueError("max_repetition_ratio must be in [0.0, 1.0].")
        if self.text.max_consecutive_repeats < 1:
            raise ValueError("max_consecutive_repeats must be >= 1.")
        if not (0.0 <= self.splits.hindi_ratio < 1.0):
            raise ValueError("hindi_ratio must be in [0.0, 1.0).")
        if self.splits.eval_max_clips < 0:
            raise ValueError("eval_max_clips must be >= 0.")


def _parse_section(cls: type, data: dict[str, Any] | None, section_name: str) -> Any:
    if not data:
        return cls()
    valid_fields = set(cls.__dataclass_fields__.keys())
    unknown = set(data.keys()) - valid_fields
    if unknown:
        logger.warning("Ignoring unknown config keys in '%s': %s", section_name, sorted(unknown))
    filtered = {k: v for k, v in data.items() if k in valid_fields}
    return cls(**filtered)


def load_config(path: str | Path) -> PipelineConfig:
    """Load and validate a YAML pipeline configuration file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    raw: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    storage_raw = dict(raw.get("storage") or {})
    for key in ("output_dir", "cache_dir", "temp_dir"):
        if key in storage_raw and storage_raw[key] is not None:
            storage_raw[key] = Path(storage_raw[key])

    sources: dict[str, SourceConfig] = {}
    valid_src_fields = set(SourceConfig.__dataclass_fields__.keys()) - {"name"}
    for src_name, src_data in (raw.get("sources") or {}).items():
        if not isinstance(src_data, dict):
            raise ValueError(f"Source config '{src_name}' must be a mapping.")
        unknown = set(src_data.keys()) - valid_src_fields
        if unknown:
            logger.warning(
                "Ignoring unknown config keys in source '%s': %s", src_name, sorted(unknown)
            )
        filtered = {k: v for k, v in src_data.items() if k in valid_src_fields}
        if not filtered.get("speaker_prefix"):
            filtered["speaker_prefix"] = src_name
        sources[src_name] = SourceConfig(name=src_name, **filtered)

    cfg = PipelineConfig(
        project=_parse_section(ProjectConfig, raw.get("project"), "project"),
        storage=_parse_section(StorageConfig, storage_raw, "storage"),
        audio=_parse_section(AudioConfig, raw.get("audio"), "audio"),
        text=_parse_section(TextConfig, raw.get("text"), "text"),
        splits=_parse_section(SplitsConfig, raw.get("splits"), "splits"),
        sources=sources,
    )
    cfg.validate()
    return cfg
