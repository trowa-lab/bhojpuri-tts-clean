"""Generate an auto-filled Hugging Face Dataset Card and upload organized repo artifacts."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _format_source_rows(summary: dict[str, Any]) -> str:
    source_stats = summary.get("source_stats") or {}
    if not source_stats:
        return "| _(none)_ | 0 | 0 | ok |"
    lines: list[str] = []
    for name, st in sorted(source_stats.items()):
        seen = int(st.get("seen", 0))
        kept = int(st.get("kept", 0))
        status = "error" if st.get("error") else "ok"
        lines.append(f"| `{name}` | {seen} | {kept} | {status} |")
    return "\n".join(lines)


def _format_rejection_rows(summary: dict[str, Any]) -> str:
    rejections = summary.get("rejections") or {}
    non_zero = [(k, int(v)) for k, v in rejections.items() if int(v) > 0]
    if not non_zero:
        return "| _(none)_ | 0 |"
    non_zero.sort(key=lambda item: item[1], reverse=True)
    return "\n".join(f"| `{reason}` | {count} |" for reason, count in non_zero)


def render_dataset_card(summary: dict[str, Any], repo_id: str) -> str:
    """Render a complete, YAML-valid Hugging Face Dataset Card populated from `summary`."""
    train_clips = int(summary.get("train_clips", 0))
    train_minutes = float(summary.get("train_minutes", 0.0))
    eval_clips = int(summary.get("eval_clips", 0))
    eval_minutes = float(summary.get("eval_minutes", 0.0))
    unique_speakers = int(summary.get("unique_speakers", 0))
    target_sr = int(summary.get("target_sr", 24000))
    hi_pct = float(summary.get("train_hi_pct", 0.0))
    bho_pct = round(100.0 - hi_pct, 2) if train_clips > 0 else 0.0
    train_bho = int(summary.get("train_bho_clips", 0))
    train_hi = int(summary.get("train_hi_clips", 0))

    source_table = _format_source_rows(summary)
    rejection_table = _format_rejection_rows(summary)
    pretty_name = json.dumps(f"Bhojpuri TTS Real Clean ({repo_id})")

    return f"""---
license: cc-by-sa-4.0
language:
- bho
- hi
task_categories:
- text-to-speech
tags:
- bhojpuri
- hindi
- tts
- indic
- real-speech
- f5-tts
- indicf5
pretty_name: {pretty_name}
---

# Bhojpuri TTS Real Clean (`{repo_id}`)

A multi-source, noise-filtered, loudness-standardized dataset of **real human Bhojpuri speech**
(with a small Hindi anchor subset) curated for fine-tuning and benchmarking
**F5-TTS / [ai4bharat/IndicF5](https://huggingface.co/ai4bharat/IndicF5)**.

Built with [trowa-lab/bhojpuri-tts-clean](https://github.com/trowa-lab/bhojpuri-tts-clean).

## Repository Layout
```text
{repo_id}/
├── README.md                  # This Dataset Card (auto-generated from summary.json)
├── data/                      # Parquet shards with embedded Audio(sampling_rate={target_sr})
│   ├── train-*.parquet
│   └── eval-*.parquet         # Leak-free held-out benchmark split
└── reports/
    ├── summary.json           # Curation metrics, source breakdown, and rejection counts
    ├── speaker_report.csv     # Per-speaker clip counts, minutes, and mean SNR
    ├── train_metadata.csv     # Flat metadata mirror for the train split
    └── eval_metadata.csv      # Flat metadata mirror for the eval split
```

## Upstream Sources & Attribution
All credit for the original recordings belongs to the upstream dataset authors:

1. **[ai4bharat/Rural_Women_Bhojpuri](https://huggingface.co/datasets/ai4bharat/Rural_Women_Bhojpuri)**
   (`CC-BY-SA-4.0`) — Only `train_real` and `benchmark` splits are used; `train_synthetic` is
   completely excluded.
   > Sakshi Joshi, Eldho Ittan George, Tahir Javed, Kaushal Bhogale, Nikhil Narasimhan, and
   > Mitesh M. Khapra. *"Recognizing Every Voice: Towards Inclusive ASR for Rural Bhojpuri Women."*
   > Interspeech.
2. **SYSPIN Bhojpuri** (`CC-BY-4.0`) — Studio-grade Bhojpuri speech corpus.
3. **[ARTPARK-IISc/Vaani-transcription-part](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-transcription-part)**
   (`CC-BY-4.0`) — Spontaneous regional speech corpus.
4. **[google/fleurs](https://huggingface.co/datasets/google/fleurs)** (`CC-BY-4.0`) — Read speech
   subsets (`bho_in` and small `hi_in` anchor).

## Dataset Statistics
- **Train split:** {train_clips} clips ({train_minutes:.2f} minutes)
- **Eval split:** {eval_clips} clips ({eval_minutes:.2f} minutes)
- **Language mix (train):** {bho_pct:.2f}% `bho` ({train_bho} clips)
  / {hi_pct:.2f}% `hi` ({train_hi} clips)
- **Unique speakers:** {unique_speakers}
- **Audio format:** Mono WAV, `{target_sr}` Hz, 16-bit PCM,
  `-23 LUFS` normalized (`-1 dBFS` peak cap)

### Source Breakdown
| Source | Seen | Kept (pre-dedup) | Status |
| :--- | ---: | ---: | :--- |
{source_table}

### Filter Rejection Counts
| Reason | Rejected |
| :--- | ---: |
{rejection_table}

## Quick Usage
```python
from datasets import load_dataset

ds = load_dataset("{repo_id}")
print(ds["train"][0])
```

## License
Released under **`CC-BY-SA-4.0`**, matching the share-alike requirement of
`ai4bharat/Rural_Women_Bhojpuri`.
"""


def write_dataset_card(output_dir: Path, summary: dict[str, Any], repo_id: str) -> Path:
    """Write the auto-filled Dataset Card to `output_dir / 'DATASET_CARD.md'`."""
    card_path = output_dir / "DATASET_CARD.md"
    card_path.write_text(render_dataset_card(summary, repo_id), encoding="utf-8")
    return card_path


def publish_artifacts_to_hub(
    repo_id: str,
    output_dir: Path,
    summary: dict[str, Any],
    *,
    private: bool = False,
) -> list[str]:
    """Upload the auto-generated `README.md` and `reports/*` files to the HF dataset repo."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)

    uploaded: list[str] = []
    card_path = write_dataset_card(output_dir, summary, repo_id)
    api.upload_file(
        path_or_fileobj=str(card_path),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="docs: update auto-generated Dataset Card",
    )
    uploaded.append("README.md")

    report_files = (
        "summary.json",
        "speaker_report.csv",
        "train_metadata.csv",
        "eval_metadata.csv",
    )
    for filename in report_files:
        local_path = output_dir / filename
        if not local_path.is_file():
            continue
        remote_path = f"reports/{filename}"
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=remote_path,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"chore: upload {remote_path}",
        )
        uploaded.append(remote_path)

    logger.info("Uploaded %d curated metadata files to %s", len(uploaded), repo_id)
    return uploaded
