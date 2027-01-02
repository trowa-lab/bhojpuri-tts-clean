---
license: cc-by-sa-4.0
language:
- bho
- hi
task_categories:
- text-to-speech
- automatic-speech-recognition
tags:
- bhojpuri
- hindi
- tts
- indic
- real-speech
- f5-tts
- indicf5
- curated
- cc-by-sa-4.0
pretty_name: "Bhojpuri TTS Real Clean (trowa-lab)"
size_categories:
- 1K<n<10K
---

# Bhojpuri TTS Real Clean (`trowa-lab`)

A multi-source, noise-filtered, loudness-standardized dataset of **real human Bhojpuri speech** (with a calibrated ~7% Hindi anchor) curated for fine-tuning and benchmarking **F5-TTS / [ai4bharat/IndicF5](https://huggingface.co/ai4bharat/IndicF5)**.

All synthetic audio (`train_synthetic`) was **completely excluded** — every clip in this dataset is a real human recording.

Built with the open-source curation pipeline: **[trowa-lab/bhojpuri-tts-clean](https://github.com/trowa-lab/bhojpuri-tts-clean)**.

---

## Dataset Summary (v1)

| Metric | Value |
| :--- | :--- |
| **Total source rows scanned** | `5,244` |
| **Passed all quality filters** | `1,394` (`0` duplicates, `0` failed sources) |
| **`train` split** | **`1,301` clips** (`163.72` min ≈ **`2.73` hrs**) |
| **`eval` split (held-out benchmark)** | **`50` clips** (`7.81` min) |
| **Train language mix** | **`93.01%` Bhojpuri** (`1,210` clips) / **`6.99%` Hindi** (`91` clips) |
| **Unique speakers** | **`99`** |
| **Audio format** | Mono WAV, **`24,000` Hz**, 16-bit PCM, **`-23 LUFS`** (`-1 dBFS` peak cap) |
| **Integrity check** | Passed (`0` missing files, `0` bad sample rates, `0` train/eval leakage) |

> *Note:* `43` extra clean Hindi clips (`1,394 - 1,301 - 50`) were intentionally excluded from `train` by the Hindi ratio cap so Hindi stays anchored at **≤ 7%** of the training split.

---

## Source Breakdown

| Source | Role | Upstream License | Seen | Kept | Yield |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **[ai4bharat/Rural_Women_Bhojpuri](https://huggingface.co/datasets/ai4bharat/Rural_Women_Bhojpuri)** | Real rural women speech (`train_real` + `benchmark` only; `train_synthetic` skipped) | `CC-BY-SA-4.0` | `844` | `472` | `55.9%` |
| **[ARTPARK-IISc/Vaani-transcription-part](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-transcription-part)** (`Bhojpuri`) | Spontaneous regional speech diversity | `CC-BY-4.0` | `4,000` | `886` | `22.2%` |
| **[google/fleurs](https://huggingface.co/datasets/google/fleurs)** (`hi_in`) | Clean Hindi read-speech anchor (`bho_in` is not in FLEURS) | `CC-BY-4.0` | `400` | `36` | `9.0%` |
| **SYSPIN Bhojpuri** | Optional studio-grade core (not configured in v1) | `CC-BY-4.0` | `0` | `0` | — |

---

## Quality Filtering & Standardization Pipeline

1. **Transcript Hygiene**
   - Unicode NFC normalization, zero-width character removal, stray symbol stripping (preserving script letters for accurate detection).
   - Minimum 3 words, minimum 10 chars, Devanagari script ratio `≥ 0.80`.
   - Rejected noisy event tags (e.g. laughter/noise markers), truncated transcripts, excessive token repetition (`> 0.60`), and 3+ consecutive repeated words (`जीरो जीरो जीरो`) while preserving natural 2× Bhojpuri reduplications (`धीरे धीरे`, `अलग अलग`).
2. **Acoustic Quality Filtering**
   - Invalid/NaN/Inf guard, clipping ratio cap (`≤ 0.005`, checked *before* DC offset removal), DC offset removal, minimum RMS (`≥ 0.004`).
   - Source-calibrated SNR proxy (`≥ 12 dB` for `Rural_Women_Bhojpuri`, `≥ 14 dB` for `Vaani`, `≥ 18 dB` for `FLEURS`).
   - Neural clarity filtering with `speechmos` **DNSMOS OVRL** (`≥ 2.6` for `Rural_Women_Bhojpuri`, `≥ 2.7` for `Vaani`, `≥ 3.3` for `FLEURS`).
   - Post-trim duration bounds: **`1.8s – 15.0s`**.
3. **Audio Standardization**
   - Mono float32 mixdown → silence trim (`top_db=30`) with **`0.15s` padding** on both ends → **`5ms` half-cosine fade-in/out**.
   - Rational polyphase resample to **`24,000 Hz`** → integrated loudness normalized to **`-23 LUFS`** (`-1 dBFS` peak cap) → 16-bit PCM WAV.
4. **Deduplication & Leak-Free Splits**
   - Exact normalized-text and quantized PCM16 SHA-1 deduplication (keeping highest DNSMOS/SNR clip).
   - `eval` (`50` clean Bhojpuri clips) held out with **zero** normalized-text or audio-hash overlap against `train`.

### Rejection Audit (`v1` Run)

| Rejection Reason | Clips Dropped |
| :--- | ---: |
| `text_noisy_event_tag` | `2,242` |
| `audio_low_dnsmos` | `813` |
| `text_truncated` | `399` |
| `audio_duration_out_of_range` | `204` |
| `audio_low_snr` | `77` |
| `text_consecutive_repeat` | `56` |
| `text_too_short_chars` | `33` |
| `audio_too_quiet` | `20` |
| `text_too_short_words` | `6` |
| `dup_text` | `0` |
| `dup_audio` | `0` |

---

## Repository Structure

```text
.
├── README.md                  # This Dataset Card
├── data/
│   ├── train-*.parquet        # 1,301 clips (Audio(sampling_rate=24000) + metadata)
│   └── eval-*.parquet         # 50 leak-free held-out benchmark clips
└── reports/
    ├── summary.json           # Full curation stats & rejection counts
    ├── speaker_report.csv     # Per-speaker clip counts, minutes, and mean SNR
    ├── train_metadata.csv     # Flat metadata mirror (train)
    └── eval_metadata.csv      # Flat metadata mirror (eval)
```

## Schema

| Column | Type | Description |
| :--- | :--- | :--- |
| `audio` | `Audio(24000)` | 24 kHz, 16-bit PCM mono WAV |
| `text` | `string` | Normalized Devanagari transcript |
| `language` | `string` | `bho` (Bhojpuri) or `hi` (Hindi anchor) |
| `source` | `string` | `rural_women_bhojpuri`, `vaani`, or `fleurs` |
| `source_split` | `string` | Original split/config name in upstream dataset |
| `speaker_id` | `string` | Source-prefixed speaker ID (`rw_*`, `vaani_*`, `fleurs_*`) |
| `license` | `string` | Upstream license for that row |
| `duration` | `float64` | Post-trim duration in seconds |
| `word_count` | `int64` | Devanagari token count |
| `devanagari_ratio` | `float64` | Fraction of letters belonging to Devanagari |
| `repetition_ratio` | `float64` | Token repetition ratio in utterance |
| `snr_db` | `float64` | Frame-percentile SNR estimate (dB) |
| `rms` | `float64` | Post-normalization RMS level |
| `clip_ratio` | `float64` | Fraction of clipped samples (pre-DC removal) |
| `dnsmos_ovrl` | `float64` | DNSMOS overall clarity score |
| `audio_sha1` | `string` | Quantized PCM16 SHA-1 hash for dedup/leakage checks |
| `split` | `string` | `train` or `eval` |

---

## Quick Usage

```python
from datasets import load_dataset

# Replace with your exact HF repo ID if different
ds = load_dataset("trowa-lab/bhojpuri-tts-real-clean")
print(ds)
print(ds["train"][0])
```

## Known Limitations
- **Upsampled audio:** Source recordings are predominantly native `16 kHz` (upsampled to `24 kHz` for F5-TTS/IndicF5 compatibility; frequencies above 8 kHz are not restored).
- **Multi-speaker & field acoustics:** Includes `99` speakers across rural/conversational recordings (`Rural_Women_Bhojpuri` and `Vaani`). Ideal for multi-speaker or LoRA adaptation of pretrained Indic TTS models (`IndicF5`, `Indic-Parler-TTS`), less suited for single-speaker scratch VITS/Piper training.
- **Speaker ID granularity:** `FLEURS` does not expose speaker IDs, so those `36` anchor rows share a grouped `fleurs_hi_in_unknown` ID.

---

## Attribution & Citation

All credit for the original audio recordings belongs to the upstream creators:

1. **AI4Bharat — Rural Women Bhojpuri (`CC-BY-SA-4.0`):**
   > Sakshi Joshi, Eldho Ittan George, Tahir Javed, Kaushal Bhogale, Nikhil Narasimhan, and Mitesh M. Khapra. *"Recognizing Every Voice: Towards Inclusive ASR for Rural Bhojpuri Women."* Interspeech.
   > Dataset: [ai4bharat/Rural_Women_Bhojpuri](https://huggingface.co/datasets/ai4bharat/Rural_Women_Bhojpuri)
2. **ARTPARK-IISc — Vaani (`CC-BY-4.0`):**
   > Dataset: [ARTPARK-IISc/Vaani-transcription-part](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-transcription-part)
3. **Google — FLEURS (`CC-BY-4.0`):**
   > Alexis Conneau et al. *"FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech."* IEEE SLT.
   > Dataset: [google/fleurs](https://huggingface.co/datasets/google/fleurs)

## License

Released under **[CC-BY-SA-4.0](https://creativecommons.org/licenses/by-sa/4.0/)** in compliance with the share-alike requirement of `ai4bharat/Rural_Women_Bhojpuri`. Pipeline code is MIT-licensed at [trowa-lab/bhojpuri-tts-clean](https://github.com/trowa-lab/bhojpuri-tts-clean).
