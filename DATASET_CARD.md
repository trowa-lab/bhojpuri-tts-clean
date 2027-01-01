---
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
pretty_name: Bhojpuri TTS Real Clean (trowa-lab)
---

# Bhojpuri TTS Real Clean (`trowa-lab/bhojpuri-tts-real-clean`)

A multi-source, noise-filtered, loudness-standardized dataset of **real human Bhojpuri speech** (with a small Hindi anchor subset) curated for fine-tuning and benchmarking **F5-TTS / [ai4bharat/IndicF5](https://huggingface.co/ai4bharat/IndicF5)**.

## Upstream Sources & Attribution
This dataset combines filtered real speech from the following open-source corpora. All credit belongs to the original creators:

1. **[ai4bharat/Rural_Women_Bhojpuri](https://huggingface.co/datasets/ai4bharat/Rural_Women_Bhojpuri)** (`CC-BY-SA-4.0`) — Only `train_real` and `benchmark` splits are used; `train_synthetic` is completely excluded.
   > Sakshi Joshi, Eldho Ittan George, Tahir Javed, Kaushal Bhogale, Nikhil Narasimhan, and Mitesh M. Khapra. *"Recognizing Every Voice: Towards Inclusive ASR for Rural Bhojpuri Women."* Interspeech.
2. **SYSPIN Bhojpuri** (`CC-BY-4.0`) — Studio-grade Bhojpuri speech corpus.
3. **[ARTPARK-IISc/Vaani-transcription-part](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-transcription-part)** (`CC-BY-4.0`) — Spontaneous regional speech corpus.
4. **[google/fleurs](https://huggingface.co/datasets/google/fleurs)** (`CC-BY-4.0`) — Bhojpuri (`bho_in`) and small Hindi (`hi_in`) read speech subsets.

## Schema
| Column | Type | Description |
| :--- | :--- | :--- |
| `audio` | `Audio(24000)` | 24 kHz, 16-bit PCM mono WAV |
| `text` | `string` | Normalized Devanagari transcript |
| `language` | `string` | `bho` (Bhojpuri) or `hi` (Hindi anchor) |
| `source` | `string` | `rural_women_bhojpuri`, `syspin`, `vaani`, or `fleurs` |
| `source_split` | `string` | Original split name in upstream dataset |
| `speaker_id` | `string` | Source-prefixed anonymized speaker ID |
| `duration` | `float64` | Post-trim duration in seconds |
| `snr_db` | `float64` | Frame-percentile SNR estimate (dB) |
| `clip_ratio` | `float64` | Fraction of near-full-scale samples |
| `dnsmos_ovrl` | `float64` | Optional DNSMOS overall clarity score |
| `split` | `string` | `train` or `eval` (leak-free) |

## Filtering Summary
- **Duration:** `2.5s – 12.0s` after silence trimming
- **Transcript hygiene:** NFC Unicode normalization, Devanagari script ratio `>= 0.80`, zero-width char removal, consecutive duplicate-word rejection, repetition ratio `<= 0.50`, min 3 words
- **Audio clarity:** DC offset removal, NaN/Inf check, clipping cap `<= 0.005`, per-source SNR proxy (`16–20 dB+`), optional DNSMOS OVRL filtering
- **Standardization:** Mono, **24 kHz**, silence trimmed with `0.15s` padding + `5ms` anti-click fade, `-23 LUFS` loudness normalization (`-1 dBFS` peak cap)
- **Splits:** Held-out `eval` set with zero normalized-text overlap against `train`

## Dataset Statistics
_Paste exact values from `outputs/bhojpuri_tts_clean/summary.json` after running the pipeline:_
- **Train clips:** `<train_clips>` (`<train_minutes>` min)
- **Eval clips:** `<eval_clips>` (`<eval_minutes>` min)
- **Language mix (train):** `<bho_pct>% bho` / `<hi_pct>% hi`
- **Unique speakers:** `<unique_speakers>`

## License
Released under **`CC-BY-SA-4.0`**, matching the share-alike requirement of `ai4bharat/Rural_Women_Bhojpuri`.
