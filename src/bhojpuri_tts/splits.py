"""Deduplication, leak-free train/eval splitting, and Hindi ratio balancing."""

from __future__ import annotations

import pandas as pd

from bhojpuri_tts.config import SplitsConfig


def deduplicate_records(df: pd.DataFrame, cfg: SplitsConfig) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove exact duplicate transcripts and duplicate audio hashes (keeping highest quality)."""
    removed = {"dup_text": 0, "dup_audio": 0}
    if df.empty:
        return df.copy(), removed

    sort_cols = [c for c in ("dnsmos_ovrl", "snr_db") if c in df.columns]
    if sort_cols:
        out = df.sort_values(
            sort_cols, ascending=False, na_position="last", kind="mergesort"
        ).copy()
    else:
        out = df.copy()

    if cfg.deduplicate_text and "text" in out.columns:
        before = len(out)
        out = out.drop_duplicates(subset=["text"], keep="first")
        removed["dup_text"] = before - len(out)

    if cfg.deduplicate_audio_hash and "audio_sha1" in out.columns:
        before = len(out)
        out = out.drop_duplicates(subset=["audio_sha1"], keep="first")
        removed["dup_audio"] = before - len(out)

    return out.reset_index(drop=True), removed


def build_train_eval_splits(
    df: pd.DataFrame,
    cfg: SplitsConfig,
    *,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create a leak-free (train_df, eval_df) pair:
    1. Prefer clean Bhojpuri clips from `eval_preferred_sources` / `eval_preferred_splits`.
    2. Top up from remaining Bhojpuri clips if preferred pool is smaller than `eval_max_clips`
       (never starving `train` when total clips <= 1).
    3. Drop any row from `train` whose normalized text or `audio_sha1` appears in `eval`.
    4. Cap Hindi training rows so Hindi represents ~`hindi_ratio` of final training clips.
    """
    if df.empty:
        empty = df.copy()
        empty["split"] = pd.Series(dtype="object")
        return empty, empty.copy()

    work = df.copy().reset_index(drop=True)
    eval_indices: list[int] = []

    if cfg.eval_max_clips > 0:
        bho_mask = work["language"] == "bho"
        pref_mask = (
            bho_mask
            & work["source"].isin(cfg.eval_preferred_sources)
            & work["source_split"].isin(cfg.eval_preferred_splits)
        )
        pref_idx = work.index[pref_mask].tolist()

        if len(pref_idx) >= cfg.eval_max_clips:
            rng_df = work.loc[pref_idx].sample(n=cfg.eval_max_clips, random_state=seed)
            eval_indices = rng_df.index.tolist()
        else:
            eval_indices = list(pref_idx)
            remaining_needed = cfg.eval_max_clips - len(eval_indices)
            fallback_mask = bho_mask & ~work.index.isin(eval_indices)
            fallback_idx = work.index[fallback_mask].tolist()
            # Keep at least 1 Bhojpuri clip in train if possible.
            if len(fallback_idx) > 1 and remaining_needed > 0:
                take = min(remaining_needed, len(fallback_idx) - 1)
                take = min(take, max(1, int(0.15 * len(fallback_idx))))
                rng_df = work.loc[fallback_idx].sample(n=take, random_state=seed)
                eval_indices.extend(rng_df.index.tolist())

    eval_df = work.loc[eval_indices].copy().reset_index(drop=True)
    eval_df["split"] = "eval"

    eval_texts = set(eval_df["text"].tolist()) if not eval_df.empty else set()
    eval_hashes = (
        set(eval_df["audio_sha1"].tolist())
        if (not eval_df.empty and "audio_sha1" in eval_df.columns)
        else set()
    )
    train_pool = work.loc[~work.index.isin(eval_indices)].copy()
    if eval_texts:
        train_pool = train_pool[~train_pool["text"].isin(eval_texts)].copy()
    if eval_hashes:
        train_pool = train_pool[~train_pool["audio_sha1"].isin(eval_hashes)].copy()

    bho_train = train_pool[train_pool["language"] == "bho"].copy()
    hi_train = train_pool[train_pool["language"] == "hi"].copy()

    # Target: hi_count / (bho_count + hi_count) <= hindi_ratio
    if cfg.hindi_ratio <= 0.0 or bho_train.empty:
        hi_keep = hi_train.iloc[0:0].copy()
    else:
        max_hi = int((cfg.hindi_ratio / (1.0 - cfg.hindi_ratio)) * len(bho_train))
        if len(hi_train) > max_hi:
            sort_cols = [c for c in ("dnsmos_ovrl", "snr_db") if c in hi_train.columns]
            if sort_cols:
                hi_train = hi_train.sort_values(
                    sort_cols, ascending=False, na_position="last", kind="mergesort"
                )
            hi_keep = hi_train.head(max_hi).copy()
        else:
            hi_keep = hi_train

    train_df = pd.concat([bho_train, hi_keep], ignore_index=True)
    train_df = train_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    train_df["split"] = "train"

    return train_df, eval_df
