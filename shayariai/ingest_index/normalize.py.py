# ======================================================================
# File: shayariai/ingest_index/normalize.py
# Purpose:
#   Light, deterministic text cleanup for verse_text:
#     - Replace "/" with a newline (each sher on two lines)
#     - Collapse repeated spaces
#     - Unicode NFC normalize (optional but safe)
#     - Exact deduplication AFTER normalization (keep first)
#
# Usage:
#   from shayariai.ingest_index.io_excel import load_dataset
#   from shayariai.ingest_index.normalize import normalize_dataframe
#   df, report = load_dataset()
#   df_norm, norm_report = normalize_dataframe(df)
#   print(norm_report)
# ======================================================================

from __future__ import annotations

import re
import unicodedata
from typing import Dict, Tuple

import pandas as pd

from shayariai.ingest_index.config import settings


_whitespace_re = re.compile(r"\s+")  # collapse multiple spaces/tabs/newlines into a single space


def normalize_verse(text: str) -> str:
    """
    Core normalization for a single verse string:
    - Replace "/" with newline, as your dataset uses "/" as a line break
    - Collapse repeated whitespace inside lines (but keep newline we just inserted)
    - Apply NFC Unicode normalization for consistent diacritics/Devanagari forms
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    # Replace slash with newline only if configured
    if getattr(settings, "normalize", None) and settings.normalize.replace_slash_with_newline:
        text = text.replace("/", "\n")

    # For collapsing whitespace, we want to preserve the newlines we just inserted.
    # Strategy: split by newline, normalize each line, then rejoin.
    lines = [ln.strip() for ln in text.split("\n")]
    lines = [_whitespace_re.sub(" ", ln) for ln in lines]  # collapse internal spaces
    text = "\n".join(lines)

    # Unicode NFC — safer for Hindi/Urdu/Persian scripts and diacritics
    text = unicodedata.normalize("NFC", text)

    return text


def normalize_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Apply normalization to the verse_text column and then drop exact duplicates.
    Returns:
        df_out: normalized, deduplicated DataFrame
        report: {'rows_in', 'rows_after_norm', 'dupes_dropped'}
    """
    id_col = settings.data.id_column
    poet_col = settings.data.poet_column
    verse_col = settings.data.verse_column

    rows_in = len(df)

    # 1) Normalize verse_text
    out = df.copy()
    out[verse_col] = out[verse_col].map(normalize_verse)

    rows_after_norm = len(out)

    # 2) Drop exact duplicates on FULL (id, poet, verse) tuple OR just verse?
    #    For safety, we'll dedupe on the verse text alone; keep the first occurrence.
    #    If later you discover duplicate verses by different poets are meaningful,
    #    switch to subset=[id_col] or a combined subset.
    if getattr(settings, "normalize", None) and settings.normalize.dedupe_exact:
        before = len(out)
        out = out.drop_duplicates(subset=[verse_col], keep="first").reset_index(drop=True)
        dupes_dropped = before - len(out)
    else:
        dupes_dropped = 0

    report = {
        "rows_in": rows_in,
        "rows_after_norm": rows_after_norm,
        "dupes_dropped": dupes_dropped,
    }

    if settings.runtime.verbose if hasattr(settings, "runtime") else True:
        print(
            f"🧹 Normalized verses | in={rows_in} → after_norm={rows_after_norm} | "
            f"dupes_dropped={dupes_dropped}"
        )

    return out, report
