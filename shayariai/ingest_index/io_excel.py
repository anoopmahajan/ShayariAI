# ======================================================================
# File: shayariai/ingest_index/io_excel.py
# Purpose:
#   Read the Excel dataset (id, poet, verse_text) using the path from config.py,
#   perform basic validation, and return a clean pandas DataFrame + an ingest
#   report (counts, drops). This is the only module that touches Excel I/O.
#
# Usage:
#   from shayariai.ingest_index.io_excel import load_dataset
#   df, report = load_dataset()
#   print(report)
# ======================================================================

from __future__ import annotations

from typing import Dict, Tuple

import pandas as pd

from shayariai.ingest_index.config import settings




def _check_required_columns(df: pd.DataFrame) -> None:
    """
    Simple guardrail: ensure id/poet/verse_text columns exist.
    We fail fast here so downstream modules don't guess or silently misbehave.
    """
    required = {
        settings.data.id_column,
        settings.data.poet_column,
        settings.data.verse_column,
    }
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s): {missing}. "
            f"Found: {list(df.columns)}"
        )


def _drop_empty_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows where ALL of the key fields are null/blank.
    If only some fields are blank, we keep the row (normalizer can still handle text).
    """
    key_cols = [
        settings.data.id_column,
        settings.data.poet_column,
        settings.data.verse_column,
    ]
    # Drop rows that are entirely NA across key columns
    mask_all_na = df[key_cols].isna().all(axis=1)
    return df.loc[~mask_all_na].copy()


def _trim_strings(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strip leading/trailing whitespace on string columns — a light cleanup step
    before normalization/embedding. Non-string columns are left as-is.
    """
    out = df.copy()
    for col in [settings.data.id_column, settings.data.poet_column, settings.data.verse_column]:
        if col in out.columns:
            out[col] = out[col].astype(str).map(lambda x: x.strip())
    return out


def load_dataset() -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Orchestration helper:
    1) Read Excel from config path
    2) Validate required columns
    3) Drop fully-empty rows
    4) Trim string fields
    Returns:
        df: cleaned DataFrame ready for normalization
        report: simple counts {'rows_read', 'rows_after_drop', 'rows_trimmed'} for logs
    """
    excel_path = settings.data.input_excel

    # 1) Read Excel — use openpyxl engine implicitly; if your file is large, consider dtype hints.
    df_raw = pd.read_excel(excel_path)

    # 2) Sanity checks
    _check_required_columns(df_raw)

    rows_read = len(df_raw)

    # 3) Remove fully-empty rows across key columns
    df_no_empty = _drop_empty_rows(df_raw)
    rows_after_drop = len(df_no_empty)

    # 4) Trim string fields
    df_trim = _trim_strings(df_no_empty)
    rows_trimmed = len(df_trim)

    report = {
        "rows_read": rows_read,
        "rows_after_drop": rows_after_drop,
        "rows_trimmed": rows_trimmed,
    }

    # Friendly console line (only if verbose mode is ON in YAML)
    if settings.runtime.verbose if hasattr(settings, "runtime") else True:
        print(
            f"📗 Excel loaded: {excel_path} | "
            f"in={rows_read} → after_drop={rows_after_drop} → trimmed={rows_trimmed}"
        )

    return df_trim, report

if __name__ == "__main__":
    # Mini demo: load the Excel and print a tiny report + first 3 rows
    df, report = load_dataset()
    print("Report:", report)
    print(df.head(3).to_string(index=False))
