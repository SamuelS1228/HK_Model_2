\
from __future__ import annotations

import re
import pandas as pd
import numpy as np


def to_number(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = (
        series.astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .replace({"": np.nan, "nan": np.nan, "None": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def to_pct(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        s = pd.to_numeric(series, errors="coerce")
        # Interpret values greater than 1 as percentages, e.g., 15 -> 15%
        return np.where(s > 1, s / 100.0, s)
    raw = series.astype(str).str.strip()
    has_pct = raw.str.contains("%", regex=False)
    nums = to_number(raw)
    return pd.Series(np.where(has_pct | (nums > 1), nums / 100.0, nums), index=series.index, dtype="float64")


def normalize_unit_id(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip()


def clean_currency(series: pd.Series) -> pd.Series:
    return to_number(series).fillna(0.0)
