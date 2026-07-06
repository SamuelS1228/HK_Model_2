\
from __future__ import annotations

import pandas as pd


def read_uploaded_table(uploaded_file, required: bool = True) -> pd.DataFrame | None:
    if uploaded_file is None:
        if required:
            raise ValueError("Missing required upload.")
        return None

    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(uploaded_file)

    raise ValueError(f"Unsupported file type: {uploaded_file.name}")
