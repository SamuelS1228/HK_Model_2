\
from __future__ import annotations

import pandas as pd


REQUIRED_COLUMNS = {
    "smoothed_rates": ["Health Segment"],
    "units": ["Unit ID", "Model Year", "2026 Depreciated Value", "Depreciation Rate", "Health Segment", "Asset Category"],
    "replacement_costs": ["Asset Category", "Estimated Replacement Value", "Depreciation Rate"],
    "repair_history": ["Unit ID", "Repair Year", "Repair Amount"],
}


def validate_inputs(inputs: dict[str, pd.DataFrame | None]) -> list[str]:
    issues: list[str] = []
    for name, cols in REQUIRED_COLUMNS.items():
        df = inputs.get(name)
        if df is None or df.empty:
            issues.append(f"{name}: file is missing or empty.")
            continue
        missing = [c for c in cols if c not in df.columns]
        if missing:
            issues.append(f"{name}: missing required columns: {missing}")

    rates = inputs.get("smoothed_rates")
    if rates is not None and not rates.empty:
        age_cols = [str(i) for i in range(0, 21)] + ["21+"]
        available_age_cols = [c for c in age_cols if c in rates.columns]
        long_cols = {"Age", "Smoothed Repair %"}
        if not available_age_cols and not long_cols.issubset(set(rates.columns)):
            issues.append("smoothed_rates: expected either wide age columns 0,1,...,20,21+ or long columns Age and Smoothed Repair %.")

    units = inputs.get("units")
    if units is not None and "Unit ID" in units.columns:
        dupes = units["Unit ID"].astype(str).duplicated().sum()
        if dupes:
            issues.append(f"units: {dupes} duplicate Unit ID rows found. Unit ID should be unique.")

    return issues
