\
from __future__ import annotations

import pandas as pd
import numpy as np

from fleet_app.core.assumptions import Assumptions
from fleet_app.core.normalize import clean_currency, to_pct


def build_replacement_costs(replacement_costs: pd.DataFrame, assumptions: Assumptions) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = replacement_costs.copy()
    base["Asset Category"] = base["Asset Category"].astype(str).str.strip()
    base["Estimated Replacement Value"] = clean_currency(base["Estimated Replacement Value"])
    base["Depreciation Rate"] = to_pct(base["Depreciation Rate"])
    base = base.dropna(subset=["Asset Category"]).drop_duplicates("Asset Category", keep="last")

    rows = []
    for _, row in base.iterrows():
        cat = row["Asset Category"]
        new_value = float(row["Estimated Replacement Value"])
        dep_rate = float(row["Depreciation Rate"])
        for age in range(0, 22):
            calculated = new_value * ((1 - dep_rate) ** age)
            floor = new_value * assumptions.residual_floor_pct
            age_adjusted = max(calculated, floor)
            rows.append({
                "Asset Category": cat,
                "Replacement Asset Age": age,
                "Base New Replacement Value": new_value,
                "Depreciation Rate": dep_rate,
                "Age-Adjusted Replacement Value": age_adjusted,
                "Key": f"{cat}|{age}",
                "Trace Formula": "MAX(Base New Replacement Value*(1-Depreciation Rate)^Replacement Asset Age, Base New Replacement Value*Residual Floor %)",
            })

    expanded = pd.DataFrame(rows)
    return base, expanded
