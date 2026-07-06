\
from __future__ import annotations

import numpy as np
import pandas as pd

from fleet_app.core.normalize import normalize_unit_id, to_number


def build_replacement_priority(unit_decision_summary: pd.DataFrame, health_score: pd.DataFrame | None = None) -> pd.DataFrame:
    df = unit_decision_summary[pd.notna(unit_decision_summary["Recommended Replacement Year"])].copy()

    if health_score is not None and not health_score.empty:
        hs = health_score.copy()
        hs["Unit ID"] = normalize_unit_id(hs["Unit ID"])
        # Accept either explicit Health Score or use column U if uploaded with original wide sheet.
        if "Health Score" in hs.columns:
            score_col = "Health Score"
        elif len(hs.columns) >= 21:
            score_col = hs.columns[20]
        else:
            score_col = None
        if score_col:
            hs["Health Score"] = to_number(hs[score_col])
            df = df.merge(hs[["Unit ID", "Health Score"]], on="Unit ID", how="left")
        else:
            df["Health Score"] = np.nan
    else:
        df["Health Score"] = np.nan

    # Fallback priority score if no health score is provided.
    fallback = (
        df["Cumulative Repair % of Replacement Value"].fillna(0) * 100
        + df["Cumulative Repair % of Depreciated Value"].fillna(0) * 25
        + df["Current Age"].fillna(0) * 5
        + df["Economic Savings at Replacement"].fillna(0).clip(lower=0) / 10000
    )
    df["Priority Score"] = df["Health Score"].fillna(fallback)

    df = df.sort_values(
        ["Priority Score", "Recommended Replacement Year"],
        ascending=[False, True],
    ).reset_index(drop=True)

    df.insert(0, "Priority Rank", np.arange(1, len(df) + 1))
    n = len(df)
    if n:
        df.insert(
            1,
            "Priority Tier",
            [
                "Tier 1 - Highest" if i <= int(np.ceil(n * 0.25))
                else "Tier 2 - High" if i <= int(np.ceil(n * 0.50))
                else "Tier 3 - Medium" if i <= int(np.ceil(n * 0.75))
                else "Tier 4 - Lower"
                for i in range(1, n + 1)
            ],
        )
    else:
        df.insert(1, "Priority Tier", [])

    keep = [
        "Priority Rank",
        "Priority Tier",
        "Unit ID",
        "Health Segment",
        "Asset Category",
        "Current Age",
        "Recommended Replacement Year",
        "Replacement Asset Age",
        "Replacement Cost at Recommended Year",
        "Economic Savings at Replacement",
        "Prior Historical Repair Spend",
        "Cumulative Repair % of Replacement Value",
        "Cumulative Repair % of Depreciated Value",
        "Decision Reason",
        "Health Score",
        "Priority Score",
    ]
    return df[[c for c in keep if c in df.columns]]
