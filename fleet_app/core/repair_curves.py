\
from __future__ import annotations

import numpy as np
import pandas as pd

from fleet_app.core.normalize import to_pct


AGE_COLUMNS = list(range(0, 21)) + ["21+"]


def load_smoothed_repair_rates(smoothed_rates: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Load hard-coded smoothed repair rates.

    Supported input formats:

    Wide:
        Health Segment | 0 | 1 | ... | 20 | 21+

    Long:
        Health Segment | Age | Smoothed Repair %

    The returned smoothed_grid uses the same structure as the prior Excel model:
        Category | 0 | 1 | ... | 20 | 21+
    """
    df = smoothed_rates.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # Identify category column.
    if "Health Segment" in df.columns:
        cat_col = "Health Segment"
    elif "Health Segments" in df.columns:
        cat_col = "Health Segments"
    elif "Category" in df.columns:
        cat_col = "Category"
    else:
        raise ValueError("Smoothed rates file must include Health Segment, Health Segments, or Category column.")

    # Wide format
    required_age_labels = [str(i) for i in range(0, 21)] + ["21+"]
    if any(c in df.columns for c in required_age_labels):
        wide = pd.DataFrame()
        wide["Category"] = df[cat_col].astype(str).str.strip()
        for age in required_age_labels:
            if age in df.columns:
                wide[int(age) if age != "21+" else "21+"] = to_pct(df[age])
            else:
                wide[int(age) if age != "21+" else "21+"] = np.nan
        wide = wide.dropna(subset=["Category"])
        wide = wide[wide["Category"].ne("")]
        wide = wide.groupby("Category", as_index=False).first()
        # Fill any missing cells across ages to avoid lookup blanks.
        age_cols = list(range(0, 21)) + ["21+"]
        wide[age_cols] = wide[age_cols].interpolate(axis=1, limit_direction="both").fillna(0.0)
        clean_data = wide.melt(id_vars="Category", var_name="Age Label", value_name="Median %")
        clean_data["Age Bucket"] = clean_data["Age Label"].apply(lambda x: 21 if str(x) == "21+" else int(x))
        clean_data["Include?"] = 1
        return {
            "clean_data": clean_data,
            "model_grid": wide.copy(),
            "filled_grid": wide.copy(),
            "smoothed_grid": wide.copy(),
        }

    # Long format
    if {"Age", "Smoothed Repair %"}.issubset(set(df.columns)):
        long = pd.DataFrame()
        long["Category"] = df[cat_col].astype(str).str.strip()
        long["Age Bucket"] = pd.to_numeric(df["Age"].replace({"21+": 21}), errors="coerce").clip(upper=21)
        long["Age Label"] = long["Age Bucket"].apply(lambda x: "21+" if pd.notna(x) and int(x) >= 21 else (int(x) if pd.notna(x) else ""))
        long["Median %"] = to_pct(df["Smoothed Repair %"])
        long["Include?"] = np.where((long["Category"].ne("")) & (long["Age Bucket"].notna()) & (long["Median %"].notna()), 1, 0)

        cats = sorted(long.loc[long["Include?"].eq(1), "Category"].unique().tolist())
        age_cols = list(range(0, 21)) + ["21+"]
        wide = pd.DataFrame({"Category": cats})
        for age in age_cols:
            age_num = 21 if age == "21+" else age
            vals = []
            for cat in cats:
                subset = long[(long["Category"].eq(cat)) & (long["Age Bucket"].eq(age_num)) & (long["Include?"].eq(1))]
                vals.append(subset["Median %"].median() if not subset.empty else np.nan)
            wide[age] = vals
        wide[age_cols] = wide[age_cols].interpolate(axis=1, limit_direction="both").fillna(0.0)
        return {
            "clean_data": long,
            "model_grid": wide.copy(),
            "filled_grid": wide.copy(),
            "smoothed_grid": wide.copy(),
        }

    raise ValueError("Unsupported smoothed repair rates format.")


# Kept for backward compatibility only. The app now uses load_smoothed_repair_rates().
def build_repair_curves(data_dump: pd.DataFrame, max_age: int = 21) -> dict[str, pd.DataFrame]:
    clean = pd.DataFrame()
    clean["Category"] = data_dump["Health Segments"].astype(str).str.strip()
    clean["Age Raw"] = pd.to_numeric(data_dump["Age"], errors="coerce")
    clean["Age Bucket"] = clean["Age Raw"].clip(upper=max_age)
    clean["Age Label"] = clean["Age Bucket"].apply(lambda x: "" if pd.isna(x) else ("21+" if int(x) >= max_age else int(x)))
    clean["Median %"] = to_pct(data_dump["Median"])
    clean["Include?"] = np.where(
        (clean["Category"].eq("")) |
        (clean["Age Raw"].isna()) |
        (clean["Median %"].isna()) |
        (clean["Category"].str.lower().eq("exclude")),
        0,
        1,
    )

    categories = sorted(clean.loc[clean["Include?"].eq(1), "Category"].dropna().unique().tolist())
    ages = list(range(0, max_age)) + ["21+"]
    age_nums = np.array(list(range(0, max_age)) + [max_age], dtype=float)

    model_grid = pd.DataFrame(index=categories, columns=ages, dtype=float)
    for cat in categories:
        for age in ages:
            age_num = max_age if age == "21+" else age
            mask = (
                clean["Include?"].eq(1)
                & clean["Category"].eq(cat)
                & clean["Age Bucket"].eq(age_num)
            )
            vals = clean.loc[mask, "Median %"].dropna()
            model_grid.loc[cat, age] = vals.median() if len(vals) else np.nan

    filled_grid = model_grid.copy()
    for cat in model_grid.index:
        y = pd.to_numeric(model_grid.loc[cat], errors="coerce").to_numpy(dtype=float)
        valid = ~np.isnan(y)
        if valid.sum() == 0:
            continue
        if valid.sum() == 1:
            filled = np.repeat(y[valid][0], len(y))
        else:
            filled = np.interp(age_nums, age_nums[valid], y[valid])
        filled_grid.loc[cat] = np.maximum(filled, 0)

    smoothed_grid = filled_grid.copy()
    for age in ages:
        age_num = max_age if age == "21+" else age
        neighbor_cols = [a for a in ages if abs((max_age if a == "21+" else a) - age_num) <= 1]
        smoothed_grid[age] = filled_grid[neighbor_cols].mean(axis=1)

    for table in [model_grid, filled_grid, smoothed_grid]:
        table.index.name = "Category"
        table.reset_index(inplace=True)

    return {
        "clean_data": clean,
        "model_grid": model_grid,
        "filled_grid": filled_grid,
        "smoothed_grid": smoothed_grid,
    }


def lookup_repair_rate(smoothed_grid: pd.DataFrame, health_segment: str, age_label) -> float:
    if health_segment not in set(smoothed_grid["Category"]):
        return 0.0
    age_col = "21+" if str(age_label) == "21+" else int(age_label)
    row = smoothed_grid.loc[smoothed_grid["Category"].eq(health_segment)]
    if row.empty or age_col not in row.columns:
        return 0.0
    return float(row.iloc[0][age_col])
