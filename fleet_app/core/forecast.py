\
from __future__ import annotations

import numpy as np
import pandas as pd

from fleet_app.core.assumptions import Assumptions
from fleet_app.core.normalize import normalize_unit_id, clean_currency, to_pct
from fleet_app.core.repair_curves import lookup_repair_rate


def prepare_units(units: pd.DataFrame) -> pd.DataFrame:
    df = units.copy()
    df["Unit ID"] = normalize_unit_id(df["Unit ID"])
    df["Model Year"] = pd.to_numeric(df["Model Year"], errors="coerce")
    df["2026 Depreciated Value"] = clean_currency(df["2026 Depreciated Value"])
    df["Depreciation Rate"] = to_pct(df["Depreciation Rate"])
    df["Health Segment"] = df["Health Segment"].astype(str).str.strip()
    df["Asset Category"] = df["Asset Category"].astype(str).str.strip()
    return df.drop_duplicates("Unit ID", keep="last")


def build_unit_repair_profile(
    units: pd.DataFrame,
    repair_history: pd.DataFrame,
    replacement_expanded: pd.DataFrame,
    assumptions: Assumptions,
) -> pd.DataFrame:
    hist = repair_history.copy()
    hist["Unit ID"] = normalize_unit_id(hist["Unit ID"])
    hist["Repair Year"] = pd.to_numeric(hist["Repair Year"], errors="coerce")
    hist["Repair Amount Numeric"] = clean_currency(hist["Repair Amount"])

    hist_window = hist[
        (hist["Repair Year"] >= assumptions.historical_start_year)
        & (hist["Repair Year"] <= assumptions.historical_end_year)
    ]

    spend = hist_window.groupby("Unit ID", as_index=False)["Repair Amount Numeric"].sum()
    spend.rename(columns={"Repair Amount Numeric": "Historical Repair Spend"}, inplace=True)

    profile = units[["Unit ID", "Health Segment", "Asset Category", "Model Year", "2026 Depreciated Value"]].copy()
    profile = profile.merge(spend, on="Unit ID", how="left")
    profile["Historical Repair Spend"] = profile["Historical Repair Spend"].fillna(0.0)

    profile["Current Age"] = np.where(
        profile["Model Year"].notna(),
        np.maximum(0, assumptions.start_year - profile["Model Year"]),
        assumptions.unknown_model_year_default_age,
    )

    years_count = assumptions.historical_end_year - assumptions.historical_start_year + 1
    profile["Avg Annual Historical Repair Spend"] = profile["Historical Repair Spend"] / max(years_count, 1)

    new_values = replacement_expanded[replacement_expanded["Replacement Asset Age"].eq(0)][
        ["Asset Category", "Age-Adjusted Replacement Value"]
    ].rename(columns={"Age-Adjusted Replacement Value": "New Replacement Value"})
    profile = profile.merge(new_values, on="Asset Category", how="left")

    profile["Repair Spend % of Replacement Value"] = profile["Historical Repair Spend"] / profile["New Replacement Value"].replace(0, np.nan)
    profile["Repair Spend % of Depreciated Value"] = profile["Historical Repair Spend"] / profile["2026 Depreciated Value"].replace(0, np.nan)
    profile[["Repair Spend % of Replacement Value", "Repair Spend % of Depreciated Value"]] = profile[
        ["Repair Spend % of Replacement Value", "Repair Spend % of Depreciated Value"]
    ].fillna(0.0)

    return profile


def get_new_replacement_value(asset_category: str, replacement_expanded: pd.DataFrame) -> float:
    row = replacement_expanded[
        (replacement_expanded["Asset Category"].eq(asset_category))
        & (replacement_expanded["Replacement Asset Age"].eq(0))
    ]
    return 0.0 if row.empty else float(row.iloc[0]["Age-Adjusted Replacement Value"])


def calculate_repair_base(
    asset_category: str,
    asset_age: float,
    dep_rate: float,
    current_depreciated_value: float,
    replacement_expanded: pd.DataFrame,
    assumptions: Assumptions,
) -> tuple[float, float, float]:
    new_replacement_value = get_new_replacement_value(asset_category, replacement_expanded)
    standard_factor = max((1 - dep_rate) ** asset_age, assumptions.residual_floor_pct)

    if assumptions.repair_cost_basis == "current_depreciated_value":
        repair_base = current_depreciated_value
    elif assumptions.repair_cost_basis == "new_replacement_value":
        repair_base = new_replacement_value
    else:
        repair_base = new_replacement_value * standard_factor

    return new_replacement_value, standard_factor, repair_base


def build_unit_forecast(
    units: pd.DataFrame,
    unit_repair_profile: pd.DataFrame,
    smoothed_grid: pd.DataFrame,
    replacement_expanded: pd.DataFrame,
    assumptions: Assumptions,
) -> pd.DataFrame:
    rows = []
    hist_floor_map = unit_repair_profile.set_index("Unit ID")["Avg Annual Historical Repair Spend"].to_dict()

    for _, u in units.iterrows():
        unit_id = str(u["Unit ID"])
        model_year = u["Model Year"]
        dep_rate = float(u["Depreciation Rate"]) if pd.notna(u["Depreciation Rate"]) else 0.0
        current_2026_value = float(u["2026 Depreciated Value"])
        health_segment = str(u["Health Segment"])
        asset_category = str(u["Asset Category"])

        for year in assumptions.years:
            if pd.notna(model_year):
                age = max(0, int(year - model_year))
            else:
                age = assumptions.unknown_model_year_default_age + (year - assumptions.start_year)

            age_bucket = min(age, 21)
            age_label = "21+" if age_bucket >= 21 else age_bucket

            forecast_depr_value = max(
                current_2026_value * ((1 - dep_rate) ** (year - assumptions.start_year)),
                current_2026_value * assumptions.residual_floor_pct,
            )

            repair_pct = lookup_repair_rate(smoothed_grid, health_segment, age_label)
            repair_base_new, standard_factor, standardized_repair_base = calculate_repair_base(
                asset_category=asset_category,
                asset_age=age,
                dep_rate=dep_rate,
                current_depreciated_value=forecast_depr_value,
                replacement_expanded=replacement_expanded,
                assumptions=assumptions,
            )

            modeled_base_repair = standardized_repair_base * repair_pct
            hist_floor = float(hist_floor_map.get(unit_id, 0.0))
            if age >= assumptions.historical_floor_min_age:
                base_repair_cost = max(hist_floor, modeled_base_repair)
                historical_floor_applied = hist_floor > modeled_base_repair
            else:
                base_repair_cost = modeled_base_repair
                historical_floor_applied = False

            repair_inflation_factor = (1 + assumptions.repair_inflation) ** (year - assumptions.start_year)
            inflated_repair_cost = base_repair_cost * repair_inflation_factor

            rows.append({
                "Unit ID": unit_id,
                "Health Segment": health_segment,
                "Asset Category": asset_category,
                "Model Year": model_year,
                "Depreciation Rate": dep_rate,
                "Forecast Year": year,
                "Current Asset Age": age,
                "Age Bucket": age_bucket,
                "Age Label": age_label,
                "Forecast Depreciated Value": forecast_depr_value,
                "Smoothed Repair %": repair_pct,
                "Base Repair Cost": base_repair_cost,
                "Repair Inflation Factor": repair_inflation_factor,
                "Inflated Repair Cost": inflated_repair_cost,
                "Unit-Year Key": f"{unit_id}|{year}",
                "Avg Yrly Repair Spend": hist_floor,
                "Repair Base New Replacement Value": repair_base_new,
                "Standard Depreciation Factor": standard_factor,
                "Standardized Repair Base Value": standardized_repair_base,
                "Historical Floor Applied?": historical_floor_applied,
                "Repair Cost Formula Trace": (
                    "IF(Current Asset Age >= Historical Floor Min Age, "
                    "MAX(Avg Annual Historical Repair Spend, Standardized Repair Base Value * Smoothed Repair %), "
                    "Standardized Repair Base Value * Smoothed Repair %) * Repair Inflation Factor"
                ),
            })

    return pd.DataFrame(rows)
