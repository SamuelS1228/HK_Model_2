\
from __future__ import annotations

import numpy as np
import pandas as pd

from fleet_app.core.assumptions import Assumptions
from fleet_app.core.forecast import calculate_repair_base
from fleet_app.core.repair_curves import lookup_repair_rate


def build_current_scenario_forecast(
    unit_forecast: pd.DataFrame,
    unit_decision_summary: pd.DataFrame,
    units: pd.DataFrame,
    smoothed_grid: pd.DataFrame,
    replacement_expanded: pd.DataFrame,
    replacement_base: pd.DataFrame,
    assumptions: Assumptions,
) -> pd.DataFrame:
    decision = unit_decision_summary.set_index("Unit ID").to_dict(orient="index")
    units_map = units.set_index("Unit ID").to_dict(orient="index")
    replacement_dep_rate_map = replacement_base.set_index("Asset Category")["Depreciation Rate"].to_dict()

    rows = []
    for _, r in unit_forecast.iterrows():
        unit_id = str(r["Unit ID"])
        year = int(r["Forecast Year"])
        d = decision.get(unit_id, {})
        rec_year = d.get("Recommended Replacement Year", np.nan)
        replacement_occurred = pd.notna(rec_year) and year >= int(rec_year)

        health_segment = r["Health Segment"]
        asset_category = r["Asset Category"]

        if replacement_occurred:
            active_age = assumptions.replacement_asset_age + (year - int(rec_year))
            active_age_bucket = min(active_age, 21)
            age_label = "21+" if active_age_bucket >= 21 else active_age_bucket
            initial_replacement_value = float(d.get("Replacement Cost at Recommended Year", 0.0))
            dep_rate = float(replacement_dep_rate_map.get(asset_category, units_map.get(unit_id, {}).get("Depreciation Rate", 0.0)))
            active_depr_value = max(
                initial_replacement_value * ((1 - dep_rate) ** (year - int(rec_year))),
                initial_replacement_value * assumptions.residual_floor_pct,
            )
            repair_pct = lookup_repair_rate(smoothed_grid, health_segment, age_label)
            _, standard_factor, repair_base = calculate_repair_base(
                asset_category=asset_category,
                asset_age=active_age,
                dep_rate=dep_rate,
                current_depreciated_value=active_depr_value,
                replacement_expanded=replacement_expanded,
                assumptions=assumptions,
            )
            repair_cost = repair_base * repair_pct * ((1 + assumptions.repair_inflation) ** (year - assumptions.start_year))
            replacement_capex = initial_replacement_value if year == int(rec_year) else 0.0
        else:
            active_age = r["Current Asset Age"]
            age_label = r["Age Label"]
            active_depr_value = r["Forecast Depreciated Value"]
            repair_pct = r["Smoothed Repair %"]
            repair_base = r["Standardized Repair Base Value"]
            repair_cost = r["Inflated Repair Cost"]
            replacement_capex = 0.0
            standard_factor = r["Standard Depreciation Factor"]

        rows.append({
            "Unit ID": unit_id,
            "Forecast Year": year,
            "Health Segment": health_segment,
            "Asset Category": asset_category,
            "Recommended Replacement Year": rec_year,
            "Replacement Occurred?": bool(replacement_occurred),
            "Active Asset Age": active_age,
            "Age Label": age_label,
            "Active Depreciated Value": active_depr_value,
            "Smoothed Repair %": repair_pct,
            "Scenario Repair Cost": repair_cost,
            "Replacement Capex": replacement_capex,
            "Total Scenario Cost": repair_cost + replacement_capex,
            "Do-Nothing Repair Cost": r["Inflated Repair Cost"],
            "Do-Nothing Asset Age": r["Current Asset Age"],
            "Scenario Repair Base New Replacement Value": r["Repair Base New Replacement Value"],
            "Scenario Standard Depreciation Factor": standard_factor,
            "Scenario Standardized Repair Base Value": repair_base,
            "Scenario Formula Trace": "Before replacement, scenario repair equals do-nothing. After replacement, scenario repair uses replacement asset age and standardized repair base.",
        })
    return pd.DataFrame(rows)
