\
from __future__ import annotations

import numpy as np
import pandas as pd

from fleet_app.core.assumptions import Assumptions
from fleet_app.core.forecast import calculate_repair_base, get_new_replacement_value
from fleet_app.core.repair_curves import lookup_repair_rate


def pv_factor(year: int, assumptions: Assumptions) -> float:
    return 1 / ((1 + assumptions.discount_rate) ** (year - assumptions.start_year))


def build_decision_engine(
    units: pd.DataFrame,
    unit_repair_profile: pd.DataFrame,
    unit_forecast: pd.DataFrame,
    smoothed_grid: pd.DataFrame,
    replacement_expanded: pd.DataFrame,
    replacement_base: pd.DataFrame,
    assumptions: Assumptions,
) -> pd.DataFrame:
    hist_spend_map = unit_repair_profile.set_index("Unit ID")["Historical Repair Spend"].to_dict()
    unit_info = units.set_index("Unit ID").to_dict(orient="index")

    # Precompute do-nothing PV by unit and candidate year.
    uf = unit_forecast.copy()
    uf["PV Repair Cost"] = uf["Inflated Repair Cost"] * uf["Forecast Year"].map(lambda y: pv_factor(int(y), assumptions))
    do_nothing_pv = (
        uf.groupby("Unit ID")
        .apply(lambda g: {
            year: float(g.loc[g["Forecast Year"] >= year, "PV Repair Cost"].sum())
            for year in assumptions.years
        })
        .to_dict()
    )

    forecast_value_lookup = uf.set_index(["Unit ID", "Forecast Year"])["Forecast Depreciated Value"].to_dict()
    modeled_through_lookup = (
        uf.groupby("Unit ID")
        .apply(lambda g: {
            year: float(g.loc[(g["Forecast Year"] >= assumptions.start_year) & (g["Forecast Year"] <= year), "Inflated Repair Cost"].sum())
            for year in assumptions.years
        })
        .to_dict()
    )

    rows = []
    for unit_id, info in unit_info.items():
        model_year = info.get("Model Year")
        health_segment = info.get("Health Segment")
        asset_category = info.get("Asset Category")
        original_dep_rate = float(info.get("Depreciation Rate", 0) or 0)

        cat_base = replacement_base[replacement_base["Asset Category"].eq(asset_category)]
        replacement_dep_rate = float(cat_base.iloc[0]["Depreciation Rate"]) if not cat_base.empty else original_dep_rate

        key_age = f"{asset_category}|{assumptions.replacement_asset_age}"
        repl_row = replacement_expanded[replacement_expanded["Key"].eq(key_age)]
        base_replacement_value = float(repl_row.iloc[0]["Age-Adjusted Replacement Value"]) if not repl_row.empty else 0.0

        new_replacement_value = get_new_replacement_value(asset_category, replacement_expanded)

        for candidate_year in assumptions.years:
            if pd.notna(model_year):
                candidate_age = max(0, int(candidate_year - model_year))
            else:
                candidate_age = assumptions.unknown_model_year_default_age + (candidate_year - assumptions.start_year)

            eligible = candidate_age >= assumptions.min_replacement_age

            prior_spend = float(hist_spend_map.get(unit_id, 0.0))
            modeled_through = modeled_through_lookup.get(unit_id, {}).get(candidate_year, 0.0)
            cumulative_spend = prior_spend + modeled_through

            inflated_replacement_value = base_replacement_value * (
                (1 + assumptions.replacement_cost_inflation) ** (candidate_year - assumptions.replacement_cost_base_year)
            )

            cumulative_pct_repl = cumulative_spend / inflated_replacement_value if inflated_replacement_value else 0.0
            cumulative_trigger = cumulative_pct_repl >= assumptions.cumulative_repair_trigger if assumptions.use_cumulative_trigger else False

            current_depr_value = float(forecast_value_lookup.get((unit_id, candidate_year), 0.0))
            cumulative_pct_depr = cumulative_spend / current_depr_value if current_depr_value else 0.0

            do_nothing_remaining_pv = do_nothing_pv.get(unit_id, {}).get(candidate_year, 0.0)

            # Replacement path: capex in candidate year + repair costs on replacement asset from candidate year onward.
            replace_pv_repair = 0.0
            replace_trace_rows = []
            for year in assumptions.years:
                if year < candidate_year:
                    continue
                replacement_age = assumptions.replacement_asset_age + (year - candidate_year)
                age_bucket = min(replacement_age, 21)
                age_label = "21+" if age_bucket >= 21 else age_bucket
                repair_pct = lookup_repair_rate(smoothed_grid, health_segment, age_label)

                # standardized repair base for replacement at the active replacement age
                _, standard_factor, repair_base = calculate_repair_base(
                    asset_category=asset_category,
                    asset_age=replacement_age,
                    dep_rate=replacement_dep_rate,
                    current_depreciated_value=inflated_replacement_value * max((1 - replacement_dep_rate) ** (year - candidate_year), assumptions.residual_floor_pct),
                    replacement_expanded=replacement_expanded,
                    assumptions=assumptions,
                )

                repair_cost = repair_base * repair_pct * ((1 + assumptions.repair_inflation) ** (year - assumptions.start_year))
                repair_pv = repair_cost * pv_factor(year, assumptions)
                replace_pv_repair += repair_pv
                replace_trace_rows.append(f"{year}: age {replacement_age}, base {repair_base:,.0f}, pct {repair_pct:.2%}, repair {repair_cost:,.0f}, PV {repair_pv:,.0f}")

            pv_capex = inflated_replacement_value * pv_factor(candidate_year, assumptions)
            replace_remaining_pv = pv_capex + replace_pv_repair
            economic_savings = do_nothing_remaining_pv - replace_remaining_pv
            economic_trigger = economic_savings >= assumptions.min_economic_savings if assumptions.use_economic_trigger else False

            replacement_candidate = bool(eligible and (economic_trigger or cumulative_trigger))
            if not eligible:
                reason = "Blocked - below minimum replacement age"
            elif economic_trigger and cumulative_trigger:
                reason = "Economic + cumulative repair trigger"
            elif economic_trigger:
                reason = "Economic replacement: replacing is cheaper than maintaining"
            elif cumulative_trigger:
                reason = "Cumulative repair burden exceeds threshold"
            else:
                reason = "Continue maintenance"

            rows.append({
                "Unit ID": unit_id,
                "Candidate Replacement Year": candidate_year,
                "Asset Age in Candidate Year": candidate_age,
                "Eligible for Replacement?": eligible,
                "Prior Historical Repair Spend": prior_spend,
                "Modeled Repair Spend Through Candidate Year": modeled_through,
                "Cumulative Repair Spend Through Candidate Year": cumulative_spend,
                "Replacement Asset Age": assumptions.replacement_asset_age,
                "Replacement Value at Selected Age": base_replacement_value,
                "Inflated Replacement Value": inflated_replacement_value,
                "Cumulative Repair Spend % of Replacement Value": cumulative_pct_repl,
                "Cumulative Repair Trigger Met?": cumulative_trigger,
                "Current Asset Depreciated Value in Candidate Year": current_depr_value,
                "Cumulative Repair Spend % of Depreciated Value": cumulative_pct_depr,
                "Do-Nothing Remaining PV Cost": do_nothing_remaining_pv,
                "Replace Remaining PV Cost": replace_remaining_pv,
                "Economic Savings from Replacement": economic_savings,
                "Economic Trigger Met?": economic_trigger,
                "Replacement Candidate?": replacement_candidate,
                "Decision Reason": reason,
                "PV Capex Trace": pv_capex,
                "PV Repair Trace": replace_pv_repair,
                "Replace Repair Trace Detail": " | ".join(replace_trace_rows),
                "Economic Formula Trace": "Do-Nothing Remaining PV Cost - Replace Remaining PV Cost",
            })

    return pd.DataFrame(rows)


def build_unit_decision_summary(decision_engine: pd.DataFrame, units: pd.DataFrame, unit_repair_profile: pd.DataFrame) -> pd.DataFrame:
    rows = []
    profile = unit_repair_profile.set_index("Unit ID").to_dict(orient="index")
    for _, u in units.iterrows():
        unit_id = str(u["Unit ID"])
        candidates = decision_engine[
            decision_engine["Unit ID"].eq(unit_id)
            & decision_engine["Replacement Candidate?"].eq(True)
        ].sort_values("Candidate Replacement Year")

        p = profile.get(unit_id, {})
        if candidates.empty:
            rows.append({
                "Unit ID": unit_id,
                "Health Segment": u["Health Segment"],
                "Asset Category": u["Asset Category"],
                "Current Age": p.get("Current Age", np.nan),
                "Prior Historical Repair Spend": p.get("Historical Repair Spend", 0.0),
                "Recommended Replacement Year": np.nan,
                "Replacement Asset Age": np.nan,
                "Cumulative Repair % of Replacement Value": np.nan,
                "Cumulative Repair % of Depreciated Value": np.nan,
                "Economic Savings at Replacement": np.nan,
                "Decision Reason": "Continue maintenance",
                "Recommended Action": "Continue Maintenance",
                "Replacement Cost at Recommended Year": np.nan,
            })
        else:
            r = candidates.iloc[0]
            rows.append({
                "Unit ID": unit_id,
                "Health Segment": u["Health Segment"],
                "Asset Category": u["Asset Category"],
                "Current Age": p.get("Current Age", np.nan),
                "Prior Historical Repair Spend": p.get("Historical Repair Spend", 0.0),
                "Recommended Replacement Year": int(r["Candidate Replacement Year"]),
                "Replacement Asset Age": r["Replacement Asset Age"],
                "Cumulative Repair % of Replacement Value": r["Cumulative Repair Spend % of Replacement Value"],
                "Cumulative Repair % of Depreciated Value": r["Cumulative Repair Spend % of Depreciated Value"],
                "Economic Savings at Replacement": r["Economic Savings from Replacement"],
                "Decision Reason": r["Decision Reason"],
                "Recommended Action": f"Replace in {int(r['Candidate Replacement Year'])} with age {int(r['Replacement Asset Age'])} replacement",
                "Replacement Cost at Recommended Year": r["Inflated Replacement Value"],
            })
    return pd.DataFrame(rows)
