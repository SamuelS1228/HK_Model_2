\
from __future__ import annotations

import numpy as np
import pandas as pd

from fleet_app.core.assumptions import Assumptions
from fleet_app.core.forecast import calculate_repair_base
from fleet_app.core.repair_curves import lookup_repair_rate


def _pv_factor(year: int, assumptions: Assumptions) -> float:
    return 1 / ((1 + assumptions.discount_rate) ** (year - assumptions.start_year))


def _replacement_capex(
    asset_category: str,
    replacement_age: int,
    replacement_year: int,
    replacement_expanded: pd.DataFrame,
    assumptions: Assumptions,
) -> tuple[float, float]:
    key = f"{asset_category}|{replacement_age}"
    row = replacement_expanded[replacement_expanded["Key"].eq(key)]
    base_age_adjusted_value = float(row.iloc[0]["Age-Adjusted Replacement Value"]) if not row.empty else 0.0
    nominal_capex = base_age_adjusted_value * (
        (1 + assumptions.replacement_cost_inflation)
        ** (replacement_year - assumptions.replacement_cost_base_year)
    )
    pv_capex = nominal_capex * _pv_factor(replacement_year, assumptions)
    return nominal_capex, pv_capex


def _replacement_repair_stream(
    health_segment: str,
    asset_category: str,
    replacement_start_age: int,
    replacement_year: int,
    replacement_dep_rate: float,
    smoothed_grid: pd.DataFrame,
    replacement_expanded: pd.DataFrame,
    assumptions: Assumptions,
) -> tuple[float, float, str]:
    """
    Returns nominal repair total, PV repair total, and a compact trace string for the
    post-replacement repair stream from replacement_year through end_year.
    """
    nominal_total = 0.0
    pv_total = 0.0
    trace_parts: list[str] = []

    for year in assumptions.years:
        if year < replacement_year:
            continue

        active_replacement_age = replacement_start_age + (year - replacement_year)
        age_bucket = min(active_replacement_age, 21)
        age_label = "21+" if age_bucket >= 21 else age_bucket

        repair_pct = lookup_repair_rate(smoothed_grid, health_segment, age_label)

        # For the recommended basis, this becomes:
        # new replacement value * standard depreciation factor at active replacement age.
        _, standard_dep_factor, repair_base = calculate_repair_base(
            asset_category=asset_category,
            asset_age=active_replacement_age,
            dep_rate=replacement_dep_rate,
            current_depreciated_value=0.0,
            replacement_expanded=replacement_expanded,
            assumptions=assumptions,
        )

        repair_inflation_factor = (1 + assumptions.repair_inflation) ** (year - assumptions.start_year)
        nominal_repair = repair_base * repair_pct * repair_inflation_factor
        pv_repair = nominal_repair * _pv_factor(year, assumptions)

        nominal_total += nominal_repair
        pv_total += pv_repair

        trace_parts.append(
            f"{year}: repl_age={active_replacement_age}, base={repair_base:,.0f}, "
            f"std_dep_factor={standard_dep_factor:.2%}, rate={repair_pct:.2%}, "
            f"nominal_repair={nominal_repair:,.0f}, pv_repair={pv_repair:,.0f}"
        )

    return nominal_total, pv_total, " | ".join(trace_parts)


def build_open_ended_options(
    units: pd.DataFrame,
    unit_forecast: pd.DataFrame,
    unit_repair_profile: pd.DataFrame,
    smoothed_grid: pd.DataFrame,
    replacement_expanded: pd.DataFrame,
    replacement_base: pd.DataFrame,
    health_score: pd.DataFrame | None,
    assumptions: Assumptions,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build a true option set for every asset.

    For every Unit ID, the solver creates:
      1. A KEEP option.
      2. Every feasible replace-year x replacement-age option.

    The best move by asset is the allowed option with the lowest total PV cost.
    Keep is always available with zero capex.
    """
    uf = unit_forecast.copy()
    uf["PV Do-Nothing Repair Cost"] = uf["Inflated Repair Cost"] * uf["Forecast Year"].map(
        lambda y: _pv_factor(int(y), assumptions)
    )

    keep_pv_by_unit = uf.groupby("Unit ID")["PV Do-Nothing Repair Cost"].sum().to_dict()

    # PV repair before replacement year.
    pre_repair_pv_lookup: dict[tuple[str, int], float] = {}
    for unit_id, g in uf.groupby("Unit ID"):
        for year in assumptions.years:
            pre_repair_pv_lookup[(str(unit_id), year)] = float(
                g.loc[g["Forecast Year"] < year, "PV Do-Nothing Repair Cost"].sum()
            )

    profile_map = unit_repair_profile.set_index("Unit ID").to_dict(orient="index")
    repl_dep_rate_map = replacement_base.set_index("Asset Category")["Depreciation Rate"].to_dict()

    health_map: dict[str, float] = {}
    if health_score is not None and not health_score.empty and "Unit ID" in health_score.columns:
        hs = health_score.copy()
        hs["Unit ID"] = hs["Unit ID"].astype(str).str.strip()
        if "Health Score" in hs.columns:
            score_col = "Health Score"
        elif len(hs.columns) >= 21:
            score_col = hs.columns[20]
        else:
            score_col = None
        if score_col:
            health_map = pd.to_numeric(hs[score_col], errors="coerce").groupby(hs["Unit ID"]).last().to_dict()

    rows: list[dict] = []

    for _, unit in units.iterrows():
        unit_id = str(unit["Unit ID"])
        health_segment = str(unit["Health Segment"])
        asset_category = str(unit["Asset Category"])
        model_year = unit["Model Year"]
        keep_pv_cost = float(keep_pv_by_unit.get(unit_id, 0.0))
        health_score_value = health_map.get(unit_id, np.nan)
        replacement_dep_rate = float(repl_dep_rate_map.get(asset_category, unit.get("Depreciation Rate", 0.0) or 0.0))

        current_age = profile_map.get(unit_id, {}).get("Current Age", np.nan)
        historical_spend = profile_map.get(unit_id, {}).get("Historical Repair Spend", 0.0)
        repair_pct_repl = profile_map.get(unit_id, {}).get("Repair Spend % of Replacement Value", 0.0)
        repair_pct_depr = profile_map.get(unit_id, {}).get("Repair Spend % of Depreciated Value", 0.0)

        # KEEP option.
        rows.append({
            "Unit ID": unit_id,
            "Health Segment": health_segment,
            "Asset Category": asset_category,
            "Current Age": current_age,
            "Action Type": "Keep",
            "Action Label": "Keep / continue maintenance",
            "Replacement Year": np.nan,
            "Replacement Asset Age": np.nan,
            "Allowed Option?": True,
            "Allowed Reason": "Keep option is always available",
            "Nominal Capex": 0.0,
            "PV Capex": 0.0,
            "PV Pre-Replacement Repair Cost": 0.0,
            "PV Post-Replacement Repair Cost": keep_pv_cost,
            "Total PV Cost": keep_pv_cost,
            "Keep PV Cost": keep_pv_cost,
            "PV Savings vs Keep": 0.0,
            "Nominal Post-Replacement Repair Cost": float(uf.loc[uf["Unit ID"].eq(unit_id), "Inflated Repair Cost"].sum()),
            "Health Score": health_score_value,
            "Prior Historical Repair Spend": historical_spend,
            "Repair Spend % of Replacement Value": repair_pct_repl,
            "Repair Spend % of Depreciated Value": repair_pct_depr,
            "Trace Formula": "Keep PV Cost = sum(do-nothing inflated repair cost / discount factor)",
            "Repair Stream Trace": "",
        })

        for replacement_year in assumptions.years:
            if pd.notna(model_year):
                original_asset_age_at_replacement = max(0, int(replacement_year - model_year))
            else:
                original_asset_age_at_replacement = assumptions.unknown_model_year_default_age + (
                    replacement_year - assumptions.start_year
                )

            meets_min_age = original_asset_age_at_replacement >= assumptions.min_replacement_age

            for replacement_age in assumptions.replacement_age_options:
                replacement_age = int(replacement_age)
                nominal_capex, pv_capex = _replacement_capex(
                    asset_category=asset_category,
                    replacement_age=replacement_age,
                    replacement_year=replacement_year,
                    replacement_expanded=replacement_expanded,
                    assumptions=assumptions,
                )

                pre_pv = pre_repair_pv_lookup.get((unit_id, replacement_year), 0.0)

                nominal_post_repair, pv_post_repair, repair_trace = _replacement_repair_stream(
                    health_segment=health_segment,
                    asset_category=asset_category,
                    replacement_start_age=replacement_age,
                    replacement_year=replacement_year,
                    replacement_dep_rate=replacement_dep_rate,
                    smoothed_grid=smoothed_grid,
                    replacement_expanded=replacement_expanded,
                    assumptions=assumptions,
                )

                total_pv_cost = pre_pv + pv_capex + pv_post_repair
                pv_savings = keep_pv_cost - total_pv_cost

                allowed = bool(meets_min_age)
                allowed_reason = (
                    "Allowed: original asset meets minimum replacement age"
                    if allowed
                    else "Blocked: original asset below minimum replacement age in replacement year"
                )

                rows.append({
                    "Unit ID": unit_id,
                    "Health Segment": health_segment,
                    "Asset Category": asset_category,
                    "Current Age": current_age,
                    "Action Type": "Replace",
                    "Action Label": f"Replace in {replacement_year} with age {replacement_age} asset",
                    "Replacement Year": replacement_year,
                    "Replacement Asset Age": replacement_age,
                    "Original Asset Age at Replacement": original_asset_age_at_replacement,
                    "Allowed Option?": allowed,
                    "Allowed Reason": allowed_reason,
                    "Nominal Capex": nominal_capex,
                    "PV Capex": pv_capex,
                    "PV Pre-Replacement Repair Cost": pre_pv,
                    "PV Post-Replacement Repair Cost": pv_post_repair,
                    "Total PV Cost": total_pv_cost,
                    "Keep PV Cost": keep_pv_cost,
                    "PV Savings vs Keep": pv_savings,
                    "Nominal Post-Replacement Repair Cost": nominal_post_repair,
                    "Health Score": health_score_value,
                    "Prior Historical Repair Spend": historical_spend,
                    "Repair Spend % of Replacement Value": repair_pct_repl,
                    "Repair Spend % of Depreciated Value": repair_pct_depr,
                    "Trace Formula": (
                        "Replacement Option Total PV Cost = "
                        "PV pre-replacement do-nothing repair + PV replacement capex + "
                        "PV post-replacement repair stream"
                    ),
                    "Repair Stream Trace": repair_trace,
                })

    options = pd.DataFrame(rows)

    # Best economic move per unit: lowest allowed Total PV Cost. Keep wins if replacement does not beat it.
    allowed_options = options[options["Allowed Option?"].eq(True)].copy()
    allowed_options["Economic Rank"] = allowed_options.groupby("Unit ID")["Total PV Cost"].rank(method="first", ascending=True)
    best = allowed_options[allowed_options["Economic Rank"].eq(1)].copy()
    best["Best Move"] = best["Action Label"]
    best["Replacement Recommended Economically?"] = best["Action Type"].eq("Replace") & (best["PV Savings vs Keep"] > 0)

    # Add next-best replacement even when keep is best.
    repl_only = allowed_options[allowed_options["Action Type"].eq("Replace")].copy()
    if not repl_only.empty:
        repl_only["Replacement Option Rank"] = repl_only.groupby("Unit ID")["Total PV Cost"].rank(method="first", ascending=True)
        best_repl = repl_only[repl_only["Replacement Option Rank"].eq(1)][
            ["Unit ID", "Action Label", "PV Savings vs Keep", "Total PV Cost", "Nominal Capex"]
        ].rename(columns={
            "Action Label": "Best Replacement Option",
            "PV Savings vs Keep": "Best Replacement PV Savings vs Keep",
            "Total PV Cost": "Best Replacement Total PV Cost",
            "Nominal Capex": "Best Replacement Nominal Capex",
        })
        best = best.merge(best_repl, on="Unit ID", how="left")

    best = best.sort_values(["Replacement Recommended Economically?", "PV Savings vs Keep"], ascending=[False, False])

    preferred_cols = [
        "Unit ID",
        "Health Segment",
        "Asset Category",
        "Current Age",
        "Best Move",
        "Action Type",
        "Replacement Year",
        "Replacement Asset Age",
        "Replacement Recommended Economically?",
        "PV Savings vs Keep",
        "Total PV Cost",
        "Keep PV Cost",
        "Nominal Capex",
        "Health Score",
        "Best Replacement Option",
        "Best Replacement PV Savings vs Keep",
        "Best Replacement Nominal Capex",
        "Prior Historical Repair Spend",
        "Repair Spend % of Replacement Value",
        "Repair Spend % of Depreciated Value",
        "Allowed Reason",
        "Trace Formula",
    ]
    best = best[[c for c in preferred_cols if c in best.columns]]

    return options, best
