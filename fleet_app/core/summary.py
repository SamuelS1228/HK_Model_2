\
from __future__ import annotations

import pandas as pd
from fleet_app.core.assumptions import Assumptions


def build_summary(
    units: pd.DataFrame,
    unit_repair_profile: pd.DataFrame,
    unit_forecast: pd.DataFrame,
    current_scenario_forecast: pd.DataFrame,
    unit_decision_summary: pd.DataFrame,
    assumptions: Assumptions,
) -> tuple[dict, pd.DataFrame]:
    total_units = len(units)
    recommended = int(unit_decision_summary["Recommended Replacement Year"].notna().sum())
    replacement_pct = recommended / total_units if total_units else 0

    do_nothing = float(unit_forecast["Inflated Repair Cost"].sum())
    scenario_repair = float(current_scenario_forecast["Scenario Repair Cost"].sum())
    scenario_capex = float(current_scenario_forecast["Replacement Capex"].sum())
    scenario_total = scenario_repair + scenario_capex
    nominal_net_savings = do_nothing - scenario_total
    hist_repair = float(unit_repair_profile["Historical Repair Spend"].sum())

    annual_rows = []
    for year in assumptions.years:
        dn = float(unit_forecast.loc[unit_forecast["Forecast Year"].eq(year), "Inflated Repair Cost"].sum())
        sr = float(current_scenario_forecast.loc[current_scenario_forecast["Forecast Year"].eq(year), "Scenario Repair Cost"].sum())
        cap = float(current_scenario_forecast.loc[current_scenario_forecast["Forecast Year"].eq(year), "Replacement Capex"].sum())
        total = sr + cap
        discount_factor = 1 / ((1 + assumptions.discount_rate) ** (year - assumptions.start_year))
        annual_rows.append({
            "Year": year,
            "Do-Nothing Repair Cost": dn,
            "Scenario Repair Cost": sr,
            "Replacement Capex": cap,
            "Scenario Total Cost": total,
            "Nominal Savings vs Do-Nothing": dn - total,
            "Discount Factor": discount_factor,
            "PV Savings vs Do-Nothing": (dn - total) * discount_factor,
            "Do-Nothing Avg Fleet Age": float(unit_forecast.loc[unit_forecast["Forecast Year"].eq(year), "Current Asset Age"].mean()),
            "Scenario Avg Fleet Age": float(current_scenario_forecast.loc[current_scenario_forecast["Forecast Year"].eq(year), "Active Asset Age"].mean()),
        })

    annual_summary = pd.DataFrame(annual_rows)

    repl_age_text = "new replacement assets" if assumptions.replacement_asset_age == 0 else f"{assumptions.replacement_asset_age}-year-old replacement assets"
    assumption_explanation = (
        f"This scenario forecasts fleet repair and replacement costs from {assumptions.start_year} through {assumptions.end_year}. "
        f"Repair costs are estimated using the selected repair-cost basis '{assumptions.repair_cost_basis}' with annual repair inflation of {assumptions.repair_inflation:.0%}. "
        f"The scenario assumes recommended units are replaced with {repl_age_text}. Replacement costs are inflated at {assumptions.replacement_cost_inflation:.0%} per year and replacement economics use a {assumptions.discount_rate:.0%} discount rate. "
        f"Units are eligible for replacement once they reach at least {assumptions.min_replacement_age} years old. Replacement can be triggered by PV economic savings of at least ${assumptions.min_economic_savings:,.0f} or by cumulative repair spend reaching {assumptions.cumulative_repair_trigger:.0%} of replacement value."
    )

    output_explanation = (
        f"The model recommends replacing {recommended:,.0f} of {total_units:,.0f} units, or {replacement_pct:.0%} of the fleet. "
        f"Do-nothing repair cost totals ${do_nothing:,.0f}. The replacement scenario totals ${scenario_total:,.0f}, including ${scenario_repair:,.0f} of repair cost and ${scenario_capex:,.0f} of replacement capex. "
        f"Net impact versus do-nothing is ${nominal_net_savings:,.0f}. "
        f"By {assumptions.end_year}, average fleet age is {annual_summary.iloc[-1]['Scenario Avg Fleet Age']:.1f} years under the replacement scenario versus {annual_summary.iloc[-1]['Do-Nothing Avg Fleet Age']:.1f} years under do-nothing."
    )

    summary = {
        "total_units": total_units,
        "recommended_replacements": recommended,
        "replacement_pct": replacement_pct,
        "historical_repair_spend": hist_repair,
        "do_nothing_repair_cost": do_nothing,
        "scenario_repair_cost": scenario_repair,
        "scenario_replacement_capex": scenario_capex,
        "scenario_total_cost": scenario_total,
        "nominal_net_savings": nominal_net_savings,
        "pv_net_savings": float(annual_summary["PV Savings vs Do-Nothing"].sum()),
        "assumption_explanation": assumption_explanation,
        "output_explanation": output_explanation,
    }

    return summary, annual_summary
