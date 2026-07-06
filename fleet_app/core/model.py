\
from __future__ import annotations

import pandas as pd

from fleet_app.core.assumptions import Assumptions
from fleet_app.core.repair_curves import load_smoothed_repair_rates
from fleet_app.core.replacement_costs import build_replacement_costs
from fleet_app.core.forecast import prepare_units, build_unit_repair_profile, build_unit_forecast
from fleet_app.core.decision_engine import build_decision_engine, build_unit_decision_summary
from fleet_app.core.scenario import build_current_scenario_forecast
from fleet_app.core.priority import build_replacement_priority
from fleet_app.core.summary import build_summary
from fleet_app.core.open_solver import build_open_ended_options


def run_model(inputs: dict[str, pd.DataFrame | None], assumptions: Assumptions) -> dict[str, object]:
    repair_curves = load_smoothed_repair_rates(inputs["smoothed_rates"])
    units = prepare_units(inputs["units"])
    replacement_base, replacement_expanded = build_replacement_costs(inputs["replacement_costs"], assumptions)

    unit_repair_profile = build_unit_repair_profile(
        units=units,
        repair_history=inputs["repair_history"],
        replacement_expanded=replacement_expanded,
        assumptions=assumptions,
    )

    unit_forecast = build_unit_forecast(
        units=units,
        unit_repair_profile=unit_repair_profile,
        smoothed_grid=repair_curves["smoothed_grid"],
        replacement_expanded=replacement_expanded,
        assumptions=assumptions,
    )

    decision_engine = build_decision_engine(
        units=units,
        unit_repair_profile=unit_repair_profile,
        unit_forecast=unit_forecast,
        smoothed_grid=repair_curves["smoothed_grid"],
        replacement_expanded=replacement_expanded,
        replacement_base=replacement_base,
        assumptions=assumptions,
    )

    unit_decision_summary = build_unit_decision_summary(decision_engine, units, unit_repair_profile)

    current_scenario_forecast = build_current_scenario_forecast(
        unit_forecast=unit_forecast,
        unit_decision_summary=unit_decision_summary,
        units=units,
        smoothed_grid=repair_curves["smoothed_grid"],
        replacement_expanded=replacement_expanded,
        replacement_base=replacement_base,
        assumptions=assumptions,
    )

    replacement_priority = build_replacement_priority(unit_decision_summary, inputs.get("health_score"))

    open_ended_options, open_ended_best_moves = build_open_ended_options(
        units=units,
        unit_forecast=unit_forecast,
        unit_repair_profile=unit_repair_profile,
        smoothed_grid=repair_curves["smoothed_grid"],
        replacement_expanded=replacement_expanded,
        replacement_base=replacement_base,
        health_score=inputs.get("health_score"),
        assumptions=assumptions,
    )


    summary, annual_summary = build_summary(
        units=units,
        unit_repair_profile=unit_repair_profile,
        unit_forecast=unit_forecast,
        current_scenario_forecast=current_scenario_forecast,
        unit_decision_summary=unit_decision_summary,
        assumptions=assumptions,
    )

    trace_dictionary = pd.DataFrame([
        ["clean_data", "Cleaned raw data dump, excluding blank ages and Exclude rows."],
        ["model_grid", "Observed median repair rates by health segment and age."],
        ["filled_grid", "Age curve with missing ages interpolated/extrapolated."],
        ["smoothed_grid", "Final smoothed repair-rate curve."],
        ["unit_forecast", "Do-nothing forecast by Unit ID and Forecast Year."],
        ["decision_engine", "One row per unit-candidate-year replacement test."],
        ["current_scenario_forecast", "Scenario forecast after applying recommended replacements."],
        ["replacement_priority", "Ranked recommended replacement list, using health score when provided."],
        ["open_ended_options", "Full keep/replace action set by unit, year, and replacement age."],
        ["open_ended_best_moves", "Lowest-PV-cost allowed action for each unit."],
    ], columns=["Table", "Description"])

    return {
        **repair_curves,
        "units": units,
        "replacement_costs_base": replacement_base,
        "replacement_costs_expanded": replacement_expanded,
        "unit_repair_profile": unit_repair_profile,
        "unit_forecast": unit_forecast,
        "decision_engine": decision_engine,
        "unit_decision_summary": unit_decision_summary,
        "current_scenario_forecast": current_scenario_forecast,
        "replacement_priority": replacement_priority,
        "open_ended_options": open_ended_options,
        "open_ended_best_moves": open_ended_best_moves,
        "summary": summary,
        "annual_summary": annual_summary,
        "trace_dictionary": trace_dictionary,
    }
