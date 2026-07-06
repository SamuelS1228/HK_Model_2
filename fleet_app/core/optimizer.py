\
from __future__ import annotations

import pandas as pd
import numpy as np

try:
    import pulp
except Exception:  # pragma: no cover
    pulp = None


def _objective_value(row: pd.Series, objective_mode: str) -> float:
    pv = float(row.get("PV Savings vs Keep", row.get("Economic Savings from Replacement", 0.0)) or 0.0)
    health_score = float(row.get("Health Score", 0.0) or 0.0)
    repair_burden = float(row.get("Repair Spend % of Replacement Value", row.get("Cumulative Repair Spend % of Replacement Value", 0.0)) or 0.0)

    if objective_mode == "maximize_health_score_then_pv_savings":
        # Large health weight creates a health-first plan. PV still breaks ties.
        return health_score * 1_000_000 + pv
    if objective_mode == "maximize_priority_score":
        return health_score * 500_000 + repair_burden * 250_000 + pv
    return pv


def _prepare_budget(budget_df: pd.DataFrame) -> pd.DataFrame:
    budgets = budget_df.copy()
    budgets["Year"] = pd.to_numeric(budgets["Year"], errors="coerce").astype("Int64")
    budgets["Capex Budget"] = pd.to_numeric(budgets["Capex Budget"], errors="coerce").fillna(0.0)
    budgets = budgets.dropna(subset=["Year"])
    budgets["Year"] = budgets["Year"].astype(int)
    return budgets


def optimize_open_ended_plan(
    open_ended_options: pd.DataFrame,
    budget_df: pd.DataFrame,
    objective_mode: str = "maximize_pv_savings",
    allow_negative_value_replacements: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Portfolio optimizer over the true open-ended action set.

    Decision:
        Choose exactly one action per unit: keep or one replacement option.

    Constraints:
        Annual nominal capex <= uploaded capex budget.

    Objective:
        Maximize selected option value. Default is PV Savings vs Keep.
    """
    budgets = _prepare_budget(budget_df)
    budget_map = dict(zip(budgets["Year"], budgets["Capex Budget"]))

    options = open_ended_options.copy()
    options = options[options["Allowed Option?"].eq(True)].copy()

    # Keep options are always allowed. Replacement options must fall in a budget year.
    is_keep = options["Action Type"].eq("Keep")
    is_repl_in_budget_year = options["Action Type"].eq("Replace") & options["Replacement Year"].isin(budget_map.keys())
    options = options[is_keep | is_repl_in_budget_year].copy()

    options["Objective Value"] = options.apply(lambda r: _objective_value(r, objective_mode), axis=1)

    if not allow_negative_value_replacements:
        # Keep options stay at zero value. Replacement options with negative value are kept in the option set
        # only if the solver needs them, but their objective will make them unattractive.
        options.loc[(options["Action Type"].eq("Replace")) & (options["Objective Value"] < 0), "Objective Value"] = -1e9

    if options.empty:
        annual = budgets.copy()
        annual["Selected Capex"] = 0.0
        annual["Selected Count"] = 0
        annual["Budget Remaining"] = annual["Capex Budget"]
        return {"optimized_plan": pd.DataFrame(), "optimized_annual_summary": annual}

    if pulp is None:
        # Greedy fallback. Not globally optimal, but keeps the app usable if PuLP is unavailable.
        selected_rows = []
        remaining = budget_map.copy()
        for unit_id, group in options.groupby("Unit ID"):
            group = group.sort_values("Objective Value", ascending=False)
            chosen = None
            for _, row in group.iterrows():
                if row["Action Type"] == "Keep":
                    chosen = row
                    break
                year = int(row["Replacement Year"])
                capex = float(row["Nominal Capex"])
                if capex <= remaining.get(year, 0.0):
                    chosen = row
                    remaining[year] -= capex
                    break
            if chosen is not None:
                selected_rows.append(chosen)
        selected = pd.DataFrame(selected_rows)
    else:
        prob = pulp.LpProblem("open_ended_fleet_replacement_optimizer", pulp.LpMaximize)
        x = {idx: pulp.LpVariable(f"x_{idx}", lowBound=0, upBound=1, cat="Binary") for idx in options.index}

        prob += pulp.lpSum(x[idx] * float(options.loc[idx, "Objective Value"]) for idx in options.index)

        # Exactly one action per unit: keep or replace option.
        for unit_id, group in options.groupby("Unit ID"):
            prob += pulp.lpSum(x[idx] for idx in group.index) == 1

        # Annual capex constraints.
        for year, budget in budget_map.items():
            group = options[(options["Action Type"].eq("Replace")) & (options["Replacement Year"].eq(year))]
            prob += pulp.lpSum(x[idx] * float(options.loc[idx, "Nominal Capex"]) for idx in group.index) <= float(budget)

        prob.solve(pulp.PULP_CBC_CMD(msg=False))

        selected_idx = [idx for idx, var in x.items() if var.value() is not None and var.value() > 0.5]
        selected = options.loc[selected_idx].copy()

    selected = selected.sort_values(["Action Type", "PV Savings vs Keep"], ascending=[False, False]).reset_index(drop=True)
    optimized_plan = selected[selected["Action Type"].eq("Replace")].copy()

    if optimized_plan.empty:
        annual = budgets.copy()
        annual["Selected Capex"] = 0.0
        annual["Selected Count"] = 0
        annual["PV Savings vs Keep"] = 0.0
        annual["Objective Value"] = 0.0
        annual["Budget Remaining"] = annual["Capex Budget"]
    else:
        annual_selected = optimized_plan.groupby("Replacement Year").agg(
            Selected_Capex=("Nominal Capex", "sum"),
            Selected_Count=("Unit ID", "count"),
            PV_Savings_vs_Keep=("PV Savings vs Keep", "sum"),
            Objective_Value=("Objective Value", "sum"),
        ).reset_index().rename(columns={
            "Replacement Year": "Year",
            "Selected_Capex": "Selected Capex",
            "Selected_Count": "Selected Count",
            "PV_Savings_vs_Keep": "PV Savings vs Keep",
            "Objective_Value": "Objective Value",
        })

        annual = budgets.merge(annual_selected, on="Year", how="left").fillna(0)
        annual["Budget Remaining"] = annual["Capex Budget"] - annual["Selected Capex"]

    return {
        "optimized_plan": optimized_plan,
        "optimized_selected_actions_all_units": selected,
        "optimized_annual_summary": annual,
    }


# Backward-compatible wrapper. If the model includes open_ended_options, use the open-ended optimizer.
def optimize_capex_plan(model: dict, budget_df: pd.DataFrame, objective_mode: str = "maximize_pv_savings") -> dict[str, pd.DataFrame]:
    if "open_ended_options" in model:
        return optimize_open_ended_plan(model["open_ended_options"], budget_df, objective_mode=objective_mode)

    raise ValueError("Model does not include open_ended_options. Re-run the model with the updated open-ended solver.")
