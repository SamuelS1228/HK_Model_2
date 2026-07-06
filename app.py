\
from __future__ import annotations

from io import BytesIO
import streamlit as st
import pandas as pd
import plotly.express as px

from fleet_app.core.assumptions import Assumptions
from fleet_app.core.templates import TEMPLATE_SPECS, make_template_workbook, template_csv_bytes
from fleet_app.core.io import read_uploaded_table
from fleet_app.core.model import run_model
from fleet_app.core.optimizer import optimize_capex_plan
from fleet_app.core.export import export_model_to_excel
from fleet_app.core.validation import validate_inputs


st.set_page_config(page_title="Fleet Repair vs Replace Model", layout="wide")

st.title("Fleet Repair-vs-Replace Model")
st.caption("Upload fleet inputs, forecast do-nothing repair cost, evaluate replacement timing, and optimize replacements under annual capex budgets.")


with st.sidebar:
    st.header("Scenario Assumptions")

    start_year = st.number_input("Start Year", min_value=2000, max_value=2100, value=2026, step=1)
    end_year = st.number_input("End Year", min_value=int(start_year), max_value=2100, value=2031, step=1)

    repair_inflation = st.number_input("Annual Repair Inflation", min_value=0.0, max_value=1.0, value=0.05, step=0.01, format="%.2f")
    max_depreciation = st.number_input("Max Depreciation %", min_value=0.0, max_value=0.99, value=0.90, step=0.01, format="%.2f")
    replacement_cost_base_year = st.number_input("Replacement Cost Base Year", min_value=2000, max_value=2100, value=2026, step=1)
    replacement_cost_inflation = st.number_input("Replacement Cost Inflation", min_value=0.0, max_value=1.0, value=0.05, step=0.01, format="%.2f")
    discount_rate = st.number_input("Discount Rate", min_value=0.0, max_value=1.0, value=0.10, step=0.01, format="%.2f")

    st.divider()
    replacement_asset_age = st.number_input("Legacy Replacement Asset Age", min_value=0, max_value=21, value=7, step=1)
    replacement_age_options_text = st.text_input(
        "Open-Ended Solver Replacement Ages",
        value="0,3,5,7",
        help="Comma-separated replacement ages the solver should evaluate. Example: 0,3,5,7"
    )
    try:
        replacement_age_options = tuple(
            sorted(set(int(x.strip()) for x in replacement_age_options_text.split(",") if x.strip() != ""))
        )
    except Exception:
        replacement_age_options = (0, 3, 5, 7)
        st.warning("Could not parse replacement ages. Using 0,3,5,7.")
    min_replacement_age = st.number_input("Minimum Age Eligible for Replacement", min_value=0, max_value=100, value=10, step=1)
    cumulative_repair_trigger = st.number_input("Cumulative Repair % of Replacement Value Trigger", min_value=0.0, max_value=10.0, value=1.00, step=0.05, format="%.2f")
    min_economic_savings = st.number_input("Minimum Economic Savings to Replace ($)", min_value=-1_000_000.0, max_value=10_000_000.0, value=10_000.0, step=5_000.0)
    unknown_model_year_default_age = st.number_input("Unknown Model Year Default Age", min_value=0, max_value=100, value=21, step=1)

    st.divider()
    historical_start_year = st.number_input("Historical Repair Start Year", min_value=1900, max_value=2100, value=2024, step=1)
    historical_end_year = st.number_input("Historical Repair End Year", min_value=int(historical_start_year), max_value=2100, value=2025, step=1)
    historical_floor_min_age = st.number_input("Historical Repair Floor Min Age", min_value=0, max_value=100, value=10, step=1)

    repair_cost_basis = st.selectbox(
        "Repair Cost Basis",
        [
            "standardized_replacement_depreciated_value",
            "current_depreciated_value",
            "new_replacement_value",
        ],
        index=0,
        help=(
            "Recommended default: standardized_replacement_depreciated_value. "
            "This applies the age repair curve to a standardized replacement-value-based depreciated value."
        ),
    )

    use_cumulative_trigger = st.checkbox("Allow cumulative repair burden to trigger replacement", value=True)
    use_economic_trigger = st.checkbox("Allow economic trigger to trigger replacement", value=True)

    assumptions = Assumptions(
        start_year=int(start_year),
        end_year=int(end_year),
        repair_inflation=float(repair_inflation),
        max_depreciation=float(max_depreciation),
        replacement_cost_base_year=int(replacement_cost_base_year),
        replacement_cost_inflation=float(replacement_cost_inflation),
        discount_rate=float(discount_rate),
        replacement_asset_age=int(replacement_asset_age),
        replacement_age_options=replacement_age_options,
        min_replacement_age=int(min_replacement_age),
        cumulative_repair_trigger=float(cumulative_repair_trigger),
        min_economic_savings=float(min_economic_savings),
        unknown_model_year_default_age=int(unknown_model_year_default_age),
        historical_start_year=int(historical_start_year),
        historical_end_year=int(historical_end_year),
        historical_floor_min_age=int(historical_floor_min_age),
        repair_cost_basis=repair_cost_basis,
        use_cumulative_trigger=bool(use_cumulative_trigger),
        use_economic_trigger=bool(use_economic_trigger),
    )


tab_upload, tab_model, tab_optimizer, tab_trace = st.tabs(["1. Uploads & Templates", "2. Model Results", "3. Capex Optimizer", "4. Traceability"])

with tab_upload:
    st.subheader("Download Upload Templates")

    col1, col2 = st.columns([1, 1])
    with col1:
        st.download_button(
            "Download all templates as one Excel workbook",
            data=make_template_workbook(),
            file_name="fleet_model_upload_templates.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    with col2:
        st.caption("Individual CSV templates")
        for template_name in TEMPLATE_SPECS:
            st.download_button(
                f"Download {template_name}",
                data=template_csv_bytes(template_name),
                file_name=template_name,
                mime="text/csv",
                key=f"download_{template_name}",
            )

    st.divider()
    st.subheader("Upload Inputs")

    smoothed_rates_file = st.file_uploader("smoothed_repair_rates", type=["csv", "xlsx"], key="smoothed_rates")
    units_file = st.file_uploader("units", type=["csv", "xlsx"], key="units")
    replacement_costs_file = st.file_uploader("replacement_costs", type=["csv", "xlsx"], key="replacement_costs")
    repair_history_file = st.file_uploader("repair_history", type=["csv", "xlsx"], key="repair_history")
    health_score_file = st.file_uploader("health_score (optional)", type=["csv", "xlsx"], key="health_score")
    capex_budget_file = st.file_uploader("capex_budget (optional)", type=["csv", "xlsx"], key="capex_budget")

    run_clicked = st.button("Run Model", type="primary")

    if run_clicked:
        try:
            inputs = {
                "smoothed_rates": read_uploaded_table(smoothed_rates_file, required=True),
                "units": read_uploaded_table(units_file, required=True),
                "replacement_costs": read_uploaded_table(replacement_costs_file, required=True),
                "repair_history": read_uploaded_table(repair_history_file, required=True),
                "health_score": read_uploaded_table(health_score_file, required=False),
                "capex_budget": read_uploaded_table(capex_budget_file, required=False),
            }

            issues = validate_inputs(inputs)
            if issues:
                st.error("Input validation failed.")
                st.dataframe(pd.DataFrame({"Issue": issues}), use_container_width=True)
            else:
                model = run_model(inputs, assumptions)
                st.session_state["inputs"] = inputs
                st.session_state["model"] = model
                st.session_state["assumptions"] = assumptions
                st.success("Model run complete.")
        except Exception as exc:
            st.exception(exc)

if "model" not in st.session_state:
    with tab_model:
        st.info("Upload required inputs and click Run Model.")
    with tab_optimizer:
        st.info("Run the base model first.")
    with tab_trace:
        st.info("Run the base model first.")
else:
    model = st.session_state["model"]
    assumptions = st.session_state["assumptions"]
    inputs = st.session_state["inputs"]

    with tab_model:
        summary = model["summary"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Units", f"{summary['total_units']:,.0f}")
        c2.metric("Recommended Replacements", f"{summary['recommended_replacements']:,.0f}")
        c3.metric("% of Fleet", f"{summary['replacement_pct']:.0%}")
        c4.metric("Do-Nothing Repair Cost", f"${summary['do_nothing_repair_cost']:,.0f}")
        c5.metric("Scenario Net Savings", f"${summary['nominal_net_savings']:,.0f}")

        st.subheader("Scenario Explanation")
        st.write(summary["assumption_explanation"])
        st.write(summary["output_explanation"])

        annual = model["annual_summary"]
        st.subheader("Annual Scenario Comparison")
        st.dataframe(annual, use_container_width=True)

        fig = px.bar(
            annual,
            x="Year",
            y=["Do-Nothing Repair Cost", "Scenario Repair Cost", "Replacement Capex"],
            barmode="group",
            title="Annual Cost Comparison",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Open-Ended Best Move by Asset")
        st.caption("This table evaluates keep vs every replacement year and replacement-age option, then picks the lowest-PV-cost move for each asset.")
        st.dataframe(model["open_ended_best_moves"], use_container_width=True)

        st.subheader("Legacy Rule-Based Replacement Summary")
        st.caption("This keeps the original trigger-based decision engine for comparison.")
        st.dataframe(model["unit_decision_summary"], use_container_width=True)

        st.subheader("Replacement Priority")
        st.dataframe(model["replacement_priority"], use_container_width=True)

        export_bytes = export_model_to_excel(model, inputs, assumptions)
        st.download_button(
            "Download full traceability workbook",
            data=export_bytes,
            file_name="fleet_repair_replace_model_outputs.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    with tab_optimizer:
        st.subheader("Budget-Constrained Capex Optimizer")
        st.caption("Set annual capex budgets. The optimizer chooses the best open-ended action for each unit: keep or replace in a specific year with a specific replacement age.")

        budget_df = inputs.get("capex_budget")
        if budget_df is None or budget_df.empty:
            default_budget = pd.DataFrame({
                "Year": list(range(assumptions.start_year, assumptions.end_year + 1)),
                "Capex Budget": [0.0] * (assumptions.end_year - assumptions.start_year + 1),
            })
        else:
            default_budget = budget_df.copy()

        edited_budget = st.data_editor(default_budget, num_rows="dynamic", use_container_width=True)

        objective_mode = st.selectbox(
            "Optimization Objective",
            [
                "maximize_pv_savings",
                "maximize_health_score_then_pv_savings",
                "maximize_priority_score",
            ],
            help=(
                "maximize_pv_savings selects the open-ended portfolio with the highest PV savings versus keep. "
                "maximize_health_score_then_pv_savings prioritizes health score and uses PV savings as tie-breaker. "
                "maximize_priority_score uses the app's replacement priority score."
            ),
        )

        if st.button("Run Capex Optimizer", type="primary"):
            try:
                opt = optimize_capex_plan(model, edited_budget, objective_mode=objective_mode)
                st.session_state["optimized_plan"] = opt
                st.success("Optimization complete.")
            except Exception as exc:
                st.exception(exc)

        if "optimized_plan" in st.session_state:
            opt = st.session_state["optimized_plan"]
            st.subheader("Optimized Replacement Plan")
            st.dataframe(opt["optimized_plan"], use_container_width=True)

            st.subheader("Optimized Annual Summary")
            st.dataframe(opt["optimized_annual_summary"], use_container_width=True)

            model_with_opt = dict(model)
            model_with_opt.update(opt)
            export_bytes = export_model_to_excel(model_with_opt, inputs, assumptions)
            st.download_button(
                "Download outputs with optimized plan",
                data=export_bytes,
                file_name="fleet_repair_replace_model_outputs_with_optimizer.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

    with tab_trace:
        st.subheader("Calculation Traceability")

        trace_tabs = [
            "clean_data",
            "model_grid",
            "filled_grid",
            "smoothed_grid",
            "replacement_costs_expanded",
            "unit_repair_profile",
            "unit_forecast",
            "decision_engine",
            "current_scenario_forecast",
        ]
        selected = st.selectbox("Select calculation table", trace_tabs)
        df = model[selected]

        unit_options = []
        if "Unit ID" in df.columns:
            unit_options = ["All"] + sorted(df["Unit ID"].dropna().astype(str).unique().tolist())

        if unit_options:
            unit_filter = st.selectbox("Filter Unit ID", unit_options)
            if unit_filter != "All":
                df = df[df["Unit ID"].astype(str) == unit_filter]

        st.dataframe(df, use_container_width=True)

        st.subheader("Trace Dictionary")
        st.dataframe(model["trace_dictionary"], use_container_width=True)
