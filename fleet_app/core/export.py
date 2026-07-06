\
from __future__ import annotations

from io import BytesIO
import json
import pandas as pd

from fleet_app.core.assumptions import Assumptions


SHEET_ORDER = [
    "summary",
    "annual_summary",
    "units",
    "clean_data",
    "model_grid",
    "filled_grid",
    "smoothed_grid",
    "replacement_costs_base",
    "replacement_costs_expanded",
    "unit_repair_profile",
    "unit_forecast",
    "decision_engine",
    "unit_decision_summary",
    "current_scenario_forecast",
    "replacement_priority",
    "open_ended_best_moves",
    "open_ended_options",
    "optimized_plan",
    "optimized_selected_actions_all_units",
    "optimized_annual_summary",
    "trace_dictionary",
]


def _safe_sheet_name(name: str) -> str:
    return name[:31].replace("/", "_").replace("\\", "_").replace("*", "_").replace("?", "_")


def export_model_to_excel(model: dict, inputs: dict, assumptions: Assumptions) -> bytes:
    bio = BytesIO()
    with pd.ExcelWriter(bio, engine="xlsxwriter") as writer:
        summary_dict = model["summary"]
        summary_df = pd.DataFrame(list(summary_dict.items()), columns=["Metric", "Value"])
        assumptions_df = pd.DataFrame([assumptions.__dict__]).T.reset_index()
        assumptions_df.columns = ["Assumption", "Value"]

        summary_df.to_excel(writer, sheet_name="summary", index=False, startrow=0)
        assumptions_df.to_excel(writer, sheet_name="summary", index=False, startrow=len(summary_df) + 3)

        for key in SHEET_ORDER:
            if key == "summary":
                continue
            obj = model.get(key)
            if isinstance(obj, pd.DataFrame):
                obj.to_excel(writer, sheet_name=_safe_sheet_name(key), index=False)

        # Include raw inputs for traceability.
        for key, df in inputs.items():
            if isinstance(df, pd.DataFrame) and not df.empty:
                df.to_excel(writer, sheet_name=_safe_sheet_name(f"input_{key}"), index=False)

        workbook = writer.book
        header_fmt = workbook.add_format({"bold": True, "bg_color": "#1F4E78", "font_color": "#FFFFFF", "border": 1})
        money_fmt = workbook.add_format({"num_format": '$#,##0;[Red]($#,##0);-'})
        pct_fmt = workbook.add_format({"num_format": '0.0%'})
        num_fmt = workbook.add_format({"num_format": '#,##0;[Red](#,##0);-'})

        for sheet_name, worksheet in writer.sheets.items():
            worksheet.freeze_panes(1, 0)
            worksheet.set_row(0, None, header_fmt)
            worksheet.set_column(0, 0, 18)
            worksheet.set_column(1, 20, 16)
            # Light formatting based on header text
            try:
                df = None
                for key in SHEET_ORDER:
                    if _safe_sheet_name(key) == sheet_name and isinstance(model.get(key), pd.DataFrame):
                        df = model[key]
                        break
                if df is not None:
                    for idx, col in enumerate(df.columns):
                        col_str = str(col).lower()
                        if "cost" in col_str or "capex" in col_str or "savings" in col_str or "value" in col_str or "spend" in col_str:
                            worksheet.set_column(idx, idx, 16, money_fmt)
                        elif "%" in str(col) or "rate" in col_str or "factor" in col_str:
                            worksheet.set_column(idx, idx, 14, pct_fmt)
                        elif "year" in col_str or "age" in col_str or "count" in col_str:
                            worksheet.set_column(idx, idx, 12, num_fmt)
            except Exception:
                pass

    return bio.getvalue()
