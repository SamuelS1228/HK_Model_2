\
from __future__ import annotations

from io import BytesIO
import pandas as pd


AGE_COLUMNS = [str(i) for i in range(0, 21)] + ["21+"]

TEMPLATE_SPECS: dict[str, list[str]] = {
    "smoothed_repair_rates_template.csv": ["Health Segment", *AGE_COLUMNS],
    "units_template.csv": [
        "Unit ID",
        "Model Year",
        "2026 Depreciated Value",
        "Depreciation Rate",
        "Health Segment",
        "Asset Category",
    ],
    "replacement_costs_template.csv": [
        "Asset Category",
        "Estimated Replacement Value",
        "Depreciation Rate",
    ],
    "repair_history_template.csv": [
        "Unit ID",
        "Repair Year",
        "Repair Amount",
        "Notes",
    ],
    "health_score_template.csv": [
        "Unit ID",
        "Health Score",
    ],
    "capex_budget_template.csv": [
        "Year",
        "Capex Budget",
    ],
}


EXAMPLE_ROWS: dict[str, list[list[object]]] = {
    "smoothed_repair_rates_template.csv": [
        ["Service / Light Fleet", "4.20%", "2.38%", "1.74%", "2.00%", "2.50%", "3.00%", "3.50%", "4.00%", "4.50%", "5.00%", "5.50%", "6.00%", "6.50%", "7.00%", "7.50%", "8.00%", "8.50%", "9.00%", "9.50%", "10.00%", "10.50%", "11.00%"],
        ["Cleaning and Servicing Fleet", "0.81%", "3.43%", "6.38%", "7.00%", "8.00%", "9.00%", "10.00%", "11.00%", "12.00%", "13.00%", "14.00%", "15.00%", "16.00%", "17.00%", "18.00%", "19.00%", "20.00%", "21.00%", "22.00%", "23.00%", "24.00%", "25.00%"],
        ["Inspection/Specialty", "0.41%", "0.19%", "6.98%", "7.50%", "8.00%", "8.50%", "9.00%", "9.50%", "10.00%", "10.50%", "11.00%", "11.50%", "12.00%", "12.50%", "13.00%", "13.50%", "14.00%", "14.50%", "15.00%", "15.50%", "16.00%", "16.50%"],
        ["Trailers", "11.47%", "11.14%", "12.79%", "13.00%", "13.50%", "14.00%", "14.50%", "15.00%", "15.50%", "16.00%", "16.50%", "17.00%", "17.50%", "18.00%", "18.50%", "19.00%", "19.50%", "20.00%", "20.50%", "21.00%", "21.50%", "22.00%"],
    ],
    "units_template.csv": [
        ["705", 2016, 65000, "15%", "Service / Light Fleet", "Utility Trucks"],
        ["122", 2013, 180000, "12%", "Power Units", "Semi Tractors"],
    ],
    "replacement_costs_template.csv": [
        ["Utility Trucks", 65000, "15%"],
        ["Semi Tractors", 250000, "12%"],
    ],
    "repair_history_template.csv": [
        ["705", 2024, 12500, ""],
        ["705", 2025, 18000, ""],
        ["122", 2025, 22000, ""],
    ],
    "health_score_template.csv": [
        ["705", 92],
        ["122", 78],
    ],
    "capex_budget_template.csv": [
        [2026, 1500000],
        [2027, 1000000],
    ],
}


def template_dataframe(template_name: str) -> pd.DataFrame:
    cols = TEMPLATE_SPECS[template_name]
    rows = EXAMPLE_ROWS.get(template_name, [])
    return pd.DataFrame(rows, columns=cols)


def template_csv_bytes(template_name: str) -> bytes:
    return template_dataframe(template_name).to_csv(index=False).encode("utf-8")


def make_template_workbook() -> bytes:
    bio = BytesIO()
    with pd.ExcelWriter(bio, engine="xlsxwriter") as writer:
        for name in TEMPLATE_SPECS:
            sheet = name.replace("_template.csv", "")[:31]
            df = template_dataframe(name)
            df.to_excel(writer, sheet_name=sheet, index=False)
            worksheet = writer.sheets[sheet]
            for idx, col in enumerate(df.columns):
                width = min(max(len(str(col)) + 4, 14), 34)
                worksheet.set_column(idx, idx, width)
            worksheet.freeze_panes(1, 0)
    return bio.getvalue()
