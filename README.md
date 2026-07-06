# Fleet Repair-vs-Replace Streamlit App

This repo converts the Excel fleet repair-vs-replace model into a Streamlit app.

## What the app does

1. Uploads fleet input files using downloadable templates.
2. Uses an uploaded hard-coded smoothed repair-rate grid.
3. Forecasts do-nothing repair costs by unit and year.
4. Evaluates replacement economics by unit and candidate year.
5. Creates a recommended replacement scenario.
6. Lets the user set annual capex budgets and runs a budget-constrained optimizer.
7. Exports a full traceability workbook with every intermediate table.

## Run locally

```bash
cd fleet_replacement_streamlit_repo
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Mac/Linux
pip install -r requirements.txt
streamlit run app.py
```

## Required input files

Templates are available in the Streamlit app and in `/templates`.

- `smoothed_repair_rates_template.csv`
- `units_template.csv`
- `replacement_costs_template.csv`
- `repair_history_template.csv`
- `health_score_template.csv`
- `capex_budget_template.csv`

## Main modeling logic

### Repair forecast

The recommended default repair-cost basis is:

```text
Repair Cost =
New Replacement Value
× Standard Depreciation Factor at Current Age
× Smoothed Repair Rate
× Repair Inflation
```

This avoids using messy current-book-value/depreciated-value fields as the only basis for future repairs.

### Replacement decision

A unit can be recommended for replacement if:

```text
Asset Age >= Minimum Eligible Replacement Age
AND
(
  PV Economic Savings >= Minimum Economic Savings
  OR
  Cumulative Repair Spend % of Replacement Value >= Repair Burden Trigger
)
```

### Budget optimizer

The optimizer chooses one replacement year per eligible unit, subject to annual capex budgets. The default objective maximizes PV economic value, with optional adders for repair burden and health score.

## Traceability

The export workbook includes calculation audit columns and trace tabs:

- `clean_data`
- `model_grid`
- `filled_grid`
- `smoothed_grid`
- `replacement_costs_expanded`
- `unit_repair_profile`
- `unit_forecast`
- `decision_engine`
- `unit_decision_summary`
- `current_scenario_forecast`
- `replacement_priority`
- `optimized_plan`
- `summary`
- `trace_dictionary`

Each calculation table includes the source fields used in core formulas so outputs can be validated row-by-row.


## Smoothed repair-rate upload

The app no longer requires the raw `data_dump`. Upload the final smoothed repair-rate table directly.

Preferred wide format:

```text
Health Segment | 0 | 1 | 2 | ... | 20 | 21+
```

Values can be formatted as percentages such as `4.2%` or decimals such as `0.042`.

A long format is also supported:

```text
Health Segment | Age | Smoothed Repair %
```


## Open-ended solver

The app now includes a true open-ended solver.

For every asset, it evaluates:

```text
Keep / continue maintenance
Replace in each forecast year
Replace using each configured replacement asset age
```

Example replacement ages:

```text
0,3,5,7
```

For each asset, the solver reports the lowest-PV-cost move. That can be:

```text
Keep
Replace in 2026 with age 0 asset
Replace in 2028 with age 5 asset
Replace in 2031 with age 7 asset
```

The budget optimizer uses the same open-ended option set. It chooses one action per asset, subject to annual capex budgets.
