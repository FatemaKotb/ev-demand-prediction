"""Save every result as text: one CSV per table, and one report with all of them."""
from datetime import datetime

import pandas as pd

from src import config

TABLES = config.RESULTS / "tables"

# File name and title, in the order of the report.
SECTIONS = {
    "rows_per_step": "Rows left after each preparation step",
    "data_summary": "Data summary",
    "demand_histogram": "Energy per session (sessions per 2 kWh bin)",
    "demand_by_hour": "Energy by plug-in hour",
    "demand_by_location": "Energy by location",
    "demand_by_charger_type": "Energy by charger type (1 = fast, 0 = slow)",
    "sessions_by_month": "Sessions per month",
    "split_sizes": "Training, validation and test sets",
    "choose_k": "Choosing the number of user groups",
    "clusters": "User groups",
    "chosen_parameters": "Chosen parameters (for stacking: the weight of each model)",
    "scores": "Scores of every model",
    "test_rmse": "Test RMSE (kWh)",
    "test_mae": "Test MAE (kWh)",
    "test_r2": "Test R2",
    "overfitting": "Training against validation RMSE (kWh)",
    "best_model": "Best model, chosen on validation",
    "best_model_by_history": "Best model on the test set, by whether the user has earlier sessions",
    "importance": "Input importance per model",
    "literature_comparison": "Comparison with published papers",
}


def log(message: str) -> None:
    """Print a message and add it to results/run_log.txt."""
    print(message, flush=True)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    with (config.RESULTS / "run_log.txt").open("a", encoding="utf-8") as file:
        file.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {message}\n")


def save_table(table: pd.DataFrame, name: str) -> pd.DataFrame:
    """Save one table in results/tables and return it unchanged."""
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / f"{name}.csv", index=False)
    return table


def write_report(max_rows) -> str:
    """Put every table in results/report.txt, ready to read or download."""
    size = "all rows" if max_rows is None else f"{max_rows:,} rows (test run, not the final results)"
    parts = [
        "EV charging demand prediction: results",
        f"Created: {datetime.now():%Y-%m-%d %H:%M}",
        f"Run size: {size}",
    ]
    for name, title in SECTIONS.items():
        path = TABLES / f"{name}.csv"
        if not path.exists():
            continue
        try:
            table = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            table = pd.DataFrame()
        body = "(empty in this run)" if table.empty else table.round(4).to_string(index=False, na_rep="-")
        parts.append(f"{title}\n{'-' * len(title)}\n{body}")
    text = "\n\n".join(parts) + "\n"
    (config.RESULTS / "report.txt").write_text(text, encoding="utf-8")
    return text
