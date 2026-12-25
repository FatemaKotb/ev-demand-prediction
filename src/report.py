"""Save every result as text: one CSV per table, and one report with all of them."""
from datetime import datetime

import pandas as pd

from src import config

TABLES = config.RESULTS / "tables"

# File name and title, in the order of the report.
SECTIONS = {
    "run_settings": "Run settings",
    "rows_per_step": "Rows left after each preparation step",
    "data_summary": "Data summary",
    "demand_by_charger_type": "Energy by charger type (1 = fast, 0 = slow)",
    "02_energy_by_hour": "Figure 2: energy by plug-in hour (kWh)",
    "03_energy_by_location": "Figure 3: energy by location (kWh)",
    "05_sessions_by_month": "Figure 5: sessions per month and split",
    "06_sessions_per_user": "Figure 6: sessions per user",
    "07_history_and_energy": "Figure 7: correlation of a user's past average with the next session",
    "split_sizes": "Training, validation and test sets",
    "08_number_of_groups": "Figure 8: choosing the number of user groups",
    "clusters": "User groups",
    "09_group_habits": "Figure 9: habits of each group (standard deviations from the average user)",
    "chosen_parameters": "Chosen parameters (for stacking: the weight of each model)",
    "tuning_trials": "Every parameter combination that was tried (validation RMSE in kWh)",
    "scores": "Scores of every model",
    "10_model_comparison": "Figure 10: test RMSE (kWh)",
    "test_mae": "Test MAE (kWh)",
    "test_r2": "Test R2",
    "11_user_group_effect": "Figure 11: change in test RMSE when the user group is added (kWh)",
    "12_overfitting": "Figure 12: training and validation RMSE (kWh)",
    "best_model": "Best model, chosen on validation",
    "best_model_by_history": "Best model on the test set, by whether the user has earlier sessions",
    "13_input_importance": "Figure 13: input importance of the best model (%)",
    "linear_coefficients": "Linear Regression coefficients (kWh per unit and per standard deviation)",
    "15_error_by_session_size": "Figure 15: average error by session size (kWh)",
    "16_error_by_history": "Figure 16: test MAE by number of past sessions (kWh)",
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
