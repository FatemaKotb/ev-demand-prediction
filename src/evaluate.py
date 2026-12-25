"""Stage 5: score the predictions, draw the results, compare with the literature."""
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.sql import DataFrame, SparkSession, functions as F

from src import checkpoints, config, plots, report
from src.features import FEATURE_SETS
from src.train import BASELINES, STACK, run_id

MODEL_ORDER = ["Linear Regression", "Regression Tree", "Random Forest",
               "Gradient Boosting", "XGBoost", STACK]


def load_predictions(spark: SparkSession, max_rows=config.MAX_ROWS) -> DataFrame:
    """Predictions of every model that is finished so far."""
    run = run_id(spark, max_rows)
    paths = [checkpoints.predictions_path(run, r["feature_set"], r["model"])
             for r in checkpoints.finished(run)]
    if not paths:
        raise FileNotFoundError("No finished models for this run size. Stage 4 has to run first.")
    return spark.read.parquet(*paths)


def score(predictions: DataFrame, by=("feature_set", "model", "split")) -> pd.DataFrame:
    """RMSE, MAE and R2 for every group, computed in one pass."""
    error = F.col("Demand") - F.col("prediction")
    table = (
        predictions.groupBy(*by)
        .agg(
            F.count("*").alias("sessions"),
            F.sqrt(F.avg(error * error)).alias("rmse"),
            F.avg(F.abs(error)).alias("mae"),
            # Empty when the group has one session, because R2 is undefined there.
            (1 - F.avg(error * error) / F.nullif(F.var_pop("Demand"), F.lit(0.0))).alias("r2"),
        )
        .toPandas()
    )
    rank = {name: i for i, name in enumerate([*BASELINES, *MODEL_ORDER])}
    sets = {name: i for i, name in enumerate(["Baseline", *FEATURE_SETS])}
    keys = pd.DataFrame({"a": table["feature_set"].map(sets), "b": table["model"].map(rank)})
    return table.loc[keys.sort_values(["a", "b"]).index].reset_index(drop=True)


def best_model(scores: pd.DataFrame) -> pd.Series:
    """The winner is chosen on validation, never on the test set."""
    validation = scores[(scores["split"] == "validation") & ~scores["model"].isin(BASELINES)]
    return validation.loc[validation["rmse"].idxmin(), ["feature_set", "model"]]


def pick(data, winner: pd.Series, split: str = "test"):
    """Rows of the winning model, from a Spark or pandas table."""
    return data[(data["feature_set"] == winner["feature_set"])
                & (data["model"] == winner["model"]) & (data["split"] == split)]


def experiment_table(spark: SparkSession, feature_set: str, max_rows=config.MAX_ROWS) -> pd.DataFrame:
    """Validation scores of one experiment, next to the training error."""
    predictions = load_predictions(spark, max_rows)
    scores = score(predictions.filter(F.col("feature_set") == feature_set))
    train = scores[scores["split"] == "train"].set_index("model")["rmse"]
    table = scores[scores["split"] == "validation"][["model", "rmse", "mae", "r2"]]
    table.insert(1, "train rmse", table["model"].map(train))
    return table.rename(columns={"rmse": "validation rmse", "mae": "validation mae", "r2": "validation r2"}).set_index("model")


def test_table(scores: pd.DataFrame, metric: str = "rmse") -> pd.DataFrame:
    """Models as rows and feature sets as columns, on the test set."""
    test = scores[(scores["split"] == "test") & ~scores["model"].isin(BASELINES)]
    table = test.pivot(index="model", columns="feature_set", values=metric)
    return table.reindex([name for name in MODEL_ORDER if name in table.index])


def overfitting(scores: pd.DataFrame) -> pd.DataFrame:
    """Training against validation error. A wide gap means high variance."""
    table = scores[~scores["model"].isin([*BASELINES, STACK])].pivot(
        index=["feature_set", "model"], columns="split", values="rmse")[["train", "validation"]]
    table["gap"] = table["validation"] - table["train"]
    return table


def score_by_history(predictions: DataFrame, winner: pd.Series) -> pd.DataFrame:
    """Test scores for users with and without earlier sessions."""
    chosen = pick(predictions, winner)
    return score(chosen, by=("feature_set", "model", "has_history"))


def compare_literature(scores: pd.DataFrame, winner: pd.Series) -> pd.DataFrame:
    """Published results next to the results of this project.

    R2 is the fairest comparison, because errors in kWh depend on the dataset.
    """
    published = pd.read_csv(config.ROOT / "results" / "literature.csv")
    test = scores[scores["split"] == "test"]
    this_project = test[test["feature_set"] == winner["feature_set"]].rename(
        columns={"mae": "mae_kwh", "rmse": "rmse_kwh"})
    this_project = this_project.assign(
        paper=f"This project ({winner['feature_set']})", data="South Korea", year=pd.NA)
    columns = ["paper", "year", "data", "model", "r2", "mae_kwh", "rmse_kwh"]
    return pd.concat([this_project[columns].astype({"year": object}),
                      published[columns].astype({"year": object})], ignore_index=True)


def log_metrics(scores: pd.DataFrame, max_rows) -> pd.DataFrame:
    """Add this run to results/metrics.csv, so earlier runs are kept."""
    path = config.RESULTS / "metrics.csv"
    run = scores.copy()
    run.insert(0, "max_rows", "all" if max_rows is None else max_rows)
    run.insert(0, "run", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    run.round(4).to_csv(path, mode="a", header=not path.exists(), index=False)
    return run


def plot_models(scores: pd.DataFrame):
    """Test RMSE of every model with each feature set."""
    table = test_table(scores)
    baseline = scores[(scores["split"] == "test") & (scores["model"] == BASELINES[1])]["rmse"].iloc[0]
    rows = np.arange(len(table))[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for i, name in enumerate(FEATURE_SETS):
        if name not in table:
            continue
        ax.scatter(table[name], rows + (1.5 - i) * 0.17, s=60, color=plots.COLORS[i], label=name, zorder=3)
    ax.axvline(baseline, color=plots.MUTED, linewidth=1, linestyle="--", label="Past average baseline")
    ax.set_yticks(rows, table.index)
    ax.set(title="Test error by model and inputs (lower is better)", xlabel="RMSE (kWh)")
    ax.grid(axis="x")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return plots.save(fig, "model_comparison")


def plot_predictions(predictions: DataFrame, winner: pd.Series, sample: int = 3000):
    """Actual against predicted energy on the test set."""
    points = (pick(predictions, winner).select("Demand", "prediction")
              .orderBy(F.rand(config.SEED)).limit(sample).toPandas())
    top = float(points.to_numpy().max())
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.scatter(points["Demand"], points["prediction"], s=10, alpha=0.35, linewidths=0, color=plots.COLORS[0])
    ax.plot([0, top], [0, top], color=plots.MUTED, linewidth=1, linestyle="--",
            label="Perfect prediction")
    ax.legend(loc="upper left")
    ax.set(title=f"{winner['model']}, test set", xlabel="Actual energy (kWh)", ylabel="Predicted energy (kWh)")
    ax.grid()
    return plots.save(fig, "actual_vs_predicted")


def plot_importance(winner: pd.Series, top: int = 12):
    """What the winning model relies on most."""
    table = pd.read_csv(report.TABLES / "importance.csv")
    chosen = table[(table["feature_set"] == winner["feature_set"]) & (table["model"] == winner["model"])]
    chosen = chosen.nlargest(top, "importance").iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.barh(chosen["input"], chosen["importance"], height=0.7, color=plots.COLORS[0])
    ax.set(title=f"Input importance, {winner['model']}", xlabel="Share of total importance")
    ax.grid(axis="x")
    return plots.save(fig, "input_importance")


def save_predictions(predictions: DataFrame, winner: pd.Series) -> None:
    """The best model's prediction for every test session."""
    columns = ["SessionID", "Demand", "prediction", "has_history", "cluster"]
    table = pick(predictions, winner).select(*columns).orderBy("SessionID").toPandas()
    report.save_table(table.round(3), "best_model_predictions")


def run(spark: SparkSession, max_rows=config.MAX_ROWS) -> dict:
    """Run the whole stage. Returns the tables that the notebook shows."""
    predictions = load_predictions(spark, max_rows).cache()
    scores = score(predictions)
    winner = best_model(scores)
    log_metrics(scores, max_rows)
    comparison = compare_literature(scores, winner)
    plot_models(scores)
    plot_predictions(predictions, winner)
    plot_importance(winner)
    history = score_by_history(predictions, winner)
    save_predictions(predictions, winner)
    report.save_table(scores, "scores")
    for metric in ("rmse", "mae", "r2"):
        report.save_table(test_table(scores, metric).reset_index(), f"test_{metric}")
    report.save_table(overfitting(scores).reset_index(), "overfitting")
    report.save_table(pick(scores, winner), "best_model")
    report.save_table(history, "best_model_by_history")
    report.save_table(comparison, "literature_comparison")
    report.write_report(max_rows)
    predictions.unpersist()
    return {"scores": scores, "winner": winner, "comparison": comparison, "by_history": history}
