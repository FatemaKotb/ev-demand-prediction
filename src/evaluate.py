"""Stage 5: score the predictions, draw the results, compare with the literature."""
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.sql import DataFrame, SparkSession, functions as F

from src import checkpoints, config, plots, report
from src.features import FEATURE_SETS, load_splits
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
    """Figure 10: test error of every model with each set of inputs."""
    table = test_table(scores)
    baseline = scores[(scores["split"] == "test") & (scores["model"] == BASELINES[1])]["rmse"].iloc[0]
    rows = np.arange(len(table))[::-1]
    fig, ax = plt.subplots(figsize=plots.TALL)
    for i, (name, (color, marker)) in enumerate(plots.EXPERIMENTS.items()):
        if name in table:
            ax.scatter(table[name], rows + (1.5 - i) * 0.17, s=55, color=color, marker=marker, zorder=3)
    ax.axvline(baseline, color=plots.MUTED, linewidth=1, linestyle="--")
    ax.set_yticks(rows, table.index)
    ax.set(title="Test error by model and inputs (lower is better)", xlabel="Test RMSE (kWh)")
    ax.set_xlim(0, 1.05 * max(baseline, np.nanmax(table.to_numpy())))
    ax.grid()
    plots.experiment_legend(fig, table.columns, **{
        "User's past average (baseline)": {"color": plots.MUTED, "linewidth": 1, "linestyle": "--"}})
    return plots.save(fig, "10_model_comparison", table.reset_index())


def plot_cluster_effect(scores: pd.DataFrame):
    """Figure 11: change in test error when the user group is added to the inputs."""
    table = test_table(scores)
    pairs = {
        "B basic + cluster": ("A basic", "Without history (B − A)", 0.12),
        "D basic + cluster + history": ("C basic + history", "With history (D − C)", -0.12),
    }
    pairs = {new: pair for new, pair in pairs.items() if new in table and pair[0] in table}
    if not pairs:
        return None
    changes = pd.DataFrame({label: table[new] - table[old] for new, (old, label, _) in pairs.items()})
    rows = np.arange(len(changes))[::-1]
    fig, ax = plt.subplots(figsize=plots.WIDE)
    for new, (_, label, shift) in pairs.items():
        color, marker = plots.EXPERIMENTS[new]
        ax.hlines(rows + shift, 0, changes[label], color=color, linewidth=1.5)
        ax.scatter(changes[label], rows + shift, s=55, color=color, marker=marker, zorder=3, label=label)
    limit = 1.15 * max(0.05, np.nanmax(changes.abs().to_numpy()))
    ax.axvline(0, color=plots.INK, linewidth=1)
    ax.set_yticks(rows, changes.index)
    ax.set(title="Effect of adding the user group", xlim=(-limit, limit),
           xlabel="Change in test RMSE (kWh). Left of zero: the user group helps")
    ax.grid(axis="x")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return plots.save(fig, "11_user_group_effect", changes.reset_index())


def plot_overfitting(scores: pd.DataFrame):
    """Figure 12: training and validation error of each model. A long line means overfitting."""
    table = overfitting(scores)
    names = [n for n in FEATURE_SETS if n in table.index.get_level_values("feature_set")]
    fig, axes = plt.subplots(2, 2, figsize=plots.TALL, sharex=True, sharey=True)
    for ax, name in zip(axes.flat, FEATURE_SETS):
        color, marker = plots.EXPERIMENTS[name]
        ax.set_title(name, fontsize=10)
        ax.grid(axis="x")
        if name not in names:
            continue
        part = table.loc[name].reindex([m for m in MODEL_ORDER if m != STACK])
        rows = np.arange(len(part))[::-1]
        ax.hlines(rows, part["train"], part["validation"], color=color, linewidth=1.5, alpha=0.6)
        ax.scatter(part["train"], rows, s=45, marker=marker, facecolor="white", edgecolor=color, zorder=3)
        ax.scatter(part["validation"], rows, s=45, marker=marker, color=color, zorder=3)
        ax.set_yticks(rows, part.index)
    axes[0, 0].set_xlim(0, 1.08 * np.nanmax(table[["train", "validation"]].to_numpy()))
    axes[0, 0].set_ylim(-0.6, len(MODEL_ORDER) - 1.4)
    for ax in axes[1]:
        ax.set_xlabel("RMSE (kWh)")
    style = {"color": plots.MUTED, "marker": "o", "linestyle": ""}
    fig.legend(handles=[plt.Line2D([], [], label="Training", markerfacecolor="white", **style),
                        plt.Line2D([], [], label="Validation", **style)],
               loc="outside lower center", ncols=2)
    return plots.save(fig, "12_overfitting", table.reset_index())


def plot_importance(winner: pd.Series, top: int = 12):
    """Figure 13: what the best model relies on most."""
    table = pd.read_csv(report.TABLES / "importance.csv")
    table = table[(table["feature_set"] == winner["feature_set"]) & (table["model"] == winner["model"])]
    table = table.assign(share=100 * table["importance"], name=table["input"].map(plots.INPUT_NAMES))
    table = table[table["share"] >= 0.05].nlargest(top, "share")
    fig, ax = plt.subplots(figsize=plots.TALL)
    bars = ax.barh(table["name"][::-1], table["share"][::-1], height=0.7, color=plots.PLAIN)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9, color=plots.MUTED)
    ax.set(title=f"What the best model relies on ({winner['model']})", xlabel="Share of total importance (%)")
    ax.margins(x=0.1)
    ax.grid(axis="x")
    return plots.save(fig, "13_input_importance", table[["name", "input", "share"]])


def plot_predictions(predictions: DataFrame, winner: pd.Series):
    """Figure 14: predicted against actual energy for every test session."""
    points = pick(predictions, winner).select("Demand", "prediction").toPandas()
    fig, ax = plt.subplots(figsize=plots.TALL)
    numbers = plots.density(ax, points["Demand"], points["prediction"], float(points.max().max()))
    ax.set(title=f"Predicted and actual energy ({winner['model']}, test set)",
           xlabel="Actual energy (kWh)", ylabel="Predicted energy (kWh)")
    return plots.save(fig, "14_predicted_and_actual", numbers)


def plot_error_by_size(predictions: DataFrame, winner: pd.Series, bin_kwh: int = 10):
    """Figure 15: average error by session size.

    Any model that is not perfect pulls predictions towards the mean, so some
    overestimation on the left and underestimation on the right is expected.
    """
    size = F.least(F.floor(F.col("Demand") / bin_kwh) * bin_kwh, F.lit(60))
    bins = (
        pick(predictions, winner).groupBy(size.cast("int").alias("from_kwh"))
        .agg(F.count("*").alias("sessions"), F.avg(F.col("prediction") - F.col("Demand")).alias("mean_error"))
        .orderBy("from_kwh").toPandas()
    )
    labels = [f"{b}–{b + bin_kwh}" if b < 60 else "60+" for b in bins["from_kwh"]]
    fig, ax = plt.subplots(figsize=plots.WIDE)
    bars = ax.bar([f"{t}\n({n:,})" for t, n in zip(labels, bins["sessions"])], bins["mean_error"],
                  width=0.75, color=plots.PLAIN)
    ax.bar_label(bars, fmt="%+.1f", padding=3, fontsize=9, color=plots.MUTED)
    ax.axhline(0, color=plots.INK, linewidth=1)
    ax.margins(y=0.15)
    ax.set(title=f"Average error by session size ({winner['model']}, test set)",
           xlabel="Actual energy (kWh), with the number of sessions", ylabel="Predicted − actual (kWh)")
    ax.grid(axis="y")
    return plots.save(fig, "15_error_by_session_size", bins)


def plot_error_by_history(spark: SparkSession, predictions: DataFrame, winner: pd.Series):
    """Figure 16: test error by the number of earlier sessions that the user had."""
    steps = [(0, "0"), (1, "1–2"), (3, "3–5"), (6, "6–10"), (11, "11–20"), (21, "21–50"), (51, "51+")]
    group = F.lit(0)
    for i, (start, _) in enumerate(steps):
        group = F.when(F.col("past_sessions") >= start, i).otherwise(group)
    past = load_splits(spark)[2].select("SessionID", group.alias("step"))
    series = {
        winner["model"]: pick(predictions, winner),
        "User's past average (baseline)": pick(
            predictions, pd.Series({"feature_set": "Baseline", "model": BASELINES[1]})),
    }
    errors = pd.concat([
        part.join(past, "SessionID").groupBy("step")
        .agg(F.count("*").alias("sessions"), F.avg(F.abs(F.col("prediction") - F.col("Demand"))).alias("mae"))
        .toPandas().assign(model=name) for name, part in series.items()
    ]).sort_values(["model", "step"])
    errors["past_sessions"] = [steps[i][1] for i in errors["step"]]
    counts = errors.drop_duplicates("step").sort_values("step")
    place = {step: i for i, step in enumerate(counts["step"])}
    fig, ax = plt.subplots(figsize=plots.WIDE)
    styles = [{"color": plots.PLAIN}, {"color": plots.MUTED, "linestyle": "--", "linewidth": 1}]
    for name, style in zip(series, styles):
        part = errors[errors["model"] == name]
        ax.plot(part["step"].map(place), part["mae"], marker="o", label=name, **style)
    ax.set_xticks(range(len(counts)), [f"{r.past_sessions}\n({r.sessions:,})" for r in counts.itertuples()])
    ax.set_ylim(bottom=0)
    ax.set(title="Test error by how much history a user has",
           xlabel="Past sessions of the user, with the number of test sessions", ylabel="MAE (kWh)")
    ax.grid(axis="y")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return plots.save(fig, "16_error_by_history", errors[["model", "past_sessions", "sessions", "mae"]])


def plot_literature(comparison: pd.DataFrame):
    """Figure 17: R2 next to the published papers that report it."""
    table = comparison.dropna(subset=["r2"]).copy()
    table["own"] = table["paper"].str.startswith("This project")
    table = table.sort_values(["own", "r2"], ascending=[False, False])
    source = [
        "This project" if r.own else f"{r.data} ({int(r.year)})" for r in table.itertuples()
    ]
    rows = np.arange(len(table))[::-1]
    colors = [plots.PLAIN if own else plots.MUTED for own in table["own"]]
    fig, ax = plt.subplots(figsize=plots.TALL)
    ax.hlines(rows, 0, table["r2"], color=colors, linewidth=1.5, alpha=0.5)
    ax.scatter(table["r2"], rows, s=55, color=colors, zorder=3)
    for value, row in zip(table["r2"], rows):
        ax.annotate(f"{value:.2f}", (value, row), xytext=(8 if value >= 0 else -8, 0), textcoords="offset points",
                    ha="left" if value >= 0 else "right", va="center", fontsize=9, color=plots.MUTED)
    ax.set_yticks(rows, [f"{m}, {s}" for m, s in zip(table["model"], source)], fontsize=9)
    ax.axvline(0, color=plots.INK, linewidth=1)
    ax.margins(x=0.12)
    ax.set(title="R² compared with published papers", xlabel="R² on the test set (higher is better)")
    ax.grid(axis="x")
    return plots.save(fig, "17_literature", table[["paper", "year", "data", "model", "r2"]])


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
    plot_cluster_effect(scores)
    plot_overfitting(scores)
    plot_importance(winner)
    plot_predictions(predictions, winner)
    plot_error_by_size(predictions, winner)
    plot_error_by_history(spark, predictions, winner)
    plot_literature(comparison)
    history = score_by_history(predictions, winner)
    save_predictions(predictions, winner)
    report.save_table(scores, "scores")
    for metric in ("mae", "r2"):
        report.save_table(test_table(scores, metric).reset_index(), f"test_{metric}")
    report.save_table(pick(scores, winner), "best_model")
    report.save_table(history, "best_model_by_history")
    report.save_table(comparison, "literature_comparison")
    report.write_report(max_rows)
    predictions.unpersist()
    return {"scores": scores, "winner": winner, "comparison": comparison, "by_history": history}
