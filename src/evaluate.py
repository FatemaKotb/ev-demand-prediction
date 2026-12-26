"""Stage 5: score the predictions and draw the results."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.sql import DataFrame, SparkSession, functions as F

from src import checkpoints, config, plots, report
from src.features import FEATURE_SETS, load_splits
from src.train import BASELINES, STACK, run_id

MODEL_ORDER = ["Linear Regression", "Regression Tree", "Random Forest",
               "Gradient Boosting", "XGBoost", STACK]
BOOTSTRAP_DRAWS = 1000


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
    """Training against validation error, to check for overfitting."""
    table = scores[~scores["model"].isin([*BASELINES, STACK])].pivot(
        index=["feature_set", "model"], columns="split", values="rmse")[["train", "validation"]]
    table["gap"] = table["validation"] - table["train"]
    return table


def score_by_history(predictions: DataFrame, winner: pd.Series) -> pd.DataFrame:
    """Test scores for users with and without earlier sessions."""
    chosen = pick(predictions, winner)
    return score(chosen, by=("feature_set", "model", "has_history"))


def history_effect(spark: SparkSession, predictions: DataFrame) -> pd.DataFrame:
    """Change in test RMSE when history is added, with a 95% interval from a bootstrap.

    Each draw picks as many test users as there are, with replacement, and
    scores both experiments on the sessions of those users. Whole users are
    drawn because the sessions of one user are alike.
    """
    basic, history = FEATURE_SETS
    users = load_splits(spark)[2].select("SessionID", "UserID")
    error = F.col("Demand") - F.col("prediction")
    sums = (
        predictions.filter((F.col("split") == "test") & F.col("feature_set").isin(basic, history))
        .join(users, "SessionID").groupBy("UserID", "feature_set", "model")
        .agg(F.sum(error * error).alias("squared"), F.count("*").alias("sessions"))
        .toPandas()
    )
    squared = sums.pivot(index="UserID", columns=["model", "feature_set"], values="squared").sort_index()
    sessions = sums.groupby("UserID")["sessions"].first().sort_index().to_numpy()
    count = len(sessions)
    # How often each user is picked in each draw. Every model sees the same draws.
    picks = np.random.default_rng(config.SEED).multinomial(count, np.full(count, 1 / count), BOOTSTRAP_DRAWS)

    rows = []
    for model in MODEL_ORDER:
        if (model, basic) not in squared or (model, history) not in squared:
            continue
        a, b = squared[(model, basic)].to_numpy(), squared[(model, history)].to_numpy()
        rmse_a, rmse_b = np.sqrt(a.sum() / sessions.sum()), np.sqrt(b.sum() / sessions.sum())
        draws = np.sqrt(picks @ b / (picks @ sessions)) - np.sqrt(picks @ a / (picks @ sessions))
        # One user gives the same draw every time, so there is no interval.
        low, high = np.percentile(draws, [2.5, 97.5]) if count > 1 else (np.nan, np.nan)
        rows.append({"model": model, "rmse_basic": rmse_a, "rmse_history": rmse_b,
                     "change": rmse_b - rmse_a, "low_95": low, "high_95": high})
    return pd.DataFrame(rows, columns=["model", "rmse_basic", "rmse_history", "change", "low_95", "high_95"])


def plot_models(scores: pd.DataFrame):
    """Figure 8: test error of every model with each set of inputs."""
    table = test_table(scores)
    baselines = scores[scores["split"] == "test"].set_index("model")["rmse"][BASELINES]
    rows = np.arange(len(table))[::-1]
    fig, ax = plt.subplots(figsize=plots.TALL)
    for i, (name, (color, marker)) in enumerate(plots.EXPERIMENTS.items()):
        if name in table:
            ax.scatter(table[name], rows + (0.5 - i) * 0.2, s=55, color=color, marker=marker, zorder=3)
    styles = {"Mean energy (baseline)": ":", "User's past average (baseline)": "--"}
    lines = {label: {"color": plots.MUTED, "linewidth": 1.5, "linestyle": style} for label, style in styles.items()}
    for rmse, line in zip(baselines, lines.values()):
        ax.axvline(rmse, **line)
    ax.set_yticks(rows, table.index)
    ax.set(title="Figure 8: Test error by model and inputs (lower is better)", xlabel="Test RMSE (kWh)")
    ax.set_xlim(0, 1.05 * max(baselines.max(), np.nanmax(table.to_numpy())))
    ax.grid()
    plots.experiment_legend(fig, table.columns, **lines)
    return plots.save(fig, "08_model_comparison", table.reset_index())


def plot_history_effect(effect: pd.DataFrame):
    """Figure 9: change in test error when history is added. Lines are 95% intervals."""
    rows = np.arange(len(effect))[::-1]
    color, marker = plots.EXPERIMENTS["B basic + history"]
    fig, ax = plt.subplots(figsize=plots.WIDE)
    ax.axvline(0, color=plots.INK, linewidth=1)
    ax.hlines(rows, effect["low_95"], effect["high_95"], color=color, linewidth=2, alpha=0.6)
    ax.scatter(effect["change"], rows, s=55, color=color, marker=marker, zorder=3)
    ax.set_yticks(rows, effect["model"])
    ax.set_ylim(-0.6, len(effect) - 0.4)
    ax.set(title="Figure 9: Effect of adding charging history",
           xlabel="Change in test RMSE (kWh). Left of zero: history helps")
    ax.grid(axis="x")
    style = {"color": color, "linestyle": ""}
    fig.legend(handles=[plt.Line2D([], [], label="Change on the test set", marker=marker, **style),
                        plt.Line2D([], [], label="95% interval (bootstrap over users)", color=color, alpha=0.6)],
               loc="outside lower center", ncols=2)
    return plots.save(fig, "09_history_effect", effect)


def plot_overfitting(scores: pd.DataFrame):
    """Figure 10: training and validation error of each model, to check for overfitting."""
    table = overfitting(scores)
    names = [n for n in FEATURE_SETS if n in table.index.get_level_values("feature_set")]
    fig, axes = plt.subplots(1, 2, figsize=plots.WIDE, sharex=True, sharey=True)
    for ax, name in zip(axes, FEATURE_SETS):
        color, marker = plots.EXPERIMENTS[name]
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("RMSE (kWh)")
        ax.grid(axis="x")
        if name not in names:
            continue
        part = table.loc[name].reindex([m for m in MODEL_ORDER if m != STACK])
        rows = np.arange(len(part))[::-1]
        ax.hlines(rows, part["train"], part["validation"], color=color, linewidth=1.5, alpha=0.6)
        ax.scatter(part["train"], rows, s=45, marker=marker, facecolor="white", edgecolor=color, zorder=3)
        ax.scatter(part["validation"], rows, s=45, marker=marker, color=color, zorder=3)
        ax.set_yticks(rows, part.index)
    plots.figure_title(fig, "Figure 10: Training and validation error")
    axes[0].set_xlim(0, 1.08 * np.nanmax(table[["train", "validation"]].to_numpy()))
    axes[0].set_ylim(-0.6, len(MODEL_ORDER) - 1.4)
    style = {"color": plots.MUTED, "marker": "o", "linestyle": ""}
    fig.legend(handles=[plt.Line2D([], [], label="Training", markerfacecolor="white", **style),
                        plt.Line2D([], [], label="Validation", **style)],
               loc="outside lower center", ncols=2)
    return plots.save(fig, "10_overfitting", table.reset_index())


def plot_importance(scores: pd.DataFrame, top: int = 12):
    """Figure 11: what the best single model relies on. Stacking has no inputs of its own."""
    winner = best_model(scores[scores["model"] != STACK])
    table = pd.read_csv(report.table_path("importance"))
    table = table[(table["feature_set"] == winner["feature_set"]) & (table["model"] == winner["model"])]
    table = table.assign(share=100 * table["importance"], name=table["input"].map(plots.INPUT_NAMES))
    table = table[table["share"] >= 0.05].nlargest(top, "share")
    fig, ax = plt.subplots(figsize=plots.TALL)
    bars = ax.barh(table["name"][::-1], table["share"][::-1], height=0.7, color=plots.PLAIN)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9, color=plots.MUTED)
    ax.set(title=f"Figure 11: Input importance ({winner['model']}, {winner['feature_set'][0]})", xlabel="Share of total importance (%)")
    ax.margins(x=0.1)
    ax.grid(axis="x")
    return plots.save(fig, "11_input_importance", table[["name", "input", "share"]])


def plot_predictions(predictions: DataFrame, winner: pd.Series):
    """Figure 12: predicted against actual energy for every test session."""
    points = pick(predictions, winner).select("Demand", "prediction").toPandas()
    fig, ax = plt.subplots(figsize=plots.TALL)
    plots.density(ax, points["Demand"], points["prediction"], float(points.max().max()))
    ax.set(title=f"Figure 12: Predictions on the test set ({winner['model']})",
           xlabel="Actual energy (kWh)", ylabel="Predicted energy (kWh)")
    return plots.save(fig, "12_predicted_and_actual")


def plot_error_by_size(predictions: DataFrame, winner: pd.Series, bin_kwh: int = 10):
    """Figure 13: average error by session size.

    Some overestimation on the left and underestimation on the right is expected,
    because predictions stay closer to the mean than the actual values.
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
    ax.set(title=f"Figure 13: Average error by session size ({winner['model']}, test set)",
           xlabel="Actual energy (kWh), with the number of sessions", ylabel="Predicted − actual (kWh)")
    ax.grid(axis="y")
    return plots.save(fig, "13_error_by_session_size", bins)


def plot_error_by_history(spark: SparkSession, predictions: DataFrame, winner: pd.Series):
    """Figure 14: test error by the number of earlier sessions that the user had."""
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
    ax.set_ylim(0, 1.1 * errors["mae"].max())
    ax.set(title="Figure 14: Test error by how much history a user has",
           xlabel="Past sessions of the user, with the number of test sessions", ylabel="MAE (kWh)")
    ax.grid(axis="y")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return plots.save(fig, "14_error_by_history", errors[["model", "past_sessions", "sessions", "mae"]])


def save_predictions(spark: SparkSession, predictions: DataFrame) -> None:
    """The prediction of every model for every test session, one column per model."""
    names = [("Baseline", m) for m in BASELINES] + [(f, m) for f in FEATURE_SETS for m in MODEL_ORDER]
    columns = {(f, m): m if f == "Baseline" else f"{f[0]} {m}" for f, m in names}
    wide = predictions.filter("split = 'test'").groupBy("SessionID").agg(*[
        F.round(F.max(F.when((F.col("feature_set") == f) & (F.col("model") == m), F.col("prediction"))), 3)
        .alias(column) for (f, m), column in columns.items()
    ])
    sessions = load_splits(spark)[2].select(
        "SessionID", "UserID", F.date_format("StartDatetime", "yyyy-MM-dd HH:mm:ss").alias("start"),
        F.col("past_sessions").cast("int").alias("past_sessions"),
        F.col("Demand").alias("actual_kwh"))
    table = sessions.join(wide, "SessionID").orderBy("start", "SessionID").drop("SessionID").toPandas()
    report.save_table(table.dropna(axis=1, how="all"), "test_predictions")


def run(spark: SparkSession, max_rows=config.MAX_ROWS) -> dict:
    """Run the whole stage. Returns the tables that the notebook shows."""
    config.set_run(max_rows)
    predictions = load_predictions(spark, max_rows).cache()
    scores = score(predictions)
    winner = best_model(scores)
    plot_models(scores)
    effect = history_effect(spark, predictions)
    if len(effect):
        plot_history_effect(effect)
    plot_overfitting(scores)
    plot_importance(scores)
    plot_predictions(predictions, winner)
    plot_error_by_size(predictions, winner)
    plot_error_by_history(spark, predictions, winner)
    history = score_by_history(predictions, winner)
    save_predictions(spark, predictions)
    report.save_table(scores.assign(best_on_validation=(scores[["feature_set", "model"]] == winner).all(axis=1)), "scores")
    for metric in ("mae", "r2"):
        report.save_table(test_table(scores, metric).reset_index(), f"test_{metric}")
    report.save_table(history, "best_model_by_history")
    test = pick(scores, winner).iloc[0]
    report.write_report(max_rows, f"Best model on validation: {winner['model']} with {winner['feature_set']}. "
                                  f"Test RMSE {test['rmse']:.2f} kWh, MAE {test['mae']:.2f} kWh, R2 {test['r2']:.3f}")
    predictions.unpersist()
    return {"scores": scores, "winner": winner, "by_history": history, "history_effect": effect}
