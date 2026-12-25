"""Stage 3: build the inputs, split by time, and group the users.

Every input must be known when the car plugs in. The current session's end
time, duration and energy are never used. Earlier sessions count only if they
had already ended.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import DataFrame, SparkSession, Window, functions as F

from src import config, plots, report

BASIC_NUMERIC = ["hour_sin", "hour_cos", "is_weekend", "ChargerCapacity"]
BASIC_CATEGORICAL = ["Location", "ChargerType", "ChargerCompany", "ChargerACDC", "weekday"]
HISTORY = [
    "past_sessions", "has_history", "avg_past_demand", "min_past_demand",
    "max_past_demand", "last_demand", "days_since_last",
]
USER_GROUP = ["user_group"]

# The four experiments: does the user group help, and does it add to history?
FEATURE_SETS = {
    "A basic": (BASIC_NUMERIC, BASIC_CATEGORICAL),
    "B basic + user group": (BASIC_NUMERIC, BASIC_CATEGORICAL + USER_GROUP),
    "C basic + history": (BASIC_NUMERIC + HISTORY, BASIC_CATEGORICAL),
    "D basic + user group + history": (BASIC_NUMERIC + HISTORY, BASIC_CATEGORICAL + USER_GROUP),
}

# Places where people stay overnight, as grouped in the dataset paper.
RESIDENTIAL = ["accommodation", "apartment", "hotel", "camping", "resort"]
PROFILE = ["hour_sin", "hour_cos", "sessions_per_week", "weekend_share",
           "fast_share", "residential_share"]
NO_GROUP = "none"


def add_time_inputs(df: DataFrame) -> DataFrame:
    """Plug-in hour as a circle (23:00 is close to 00:00), weekday and weekend.

    Month is left out on purpose: with one year of data split by time, the
    training data has almost no sessions from the test months.
    """
    hour = F.hour("StartDatetime") + F.minute("StartDatetime") / 60
    return (
        df.withColumn("hour_sin", F.sin(hour * 2 * F.pi() / 24))
        .withColumn("hour_cos", F.cos(hour * 2 * F.pi() / 24))
        .withColumn("weekday", F.date_format("StartDatetime", "E"))
        .withColumn("is_weekend", F.dayofweek("StartDatetime").isin(1, 7).cast("double"))
    )


def add_history(df: DataFrame) -> DataFrame:
    """Describe each user's sessions that ended before the current one started.

    Each session becomes two events, a start and an end. Reading a user's events
    in time order, a start only sees the energy of the ends that came before it.
    """
    starts = df.withColumn("event_time", F.col("StartDatetime")).withColumn("is_start", F.lit(1))
    ends = (
        df.select("UserID", F.col("EndDatetime").alias("event_time"),
                  F.col("Demand").alias("ended_demand"), F.lit(0).alias("is_start"))
    )
    events = starts.unionByName(ends, allowMissingColumns=True)
    past = (
        Window.partitionBy("UserID").orderBy("event_time", "is_start", "ended_demand")
        .rowsBetween(Window.unboundedPreceding, Window.currentRow)
    )
    ended = F.col("ended_demand")
    last_end = F.last(F.when(F.col("is_start") == 0, F.col("event_time")), ignorenulls=True)
    return (
        events
        .withColumn("past_sessions", F.count(ended).over(past).cast("double"))
        .withColumn("avg_past_demand", F.avg(ended).over(past))
        .withColumn("min_past_demand", F.min(ended).over(past))
        .withColumn("max_past_demand", F.max(ended).over(past))
        .withColumn("last_demand", F.last(ended, ignorenulls=True).over(past))
        .withColumn("last_end", last_end.over(past))
        .filter("is_start = 1")
        .withColumn("has_history", (F.col("past_sessions") > 0).cast("double"))
        .withColumn(
            "days_since_last",
            (F.unix_timestamp("StartDatetime") - F.unix_timestamp("last_end")) / 86400,
        )
        .drop("event_time", "is_start", "ended_demand", "last_end")
    )


def build(df: DataFrame) -> DataFrame:
    """Add every input except the user group, which needs the split first."""
    return add_history(add_time_inputs(df))


def split_by_time(df: DataFrame) -> tuple[DataFrame, DataFrame, DataFrame]:
    """Oldest sessions for training, then validation, newest for testing."""
    seconds = F.unix_timestamp("StartDatetime")
    first_cut = config.TRAIN_SHARE
    second_cut = config.TRAIN_SHARE + config.VALIDATION_SHARE
    a, b = df.select(F.percentile(seconds, F.array(F.lit(first_cut), F.lit(second_cut)))).first()[0]
    return (
        df.filter(seconds <= a),
        df.filter((seconds > a) & (seconds <= b)),
        df.filter(seconds > b),
    )


def user_profiles(train: DataFrame) -> DataFrame:
    """Charging habits per user, from training sessions only and without energy."""
    weeks = (F.max(F.unix_timestamp("StartDatetime"))
             - F.min(F.unix_timestamp("StartDatetime"))) / (7 * 86400)
    return (
        train.groupBy("UserID")
        .agg(
            F.count("*").alias("sessions"),
            F.avg("hour_sin").alias("hour_sin"),
            F.avg("hour_cos").alias("hour_cos"),
            (F.count("*") / F.greatest(weeks, F.lit(1.0))).alias("sessions_per_week"),
            F.avg("is_weekend").alias("weekend_share"),
            F.avg((F.col("ChargerType") == "1").cast("double")).alias("fast_share"),
            F.avg(F.col("Location").isin(RESIDENTIAL).cast("double")).alias("residential_share"),
        )
        .filter(F.col("sessions") >= config.MIN_SESSIONS_FOR_GROUP)
    )


def choose_k(profiles: DataFrame):
    """Try each k. Returns the scores, the best k by silhouette and the groups.

    Tiny test runs may have too few users to group. Then best_k is 0.
    """
    users = profiles.count()
    if users <= min(config.K_VALUES):
        empty = pd.DataFrame(columns=["k", "silhouette", "wss"])
        return empty, 0, profiles.withColumn("group", F.lit(0)).limit(0)
    scaler = Pipeline(stages=[
        VectorAssembler(inputCols=PROFILE, outputCol="raw"),
        StandardScaler(inputCol="raw", outputCol="scaled", withMean=True),
    ]).fit(profiles)
    # Ordered in one partition, so K-means starts from the same points every run.
    scaled = scaler.transform(profiles).coalesce(1).sortWithinPartitions("UserID").cache()
    evaluator = ClusteringEvaluator(featuresCol="scaled", predictionCol="group")
    scores, models = [], {}
    for k in config.K_VALUES:
        if k >= users:
            break
        model = KMeans(featuresCol="scaled", predictionCol="group", k=k, seed=config.SEED).fit(scaled)
        models[k] = model
        scores.append({
            "k": k,
            "silhouette": evaluator.evaluate(model.transform(scaled)),
            "wss": model.summary.trainingCost,
        })
    scores = pd.DataFrame(scores)
    best_k = int(scores.loc[scores["silhouette"].idxmax(), "k"])
    groups = models[best_k].transform(scaled)
    return scores, best_k, groups


def add_user_group(df: DataFrame, groups: DataFrame) -> DataFrame:
    """Attach the user group. Users without a profile get their own label."""
    labels = groups.select("UserID", F.concat(F.lit("g"), F.col("group")).alias("user_group"))
    return df.join(F.broadcast(labels), "UserID", "left").fillna({"user_group": NO_GROUP})


def describe_groups(groups: DataFrame) -> pd.DataFrame:
    """Average habits of each group."""
    hour = F.pmod(F.atan2(F.avg("hour_sin"), F.avg("hour_cos")) * 24 / (2 * F.pi()), F.lit(24.0))
    return (
        groups.groupBy(F.concat(F.lit("g"), F.col("group")).alias("user_group"))
        .agg(F.count("*").alias("users"), F.sum("sessions").alias("training sessions"),
             F.round(hour, 1).alias("typical hour"),
             *[F.round(F.avg(c), 2).alias(c.replace("_", " ")) for c in PROFILE[2:]])
        .orderBy("user_group").toPandas()
    )


def plot_growth(train: DataFrame, validation: DataFrame, test: DataFrame):
    """Figure 5: sessions per month, with the dates where the data is split."""
    parts = {"Training": train, "Validation": validation, "Test": test}
    months = pd.concat([
        part.groupBy(F.date_format("StartDatetime", "yyyy-MM").alias("month")).count().toPandas()
        .assign(split=name) for name, part in parts.items()
    ])
    table = months.pivot_table(index="month", columns="split", values="count", fill_value=0).reindex(
        columns=list(parts), fill_value=0)
    table.index = pd.PeriodIndex(table.index, freq="M")
    table = table.reindex(pd.period_range(table.index.min(), table.index.max(), freq="M"), fill_value=0)

    def position(moment) -> float:
        """Place a date on the axis, where month n covers n - 0.5 to n + 0.5."""
        share = (moment.day - 1 + moment.hour / 24) / moment.days_in_month
        return table.index.get_loc(moment.to_period("M")) - 0.5 + share

    total = table.sum(axis=1)
    fig, ax = plt.subplots(figsize=plots.WIDE)
    ax.bar(range(len(table)), total, width=0.75, color=plots.PLAIN)
    ax.set_ylim(0, total.max() * 1.18)
    edges = [-0.5]
    for part in (validation, test):
        first = pd.Timestamp(part.agg(F.date_format(F.min("StartDatetime"), "yyyy-MM-dd HH:mm:ss")).first()[0])
        edges.append(position(first))
        ax.axvline(edges[-1], ymax=0.91, color=plots.INK, linewidth=1, linestyle="--")
    edges.append(len(table) - 0.5)
    for name, left, right in zip(parts, edges, edges[1:]):
        ax.text((left + right) / 2, total.max() * 1.1, name, ha="center", fontsize=9)
    ax.set_xticks(range(len(table)), [m.strftime("%b\n%Y" if i == 0 or m.month == 1 else "%b")
                                      for i, m in enumerate(table.index)])
    ax.set(title="Sessions per month and the time split", xlabel="Month", ylabel="Sessions")
    ax.grid(axis="y")
    return plots.save(fig, "05_sessions_by_month", table.rename_axis("month").reset_index())


def plot_history(train: DataFrame):
    """Figure 7: does a user's past average predict the next session? Training data only."""
    points = train.filter("has_history = 1").select("avg_past_demand", "Demand").toPandas()
    fig, ax = plt.subplots(figsize=plots.TALL)
    top = float(points.max().max()) if len(points) else 1.0
    correlation = float(points.corr().iloc[0, 1])
    plots.density(ax, points["avg_past_demand"], points["Demand"], top)
    ax.set(title=f"Past average and next session (correlation {correlation:.2f})",
           xlabel="User's average past energy (kWh)", ylabel="Energy of the next session (kWh)")
    numbers = pd.DataFrame([{"training sessions with history": len(points), "correlation": correlation}])
    return plots.save(fig, "07_history_and_energy", numbers)


def plot_k(scores: pd.DataFrame, best_k: int):
    """Figure 8: elbow and silhouette plots, side by side."""
    fig, axes = plt.subplots(1, 2, figsize=plots.WIDE)
    for ax, column, title, label in (
        (axes[0], "wss", "Elbow method", "Error within groups"),
        (axes[1], "silhouette", "Silhouette method", "Silhouette score"),
    ):
        ax.plot(scores["k"], scores[column], marker="o", color=plots.PLAIN)
        ax.axvline(best_k, color=plots.INK, linewidth=1, linestyle="--")
        ax.set(title=title, xlabel=f"Number of groups (chosen: {best_k})", ylabel=label)
        ax.set_xticks(scores["k"])
        ax.set_ylim(0, 1.08 * scores[column].max())
        ax.grid(axis="y")
    return plots.save(fig, "08_number_of_groups", scores)


def plot_groups(groups: DataFrame):
    """Figure 9: how far each group is from the average user, per habit."""
    names = {
        "hour_sin": "Plugs in\naround 6:00", "hour_cos": "Plugs in\naround 0:00",
        "sessions_per_week": "Sessions\nper week", "weekend_share": "Weekend\nsessions",
        "fast_share": "Fast\ncharging", "residential_share": "Residential\nlocations",
    }
    overall = groups.agg(*[F.avg(c).alias(f"{c}_m") for c in names],
                         *[F.stddev(c).alias(f"{c}_s") for c in names]).first()
    table = (
        groups.groupBy(F.concat(F.lit("g"), F.col("group")).alias("user_group"))
        .agg(F.count("*").alias("users"), *[F.avg(c).alias(c) for c in names])
        .orderBy("user_group").toPandas()
    )
    for c in names:
        table[c] = (table[c] - overall[f"{c}_m"]) / (overall[f"{c}_s"] or 1)
    values = table[list(names)].to_numpy()
    limit = max(1.0, abs(values).max())
    fig, ax = plt.subplots(figsize=plots.WIDE)
    cells = ax.pcolormesh(values, cmap=plots.ABOVE_BELOW, vmin=-limit, vmax=limit, edgecolors="white", linewidth=2)
    for (row, column), value in np.ndenumerate(values):
        ax.text(column + 0.5, row + 0.5, f"{value:+.1f}", ha="center", va="center", fontsize=9,
                color="white" if abs(value) > 0.65 * limit else plots.INK)
    ax.invert_yaxis()
    ax.set_xticks([i + 0.5 for i in range(len(names))], names.values(), fontsize=9)
    ax.set_yticks([i + 0.5 for i in range(len(table))], [f"{r.user_group} ({r.users:,} users)" for r in table.itertuples()])
    ax.set(title="Habits of each user group", xlabel="Charging habit", ylabel="User group")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.colorbar(cells, ax=ax, label="Below or above the average user\n(standard deviations)").outline.set_visible(False)
    return plots.save(fig, "09_group_habits", table)


def save_splits(train: DataFrame, validation: DataFrame, test: DataFrame) -> None:
    for name, part in (("train", train), ("validation", validation), ("test", test)):
        part.write.mode("overwrite").parquet(f"{config.run_data()}/{name}")


def load_splits(spark: SparkSession):
    return tuple(spark.read.parquet(f"{config.run_data()}/{n}") for n in ("train", "validation", "test"))


def describe_splits(spark: SparkSession) -> pd.DataFrame:
    """Sessions, users and dates of each saved split."""
    rows = []
    for name, part in zip(("train", "validation", "test"), load_splits(spark)):
        facts = part.agg(
            F.count("*").alias("sessions"), F.countDistinct("UserID").alias("users"),
            F.date_format(F.min("StartDatetime"), "yyyy-MM-dd").alias("first"),
            F.date_format(F.max("StartDatetime"), "yyyy-MM-dd").alias("last"),
        ).first()
        rows.append({"split": name, **facts.asDict()})
    return pd.DataFrame(rows)


def run(df: DataFrame) -> dict:
    """Run the whole stage, save the three splits and return what to report."""
    data = build(df).cache()
    train, validation, test = split_by_time(data)
    scores, best_k, groups = choose_k(user_profiles(train))
    groups = groups.cache()
    save_splits(*(add_user_group(part, groups) for part in (train, validation, test)))
    report.save_table(describe_splits(df.sparkSession), "split_sizes")
    plot_growth(train, validation, test)
    plot_history(train)
    if best_k:
        plot_k(scores, best_k)
        plot_groups(groups)
    else:
        print("Too few users to form groups in this run, so the user group input is empty.")
    table = describe_groups(groups)
    report.save_table(table, "user_groups")
    groups.unpersist()
    data.unpersist()
    return {"k_scores": scores, "best_k": best_k, "user_groups": table}
