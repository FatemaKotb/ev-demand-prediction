"""Stage 3: build the inputs and split by time.

Every input must be known when the car plugs in. The current session's end
time, duration and energy are never used. Earlier sessions count only if they
had already ended.
"""
import matplotlib.pyplot as plt
import pandas as pd
from pyspark.sql import DataFrame, SparkSession, Window, functions as F

from src import config, plots, report

BASIC_NUMERIC = ["hour_sin", "hour_cos", "is_weekend"]
BASIC_CATEGORICAL = ["Location", "ChargerType", "ChargerCompany", "weekday"]
HISTORY = [
    "past_sessions", "has_history", "avg_past_demand", "min_past_demand",
    "max_past_demand", "last_demand", "days_since_last",
]

# The two experiments: does a user's charging history improve the predictions?
FEATURE_SETS = {
    "A basic": (BASIC_NUMERIC, BASIC_CATEGORICAL),
    "B basic + history": (BASIC_NUMERIC + HISTORY, BASIC_CATEGORICAL),
}


def add_time_inputs(df: DataFrame) -> DataFrame:
    """Plug-in hour as a circle (23:00 is close to 00:00), weekday and weekend.

    Month is not an input: with one year of data split by time, the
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
    """Add every input."""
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


def plot_growth(train: DataFrame, validation: DataFrame, test: DataFrame):
    """Figure 5: sessions per month in each split, with the dates where the data is split."""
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
    bottom = 0
    for name, color in plots.SPLITS.items():
        ax.bar(range(len(table)), table[name], width=0.75, bottom=bottom, color=color,
               edgecolor="white", linewidth=0.8, label=name)
        bottom = bottom + table[name]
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
    ax.set(title="Figure 5: Sessions per month and the time split", xlabel="Month", ylabel="Sessions")
    ax.grid(axis="y")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return plots.save(fig, "05_sessions_by_month", table.rename_axis("month").reset_index())


def plot_history(train: DataFrame):
    """Figure 7: does a user's past average predict the next session? Training data only."""
    points = train.filter("has_history = 1").select("avg_past_demand", "Demand").toPandas()
    fig, ax = plt.subplots(figsize=plots.TALL)
    top = float(points.max().max()) if len(points) else 1.0
    correlation = float(points.corr().iloc[0, 1])
    plots.density(ax, points["avg_past_demand"], points["Demand"], top)
    ax.set(title=f"Figure 7: Past average and next session (correlation {correlation:.2f})",
           xlabel="User's average past energy (kWh)", ylabel="Energy of the next session (kWh)")
    numbers = pd.DataFrame([{"training sessions with history": len(points), "correlation": correlation}])
    return plots.save(fig, "07_history_and_energy", numbers)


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


def run(df: DataFrame) -> pd.DataFrame:
    """Run the whole stage, save the three splits and return their sizes."""
    data = build(df).cache()
    train, validation, test = split_by_time(data)
    save_splits(train, validation, test)
    sizes = report.save_table(describe_splits(df.sparkSession), "split_sizes")
    plot_growth(train, validation, test)
    plot_history(train)
    data.unpersist()
    return sizes
