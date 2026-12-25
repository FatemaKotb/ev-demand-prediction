"""Stage 3: build the inputs, split by time, and group the users.

Every input must be known when the car plugs in. The current session's end
time, duration and energy are never used. Earlier sessions count only if they
had already ended.
"""
import matplotlib.pyplot as plt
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
CLUSTER = ["cluster"]

# The four experiments: does the user group help, and does it add to history?
FEATURE_SETS = {
    "A basic": (BASIC_NUMERIC, BASIC_CATEGORICAL),
    "B basic + cluster": (BASIC_NUMERIC, BASIC_CATEGORICAL + CLUSTER),
    "C basic + history": (BASIC_NUMERIC + HISTORY, BASIC_CATEGORICAL),
    "D basic + cluster + history": (BASIC_NUMERIC + HISTORY, BASIC_CATEGORICAL + CLUSTER),
}

# Places where people stay overnight, as grouped in the dataset paper.
RESIDENTIAL = ["accommodation", "apartment", "hotel", "camping", "resort"]
PROFILE = ["hour_sin", "hour_cos", "sessions_per_week", "weekend_share",
           "fast_share", "residential_share"]
NO_CLUSTER = "none"


def add_time_inputs(df: DataFrame) -> DataFrame:
    """Plug-in hour as a circle (23:00 is close to 00:00), weekday and weekend.

    Month is left out on purpose: with one year of data split by time, the test
    months never appear in training.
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
        .filter(F.col("sessions") >= config.MIN_SESSIONS_FOR_CLUSTER)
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


def add_cluster(df: DataFrame, groups: DataFrame) -> DataFrame:
    """Attach the user group. Users without a profile get their own label."""
    labels = groups.select("UserID", F.concat(F.lit("g"), F.col("group")).alias("cluster"))
    return df.join(F.broadcast(labels), "UserID", "left").fillna({"cluster": NO_CLUSTER})


def describe_clusters(groups: DataFrame) -> pd.DataFrame:
    """Average habits of each group."""
    hour = F.pmod(F.atan2(F.avg("hour_sin"), F.avg("hour_cos")) * 24 / (2 * F.pi()), F.lit(24.0))
    return (
        groups.groupBy(F.concat(F.lit("g"), F.col("group")).alias("cluster"))
        .agg(F.count("*").alias("users"), F.sum("sessions").alias("training sessions"),
             F.round(hour, 1).alias("typical hour"),
             *[F.round(F.avg(c), 2).alias(c.replace("_", " ")) for c in PROFILE[2:]])
        .orderBy("cluster").toPandas()
    )


def plot_k(scores: pd.DataFrame, best_k: int):
    """Elbow and silhouette plots, side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, column, title in ((axes[0], "wss", "Elbow: within-group error"),
                              (axes[1], "silhouette", "Silhouette score")):
        ax.plot(scores["k"], scores[column], marker="o", markersize=6, color=plots.COLORS[0])
        ax.axvline(best_k, color=plots.AXIS, linewidth=1)
        ax.set(title=title, xlabel=f"Number of groups (chosen: {best_k})")
        ax.set_xticks(scores["k"])
        ax.grid(axis="y")
    return plots.save(fig, "choose_k")


def save_splits(train: DataFrame, validation: DataFrame, test: DataFrame) -> None:
    for name, part in (("train", train), ("validation", validation), ("test", test)):
        part.write.mode("overwrite").parquet(f"{config.PROCESSED}/{name}")


def load_splits(spark: SparkSession):
    return tuple(spark.read.parquet(f"{config.PROCESSED}/{n}") for n in ("train", "validation", "test"))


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
    save_splits(*(add_cluster(part, groups) for part in (train, validation, test)))
    report.save_table(describe_splits(df.sparkSession), "split_sizes")
    if best_k:
        plot_k(scores, best_k)
    else:
        print("Too few users to form groups in this run, so the cluster input is empty.")
    clusters = describe_clusters(groups)
    report.save_table(scores, "choose_k")
    report.save_table(clusters, "clusters")
    groups.unpersist()
    data.unpersist()
    return {"k_scores": scores, "best_k": best_k, "clusters": clusters}
