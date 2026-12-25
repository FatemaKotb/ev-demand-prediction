"""Stage 1: load the sessions, clean them, drop unknown users, limit the rows."""
import pandas as pd
from pyspark.sql import DataFrame, SparkSession, functions as F

from src import config, report

REQUIRED = [
    "UserID", "ChargerID", "ChargerCompany", "Location", "ChargerType",
    "StartDay", "StartTime", "EndDay", "EndTime", "Demand",
]
# Not every published copy of the dataset has these columns.
OPTIONAL = ["ChargerCapacity", "ChargerACDC"]

# Stop if more than this share of rows cannot be read: the file format is wrong.
MAX_UNREADABLE_SHARE = 0.01


def load_raw(spark: SparkSession, path: str = config.RAW_CSV) -> DataFrame:
    """Read the CSV as text, then set the types that the project needs."""
    raw = spark.read.csv(str(path), header=True)
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"Columns missing from {path}: {missing}. Found: {raw.columns}")

    def to_datetime(day: str, time: str):
        text = F.concat_ws(" ", F.trim(F.col(day)), F.trim(F.col(time)))
        return F.regexp_replace(text, "/", "-").try_cast("timestamp")

    columns = [
        F.col("UserID").try_cast("int").alias("UserID"),
        F.trim("ChargerID").alias("ChargerID"),
        F.trim("ChargerCompany").alias("ChargerCompany"),
        F.lower(F.trim("Location")).alias("Location"),
        F.trim("ChargerType").alias("ChargerType"),
        to_datetime("StartDay", "StartTime").alias("StartDatetime"),
        to_datetime("EndDay", "EndTime").alias("EndDatetime"),
        F.col("Demand").try_cast("double").alias("Demand"),
    ]
    if "ChargerCapacity" in raw.columns:
        columns.append(F.col("ChargerCapacity").try_cast("double").alias("ChargerCapacity"))
    if "ChargerACDC" in raw.columns:
        columns.append(F.trim("ChargerACDC").alias("ChargerACDC"))
    return raw.select(columns)


def clean(df: DataFrame) -> tuple[DataFrame, dict]:
    """Remove unusable sessions. Returns the clean data and the rows left per step."""
    needed = ["UserID", "StartDatetime", "EndDatetime", "Demand"]
    readable = df.dropna(subset=needed)
    unique = readable.dropDuplicates()
    valid = unique.filter(
        (F.col("EndDatetime") > F.col("StartDatetime")) & (F.col("Demand") > 0)
    )
    steps = {
        "raw rows": df.count(),
        "readable IDs, dates and demand": readable.count(),
        "without repeated sessions": unique.count(),
        "end after start, demand above 0": valid.count(),
    }
    unreadable = steps["raw rows"] - steps["readable IDs, dates and demand"]
    if unreadable > MAX_UNREADABLE_SHARE * steps["raw rows"]:
        raise ValueError(f"{unreadable} rows could not be read. Check the CSV format.")
    return valid, steps


def remove_unknown_users(df: DataFrame) -> DataFrame:
    """Drop the sessions that belong to user ID 0."""
    return df.filter(F.col("UserID") != config.UNKNOWN_USER_ID)


def limit_rows(df: DataFrame, max_rows=None, seed: int = config.SEED) -> DataFrame:
    """Keep max_rows rows, or every row when max_rows is None.

    Users are picked in a random but repeatable order, and each one keeps all
    of their sessions, so the past-charging inputs stay correct. Only the last
    user picked may be cut, and that user keeps their earliest sessions.
    """
    if max_rows is None:
        return df
    if max_rows < 1:
        raise ValueError("max_rows must be a positive number or None")
    user_order = F.xxhash64(F.col("UserID"), F.lit(seed))
    others = [c for c in sorted(df.columns) if c not in ("UserID", "StartDatetime")]
    return df.orderBy(user_order, "UserID", "StartDatetime", *others).limit(max_rows)


def add_session_id(df: DataFrame) -> DataFrame:
    """Number the sessions, so predictions can be matched to them later."""
    return df.withColumn(
        "SessionID",
        F.xxhash64(*[F.col(c).cast("string") for c in sorted(df.columns)]),
    )


def run(spark: SparkSession, path: str = config.RAW_CSV, max_rows=config.MAX_ROWS):
    """Run the whole stage and save the result. Returns the data and the row counts."""
    df, steps = clean(load_raw(spark, path))
    known = remove_unknown_users(df)
    steps["without user ID 0"] = known.count()
    limited = add_session_id(limit_rows(known, max_rows))
    limited.write.mode("overwrite").parquet(f"{config.PROCESSED}/clean")
    saved = spark.read.parquet(f"{config.PROCESSED}/clean")
    steps["used in this run"] = saved.count()
    report.save_table(pd.DataFrame(steps.items(), columns=["step", "rows"]), "rows_per_step")
    return saved, steps
