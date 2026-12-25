"""Stage 2: describe the data. Spark aggregates, matplotlib draws."""
import matplotlib.pyplot as plt
import pandas as pd
from pyspark.sql import DataFrame, functions as F

from src import plots, report


def summary(df: DataFrame) -> pd.Series:
    """Size of the data and the main facts about energy per session."""
    q = F.percentile_approx("Demand", [0.25, 0.5, 0.75])
    row = df.agg(
        F.count("*").alias("sessions"),
        F.countDistinct("UserID").alias("users"),
        F.countDistinct("ChargerID").alias("chargers"),
        F.countDistinct("Location").alias("location types"),
        F.date_format(F.min("StartDatetime"), "yyyy-MM-dd").alias("first session"),
        F.date_format(F.max("StartDatetime"), "yyyy-MM-dd").alias("last session"),
        F.round(F.avg("Demand"), 2).alias("mean kWh"),
        F.round(F.stddev("Demand"), 2).alias("std kWh"),
        q[0].alias("25% kWh"), q[1].alias("median kWh"), q[2].alias("75% kWh"),
        F.max("Demand").alias("max kWh"),
    ).first()
    return pd.Series(row.asDict(), name="value")


def demand_by(df: DataFrame, column) -> pd.DataFrame:
    """Sessions and mean energy for each value of a column."""
    return (
        df.groupBy(column)
        .agg(F.count("*").alias("sessions"), F.avg("Demand").alias("mean_kwh"))
        .orderBy(F.desc("mean_kwh"))
        .toPandas()
    )


def plot_demand(df: DataFrame, bin_kwh: int = 2):
    """Histogram of energy per session."""
    bins = (
        df.groupBy((F.floor(F.col("Demand") / bin_kwh) * bin_kwh).alias("kwh"))
        .count().orderBy("kwh").toPandas()
    )
    report.save_table(bins, "demand_histogram")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(bins["kwh"], bins["count"], width=bin_kwh * 0.9, align="edge", color=plots.COLORS[0])
    ax.set(title="Energy per session", xlabel="Energy (kWh)", ylabel="Sessions")
    ax.grid(axis="y")
    return plots.save(fig, "demand_histogram")


def plot_demand_by_hour(df: DataFrame):
    """Mean energy and number of sessions by plug-in hour."""
    hours = demand_by(df, F.hour("StartDatetime").alias("hour")).sort_values("hour")
    report.save_table(hours, "demand_by_hour")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharex=True)
    axes[0].plot(hours["hour"], hours["mean_kwh"], color=plots.COLORS[0])
    axes[0].set(title="Mean energy per session", xlabel="Plug-in hour", ylabel="kWh")
    axes[1].bar(hours["hour"], hours["sessions"], color=plots.COLORS[0])
    axes[1].set(title="Number of sessions", xlabel="Plug-in hour", ylabel="Sessions")
    for ax in axes:
        ax.set_xticks(range(0, 24, 4))
        ax.set_ylim(bottom=0)
        ax.grid(axis="y")
    return plots.save(fig, "demand_by_hour")


def plot_demand_by_location(df: DataFrame):
    """Mean energy by location type, with the number of sessions in the label."""
    places = demand_by(df, "Location").sort_values("mean_kwh")
    report.save_table(places.iloc[::-1], "demand_by_location")
    labels = [f"{r.Location} ({r.sessions:,})" for r in places.itertuples()]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.barh(labels, places["mean_kwh"], height=0.7, color=plots.COLORS[0])
    ax.set(title="Mean energy by location (sessions in brackets)", xlabel="kWh per session")
    ax.grid(axis="x")
    return plots.save(fig, "demand_by_location")


def plot_sessions_by_month(df: DataFrame):
    """Sessions per month, which shows how usage changes over the year."""
    months = (
        df.groupBy(F.date_format("StartDatetime", "yyyy-MM").alias("month"))
        .count().orderBy("month").toPandas()
    )
    report.save_table(months, "sessions_by_month")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(months["month"], months["count"], width=0.7, color=plots.COLORS[0])
    ax.set(title="Sessions per month", ylabel="Sessions")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y")
    return plots.save(fig, "sessions_by_month")


def run(df: DataFrame) -> pd.Series:
    """Save every table and figure, and return the summary."""
    df = df.cache()
    facts = summary(df)
    report.save_table(facts.rename_axis("fact").reset_index(), "data_summary")
    report.save_table(demand_by(df, "ChargerType"), "demand_by_charger_type")
    for plot in (plot_demand, plot_demand_by_hour, plot_demand_by_location, plot_sessions_by_month):
        plot(df)
    df.unpersist()
    return facts
