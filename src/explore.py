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


def quartiles(df: DataFrame, column) -> pd.DataFrame:
    """Sessions and the spread of energy for each value of a column."""
    q = F.percentile("Demand", F.array(*[F.lit(p) for p in (0.05, 0.25, 0.5, 0.75, 0.95)]))
    return (
        df.groupBy(column).agg(F.count("*").alias("sessions"), q.alias("q"))
        .select("*", *[F.col("q")[i].alias(n) for i, n in enumerate(("p5", "p25", "median", "p75", "p95"))])
        .drop("q").toPandas()
    )


def plot_energy(df: DataFrame, bin_kwh: int = 2):
    """Figure 1: energy per session, for slow and fast chargers."""
    bins = (
        df.groupBy("ChargerType", (F.floor(F.col("Demand") / bin_kwh) * bin_kwh).alias("kwh"))
        .count().orderBy("ChargerType", "kwh").toPandas()
    )
    bins["share"] = 100 * bins["count"] / bins.groupby("ChargerType")["count"].transform("sum")
    medians = quartiles(df, "ChargerType").set_index("ChargerType")
    fig, axes = plt.subplots(2, 1, figsize=plots.TALL, sharex=True, sharey=True)
    for ax, (kind, color) in zip(axes, plots.CHARGERS.items()):
        part = bins[bins["ChargerType"] == kind]
        ax.bar(part["kwh"], part["share"], width=bin_kwh * 0.9, align="edge", color=color)
        ax.set(title=f"{plots.CHARGER_NAMES[kind]} ({part['count'].sum():,} sessions)", ylabel="Sessions (%)")
        if kind in medians.index:
            median = medians.loc[kind, "median"]
            ax.axvline(median, color=plots.INK, linewidth=1, linestyle="--")
            ax.annotate(f"median {median:.1f} kWh", (median, 1), xycoords=("data", "axes fraction"),
                        xytext=(5, -4), textcoords="offset points", va="top", fontsize=9)
        ax.grid(axis="y")
    axes[1].set(xlabel="Energy per session (kWh)")
    axes[1].set_xlim(left=0)
    return plots.save(fig, "01_energy_by_charger_type", bins)


def plot_energy_by_hour(df: DataFrame):
    """Figure 2: energy by plug-in hour, as median and middle half of the sessions."""
    hours = quartiles(df, F.hour("StartDatetime").alias("hour")).sort_values("hour")
    fig, ax = plt.subplots(figsize=plots.WIDE)
    ax.fill_between(hours["hour"], hours["p25"], hours["p75"], color=plots.PLAIN, alpha=0.18,
                    linewidth=0, label="Middle 50% of sessions")
    ax.plot(hours["hour"], hours["median"], color=plots.PLAIN, marker="o", markersize=4, label="Median")
    ax.set(title="Energy by plug-in hour", xlabel="Plug-in hour", ylabel="Energy per session (kWh)",
           xticks=range(0, 24, 3))
    ax.set_ylim(bottom=0)
    ax.grid(axis="y")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return plots.save(fig, "02_energy_by_hour", hours)


def plot_energy_by_location(df: DataFrame):
    """Figure 3: energy by location. The whiskers cover 90% of the sessions."""
    places = quartiles(df, "Location").sort_values("median")
    boxes = [
        {"label": f"{r.Location.capitalize()} ({r.sessions:,})", "whislo": r.p5, "q1": r.p25,
         "med": r.median, "q3": r.p75, "whishi": r.p95}
        for r in places.itertuples()
    ]
    fig, ax = plt.subplots(figsize=plots.TALL)
    ax.bxp(boxes, orientation="horizontal", showfliers=False, widths=0.6, patch_artist=True,
           boxprops={"facecolor": plots.PLAIN, "edgecolor": "none", "alpha": 0.45},
           medianprops={"color": plots.INK, "linewidth": 2}, capprops={"linewidth": 0},
           whiskerprops={"color": plots.PLAIN, "linewidth": 1.5})
    ax.set(title="Energy by location (sessions in brackets)",
           xlabel="Energy per session (kWh). Box: middle 50%, whiskers: 5% to 95%")
    ax.set_xlim(left=0)
    ax.grid(axis="x")
    return plots.save(fig, "03_energy_by_location", places.iloc[::-1])


def plot_charging_times(df: DataFrame):
    """Figure 4: when people plug in."""
    counts = (
        df.groupBy(F.weekday("StartDatetime").alias("weekday"), F.hour("StartDatetime").alias("hour"))
        .count().orderBy("weekday", "hour").toPandas()
    )
    grid = counts.pivot(index="weekday", columns="hour", values="count").reindex(
        index=range(7), columns=range(24)).fillna(0)
    fig, ax = plt.subplots(figsize=plots.WIDE)
    cells = ax.pcolormesh(range(24), range(7), grid.to_numpy(), cmap=plots.DENSITY, edgecolors="white",
                          linewidth=1, vmin=0)
    ax.invert_yaxis()
    ax.set(title="When people plug in", xlabel="Plug-in hour", ylabel="Weekday", xticks=range(0, 24, 3))
    ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.colorbar(cells, ax=ax, label="Sessions").outline.set_visible(False)
    return plots.save(fig, "04_charging_times", counts)


def plot_sessions_per_user(df: DataFrame):
    """Figure 6: how much history users have. Each bar covers twice the range of the last."""
    users = df.groupBy("UserID").agg(F.count("*").alias("sessions"))
    step = F.floor(F.log2("sessions")).cast("int")
    bins = users.groupBy(step.alias("step")).agg(F.count("*").alias("users")).orderBy("step").toPandas()
    bins = bins.set_index("step").reindex(range(int(bins["step"].max()) + 1), fill_value=0).reset_index()
    bins["sessions"] = ["1" if s == 0 else f"{2 ** s}–{2 ** (s + 1) - 1}" for s in bins["step"]]
    fig, ax = plt.subplots(figsize=plots.WIDE)
    bars = ax.bar(bins["sessions"], bins["users"], width=0.75, color=plots.PLAIN)
    ax.bar_label(bars, labels=[f"{n:,}" for n in bins["users"]], padding=2, fontsize=9, color=plots.MUTED)
    ax.set(title="Sessions per user", xlabel="Sessions per user (each bar covers twice the range of the last)",
           ylabel="Users")
    ax.grid(axis="y")
    return plots.save(fig, "06_sessions_per_user", bins[["sessions", "users"]])


FIGURES = (plot_energy, plot_energy_by_hour, plot_energy_by_location, plot_charging_times,
           plot_sessions_per_user)


def run(df: DataFrame) -> pd.Series:
    """Save every table and figure, and return the summary."""
    df = df.cache()
    facts = summary(df)
    report.save_table(facts.rename_axis("fact").reset_index(), "data_summary")
    report.save_table(demand_by(df, "ChargerType"), "demand_by_charger_type")
    for plot in FIGURES:
        plot(df)
    df.unpersist()
    return facts
