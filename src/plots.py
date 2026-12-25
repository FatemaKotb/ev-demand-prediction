"""One look for every figure: colours, sizes, readable names and saving."""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src import config, report

# Every colour has one meaning in all figures. The experiment colours were
# checked for colour-blind readers, and each experiment also has its own marker.
PLAIN = "#257de0"
CHARGERS = {"0": "#84b9f3", "1": "#0f4a96"}
EXPERIMENTS = {
    "A basic": ("#6a4ce2", "o"),
    "B basic + cluster": ("#f47230", "s"),
    "C basic + history": ("#00a888", "^"),
    "D basic + cluster + history": ("#b02a6b", "D"),
}
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DENSITY = LinearSegmentedColormap.from_list("density", ["#cce3fd", "#257de0", "#0e3d7e"])
ABOVE_BELOW = LinearSegmentedColormap.from_list("above_below", ["#2370cd", "#efefef", "#ec4647"])

# The only two figure sizes.
WIDE, TALL = (7.5, 3.8), (7.5, 5.2)

CHARGER_NAMES = {"0": "Slow chargers", "1": "Fast chargers"}
INPUT_NAMES = {
    "hour_sin": "Plug-in hour (morning to evening)",
    "hour_cos": "Plug-in hour (night to midday)",
    "is_weekend": "Weekend",
    "weekday": "Weekday",
    "ChargerCapacity": "Charger capacity",
    "ChargerType": "Fast or slow charger",
    "ChargerCompany": "Own or other company",
    "ChargerACDC": "AC or DC charger",
    "Location": "Location type",
    "cluster": "User group",
    "past_sessions": "Number of past sessions",
    "has_history": "Has past sessions",
    "avg_past_demand": "Average past energy",
    "min_past_demand": "Lowest past energy",
    "max_past_demand": "Highest past energy",
    "last_demand": "Energy of the last session",
    "days_since_last": "Days since the last session",
}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "figure.constrained_layout.use": True,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "text.color": INK, "axes.titlecolor": INK,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 7,
})


def save(fig, name: str, numbers: pd.DataFrame):
    """Save a figure and the numbers behind it. Returns it for the notebook."""
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / f"{name}.png")
    report.save_table(numbers, name)
    plt.close(fig)
    return fig


def density(ax, x, y, top: float) -> pd.DataFrame:
    """Hexagon density plot with a diagonal line. Returns the count per hexagon."""
    cells = ax.hexbin(x, y, gridsize=32, extent=(0, top, 0, top), mincnt=1,
                      cmap=DENSITY, bins="log", linewidths=0.2)
    ax.plot([0, top], [0, top], color=INK, linewidth=1, linestyle="--")
    ax.set(xlim=(0, 1.02 * top), ylim=(0, 1.02 * top), aspect="equal")
    bar = ax.figure.colorbar(cells, ax=ax, label="Sessions (log scale)")
    bar.outline.set_visible(False)
    centres = cells.get_offsets()
    return pd.DataFrame({"x_kwh": centres[:, 0], "y_kwh": centres[:, 1], "sessions": cells.get_array()})


def experiment_legend(fig, names, **extra) -> None:
    """The same legend for every figure that compares experiments."""
    handles = [
        plt.Line2D([], [], color=EXPERIMENTS[n][0], marker=EXPERIMENTS[n][1], linestyle="", label=n)
        for n in names
    ]
    handles += [plt.Line2D([], [], label=label, **style) for label, style in extra.items()]
    fig.legend(handles=handles, loc="outside lower center", ncols=3)
