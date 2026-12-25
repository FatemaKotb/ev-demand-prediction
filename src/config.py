"""Settings shared by the scripts and notebooks."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# On a cluster, EV_DATA_DIR is a folder that every machine can read.
DATA_DIR = os.environ.get("EV_DATA_DIR", str(ROOT / "data"))
RAW_CSV = f"{DATA_DIR}/raw/ChargingRecords.csv"

RESULTS = Path(os.environ.get("EV_RESULTS_DIR", ROOT / "results"))
MODELS = f"{DATA_DIR}/models" if "EV_DATA_DIR" in os.environ else str(RESULTS / "models")

# The largest Random Forest runs out of memory with Spark's default of 1 GB.
DRIVER_MEMORY = os.environ.get("EV_DRIVER_MEMORY", "4g")

SEED = 42

# EV_DEVICE=cuda trains XGBoost on an NVIDIA GPU. Spark's own models use the CPU.
DEVICE = os.environ.get("EV_DEVICE", "cpu")

# Pieces that the training data is cut into, so up to 4 CPU cores work at once.
PARTITIONS = 4

# Total rows used in one run, before the train/validation/test split.
# Small number = quick end-to-end check. None = full dataset.
MAX_ROWS = 50

# Sessions by non-members all share this ID, so they have no individual history.
UNKNOWN_USER_ID = 0

# The split follows time: oldest sessions train, newest sessions test.
TRAIN_SHARE = 0.70
VALIDATION_SHARE = 0.15

# User groups (K-means)
K_VALUES = range(2, 9)
MIN_SESSIONS_FOR_GROUP = 3

TARGET = "Demand"

_run = "full" if MAX_ROWS is None else f"test_{MAX_ROWS}_rows"


def set_run(max_rows) -> None:
    """Give every run size its own folders, so a test run never replaces the full results."""
    global _run
    _run = "full" if max_rows is None else f"test_{max_rows}_rows"


def run_results() -> Path:
    """Results of the current run size."""
    return RESULTS / _run


def run_data() -> str:
    """Prepared data of the current run size."""
    return f"{DATA_DIR}/processed/{_run}"
