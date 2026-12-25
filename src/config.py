"""Settings shared by the scripts and notebooks."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# On a cluster, EV_DATA_DIR is a folder that every machine can read.
DATA_DIR = os.environ.get("EV_DATA_DIR", str(ROOT / "data"))
RAW_CSV = f"{DATA_DIR}/raw/ChargingRecords.csv"
PROCESSED = f"{DATA_DIR}/processed"

RESULTS = Path(os.environ.get("EV_RESULTS_DIR", ROOT / "results"))
MODELS = f"{DATA_DIR}/models" if "EV_DATA_DIR" in os.environ else str(RESULTS / "models")
FIGURES = RESULTS / "figures"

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

# User clustering
K_VALUES = range(2, 9)
MIN_SESSIONS_FOR_CLUSTER = 3

TARGET = "Demand"
