"""Remember which models are finished, so an interrupted run can continue.

Every finished model gets one small JSON record. It is written last, after the
model and its predictions are saved, so a record always means complete files.
"""
import json
from pathlib import Path

from src import config

# Has to go up when the way of training changes, so older models are trained again.
VERSION = 3


def slug(text: str) -> str:
    """Turn a name such as "B basic + user group" into a folder name."""
    return "_".join("".join(c if c.isalnum() else " " for c in text).lower().split())


def predictions_path(run: str, feature_set: str, model: str) -> str:
    return f"{config.DATA_DIR}/processed/predictions/{run}/{slug(feature_set)}/{slug(model)}"


def model_path(run: str, feature_set: str, model: str) -> str:
    return f"{config.MODELS}/{run}/{slug(feature_set)}/{slug(model)}"


def _folder(run: str) -> Path:
    return config.RESULTS / "checkpoints" / run


def save(run: str, record: dict) -> None:
    """Mark one model as finished."""
    folder = _folder(run)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{slug(record['feature_set'])}__{slug(record['model'])}.json"
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(record, indent=1), encoding="utf-8")
    draft.replace(path)


def finished(run: str) -> list[dict]:
    """The records of every finished model in this run, oldest first."""
    records = [json.loads(p.read_text(encoding="utf-8")) for p in _folder(run).glob("*.json")]
    return sorted((r for r in records if _predictions_exist(run, r)), key=lambda r: r["finished"])


def find(run: str, feature_set: str, model: str) -> dict | None:
    """The record of one model, or None if it still has to be trained."""
    for record in finished(run):
        if (record["feature_set"], record["model"]) == (feature_set, model):
            return record
    return None


def _predictions_exist(run: str, record: dict) -> bool:
    path = predictions_path(run, record["feature_set"], record["model"])
    return "://" in path or Path(path, "_SUCCESS").exists()
