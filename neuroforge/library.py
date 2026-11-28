"""Safe, small JSON-backed storage for user datasets and trained models."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

from .datasets import validate_binary_dataset
from .network import NeuralNetwork
from .multiclass import MultiClassNetwork
from .vision import validate_vision_model, validate_image_dataset
from .regression import validate_regression_dataset
from .datasets import validate_multiclass_dataset

ROOT = Path(__file__).resolve().parent.parent
LIBRARY = ROOT / "data" / "library"
KINDS = {"datasets", "models", "experiments"}


def _directory(kind: str) -> Path:
    if kind not in KINDS:
        raise ValueError("Library type must be datasets or models")
    path = LIBRARY / kind
    path.mkdir(parents=True, exist_ok=True)
    return path


def _safe_id(identifier: str) -> str:
    if not isinstance(identifier, str) or not re.fullmatch(r"[a-f0-9]{32}", identifier):
        raise ValueError("Invalid library item ID")
    return identifier


def list_items(kind: str) -> list[dict]:
    items = []
    for path in _directory(kind).glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            items.append({"id": path.stem, "name": data["name"],
                          "created": data.get("created", ""),
                          "task": data.get("task"),
                          "rows": data.get("rows"),
                          "classes": data.get("classes")})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(items, key=lambda item: item["created"], reverse=True)


def save_dataset(name: str, inputs, targets, task="binary", image_size=28) -> dict:
    """Save validated binary, regression, or multi-class data."""
    if task == "binary":
        checked_x, checked_y = validate_binary_dataset(inputs, targets)
        payload = {"inputs": checked_x, "targets": checked_y,
                   "rows": len(checked_x), "features": 2, "task": task}
    elif task == "regression":
        checked_x, checked_y = validate_regression_dataset(inputs, targets)
        payload = {"inputs": checked_x, "targets": checked_y,
                   "rows": len(checked_x), "features": 2, "task": task}
    elif task == "multiclass":
        checked_x, one_hot, classes = validate_multiclass_dataset(inputs, targets)
        payload = {"inputs": checked_x, "targets": [int(value) for value in targets],
                   "rows": len(checked_x), "features": 2, "classes": classes, "task": task}
    elif task == "image_classification":
        checked_x, checked_y, classes = validate_image_dataset(inputs, targets, image_size)
        payload = {"inputs": checked_x, "targets": checked_y, "rows": len(checked_x),
                   "features": image_size * image_size, "image_size": image_size,
                   "classes": classes, "task": task}
    else:
        raise ValueError("Unsupported dataset task")
    return _save("datasets", name, payload)


def save_experiment(name: str, task: str, config: dict, metrics: dict,
                    history=None, model=None) -> dict:
    """Persist a compact, reproducible record of a training experiment."""
    if not isinstance(task, str) or not task.strip():
        raise ValueError("Experiment task is required")
    if not isinstance(config, dict) or not isinstance(metrics, dict):
        raise ValueError("Experiment config and metrics must be objects")
    record = {"task": task, "config": config, "metrics": metrics,
              "history": history if isinstance(history, list) else []}
    if model is not None:
        if isinstance(model, dict) and model.get("format") == "neuroforge-multiclass":
            record["model"] = MultiClassNetwork.from_dict(model).to_dict()
        elif isinstance(model, dict) and model.get("format") == "neuroforge-cnn":
            record["model"] = validate_vision_model(model)
        else:
            record["model"] = NeuralNetwork.from_dict(model).to_dict()
    try:
        json.dumps(record, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("Experiment record must contain finite JSON values") from error
    return _save("experiments", name, record)


def save_model(name: str, model: dict) -> dict:
    if isinstance(model, dict) and model.get("format") == "neuroforge-multiclass":
        checked = MultiClassNetwork.from_dict(model).to_dict()
    elif isinstance(model, dict) and model.get("format") == "neuroforge-cnn":
        checked = validate_vision_model(model)
    else:
        checked = NeuralNetwork.from_dict(model).to_dict()
    return _save("models", name, {"model": checked})


def _save(kind: str, name: str, payload: dict) -> dict:
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 80:
        raise ValueError("Name must contain 1 to 80 characters")
    identifier = uuid.uuid4().hex
    from datetime import datetime, timezone
    record = {"id": identifier, "name": name.strip(),
              "created": datetime.now(timezone.utc).isoformat(), **payload}
    path = _directory(kind) / f"{identifier}.json"
    path.write_text(json.dumps(record, allow_nan=False), encoding="utf-8")
    return {"id": identifier, "name": record["name"], "created": record["created"]}


def load_item(kind: str, identifier: str) -> dict:
    path = _directory(kind) / f"{_safe_id(identifier)}.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError("Library item not found") from error
    return data


def delete_item(kind: str, identifier: str) -> None:
    path = _directory(kind) / f"{_safe_id(identifier)}.json"
    try:
        path.unlink()
    except FileNotFoundError as error:
        raise ValueError("Library item not found") from error
