"""Safe, small JSON-backed storage for user datasets and trained models."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

from .datasets import validate_binary_dataset
from .network import NeuralNetwork
from .multiclass import MultiClassNetwork
from .vision import validate_vision_model

ROOT = Path(__file__).resolve().parent.parent
LIBRARY = ROOT / "data" / "library"
KINDS = {"datasets", "models"}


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
                          "created": data.get("created", "")})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(items, key=lambda item: item["created"], reverse=True)


def save_dataset(name: str, inputs, targets) -> dict:
    checked_x, checked_y = validate_binary_dataset(inputs, targets)
    return _save("datasets", name, {
        "inputs": checked_x, "targets": checked_y,
        "rows": len(checked_x), "features": 2,
    })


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
