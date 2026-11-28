"""Small datasets and validation helpers used in NeuroForge experiments."""

import math
from typing import Sequence

XOR_INPUTS = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
XOR_TARGETS = [[0.0], [1.0], [1.0], [0.0]]

AND_INPUTS = XOR_INPUTS
AND_TARGETS = [[0.0], [0.0], [0.0], [1.0]]

OR_INPUTS = XOR_INPUTS
OR_TARGETS = [[0.0], [1.0], [1.0], [1.0]]


def validate_binary_dataset(
    inputs: Sequence[Sequence[float]],
    targets: Sequence[Sequence[float]],
) -> tuple[list[list[float]], list[list[float]]]:
    """Validate a two-feature, one-binary-target classification dataset."""
    if (
        not isinstance(inputs, (list, tuple))
        or not isinstance(targets, (list, tuple))
        or not 2 <= len(inputs) <= 2_000
        or len(inputs) != len(targets)
    ):
        raise ValueError("Custom data must contain 2 to 2000 matching rows")

    checked_inputs = []
    checked_targets = []
    for input_row, target_row in zip(inputs, targets):
        if not isinstance(input_row, (list, tuple)) or len(input_row) != 2:
            raise ValueError("Each row must contain exactly two input values")
        if not isinstance(target_row, (list, tuple)) or len(target_row) != 1:
            raise ValueError("Each row must contain exactly one target")
        try:
            input_values = [float(value) for value in input_row]
            target_values = [float(value) for value in target_row]
        except (TypeError, ValueError) as error:
            raise ValueError("Dataset values must be numbers") from error
        if not all(math.isfinite(value) for value in input_values + target_values):
            raise ValueError("Dataset values must be finite numbers")
        if target_values[0] not in (0.0, 1.0):
            raise ValueError("Binary classification targets must be 0 or 1")
        checked_inputs.append(input_values)
        checked_targets.append(target_values)

    return checked_inputs, checked_targets


def classification_metrics(targets: Sequence[float], predictions: Sequence[float], threshold: float = 0.5) -> dict:
    """Calculate binary-classification metrics and confusion counts."""
    if len(targets) == 0 or len(targets) != len(predictions):
        raise ValueError("Targets and predictions must be non-empty and equally sized")
    if not math.isfinite(float(threshold)) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1")
    expected = [float(value) for value in targets]
    actual = [float(value) for value in predictions]
    if not all(math.isfinite(value) and value in (0.0, 1.0) for value in expected):
        raise ValueError("Targets must contain only finite binary values")
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in actual):
        raise ValueError("Predictions must be finite probabilities between 0 and 1")
    truth = [value >= 0.5 for value in expected]
    guessed = [value >= threshold for value in actual]
    tp = sum(a and p for a, p in zip(truth, guessed))
    tn = sum((not a) and (not p) for a, p in zip(truth, guessed))
    fp = sum((not a) and p for a, p in zip(truth, guessed))
    fn = sum(a and (not p) for a, p in zip(truth, guessed))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / len(expected),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
    }


def split_binary_dataset(inputs, targets, validation_fraction=0.15, test_fraction=0.15, seed=7):
    """Deterministically split rows into train, validation, and test partitions."""
    import random
    if len(inputs) != len(targets) or len(inputs) < 10:
        raise ValueError("At least 10 matching rows are required for a three-way split")
    if not (0 < validation_fraction < 1 and 0 < test_fraction < 1
            and validation_fraction + test_fraction < 1):
        raise ValueError("Validation and test fractions must be positive and sum to less than 1")
    indices = list(range(len(inputs)))
    random.Random(seed).shuffle(indices)
    test_count = max(1, round(len(indices) * test_fraction))
    validation_count = max(1, round(len(indices) * validation_fraction))
    train_count = len(indices) - test_count - validation_count
    if train_count < 2:
        raise ValueError("Dataset is too small for the requested split")
    def partition(selected):
        return ([inputs[i] for i in selected], [targets[i] for i in selected])
    return {
        "train": partition(indices[:train_count]),
        "validation": partition(indices[train_count:train_count + validation_count]),
        "test": partition(indices[train_count + validation_count:]),
    }


def make_synthetic_dataset(kind, count=200, seed=11):
    """Generate deterministic two-feature binary datasets for visual experiments."""
    import random
    if kind not in ("circles", "diagonal"):
        raise ValueError("Synthetic dataset must be circles or diagonal")
    rng = random.Random(seed)
    inputs, targets = [], []
    for _ in range(count):
        x, y = rng.random(), rng.random()
        if kind == "circles":
            target = 1.0 if (x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.22 ** 2 else 0.0
        else:
            target = 1.0 if x + y >= 1.0 else 0.0
        inputs.append([x, y])
        targets.append([target])
    return inputs, targets
