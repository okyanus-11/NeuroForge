"""Regression data validation and evaluation helpers."""

from __future__ import annotations

import math
import random


def validate_regression_dataset(inputs, targets):
    """Validate a finite two-feature, one-continuous-target dataset."""
    if not isinstance(inputs, (list, tuple)) or not isinstance(targets, (list, tuple)):
        raise ValueError("Inputs and targets must be lists")
    if not 10 <= len(inputs) <= 2000 or len(inputs) != len(targets):
        raise ValueError("Regression data must contain 10 to 2000 matching rows")
    checked_x, checked_y = [], []
    for row, target in zip(inputs, targets):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("Each input row must contain exactly two features")
        if isinstance(target, (list, tuple)):
            if len(target) != 1:
                raise ValueError("Each target row must contain one value")
            target = target[0]
        values = [float(value) for value in row]
        answer = float(target)
        if not all(math.isfinite(value) for value in values + [answer]):
            raise ValueError("Regression values must be finite numbers")
        checked_x.append(values)
        checked_y.append([answer])
    return checked_x, checked_y


def regression_metrics(targets, predictions):
    """Calculate MAE, MSE, RMSE, and coefficient of determination."""
    actual = [float(row[0] if isinstance(row, (list, tuple)) else row) for row in targets]
    guessed = [float(row[0] if isinstance(row, (list, tuple)) else row) for row in predictions]
    if not actual or len(actual) != len(guessed):
        raise ValueError("Targets and predictions must be non-empty and equally sized")
    if not all(math.isfinite(v) for v in actual + guessed):
        raise ValueError("Regression values must be finite")
    errors = [prediction - target for target, prediction in zip(actual, guessed)]
    mse = sum(error * error for error in errors) / len(errors)
    mae = sum(abs(error) for error in errors) / len(errors)
    mean = sum(actual) / len(actual)
    total = sum((value - mean) ** 2 for value in actual)
    residual = sum(error * error for error in errors)
    r2 = 1.0 - residual / total if total > 0 else (1.0 if residual == 0 else 0.0)
    return {"mae": mae, "mse": mse, "rmse": math.sqrt(mse),
            "r2": r2, "sample_count": len(actual)}


def split_regression_dataset(inputs, targets, seed=7):
    """Reproducibly split a regression dataset into 70/15/15 partitions."""
    if len(inputs) != len(targets) or len(inputs) < 10:
        raise ValueError("At least 10 matching rows are required")
    indices = list(range(len(inputs)))
    random.Random(seed).shuffle(indices)
    test_count = max(1, round(len(indices) * 0.15))
    validation_count = max(1, round(len(indices) * 0.15))
    train_count = len(indices) - test_count - validation_count
    if train_count < 2:
        raise ValueError("Dataset is too small for a three-way split")
    def part(selected):
        return ([inputs[i] for i in selected], [targets[i] for i in selected])
    return {"train": part(indices[:train_count]),
            "validation": part(indices[train_count:train_count + validation_count]),
            "test": part(indices[train_count + validation_count:])}
