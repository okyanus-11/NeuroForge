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
