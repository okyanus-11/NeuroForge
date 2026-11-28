"""Activation functions and their derivatives."""

import math


def activate(name: str, value: float) -> float:
    """Apply an activation function to one value."""
    if name == "sigmoid":
        value = max(-60.0, min(60.0, value))
        return 1.0 / (1.0 + math.exp(-value))
    if name == "tanh":
        return math.tanh(value)
    if name == "relu":
        return max(0.0, value)
    if name == "linear":
        return value
    raise ValueError(f"Unsupported activation: {name}")


def derivative(name: str, pre_activation: float, output: float) -> float:
    """Derivative of an activation, using its pre-activation and output."""
    if name == "sigmoid":
        return output * (1.0 - output)
    if name == "tanh":
        return 1.0 - output * output
    if name == "relu":
        return 1.0 if pre_activation > 0.0 else 0.0
    if name == "linear":
        return 1.0
    raise ValueError(f"Unsupported activation: {name}")


SUPPORTED_ACTIVATIONS = ("sigmoid", "tanh", "relu", "linear")
