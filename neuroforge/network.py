"""A small fully connected neural network implemented with pure Python."""

from __future__ import annotations

import random
from typing import Sequence

from .activations import SUPPORTED_ACTIVATIONS, activate, derivative

Vector = Sequence[float]


class NeuralNetwork:
    """Dense feed-forward network trained with backpropagation and SGD."""

    def __init__(
        self,
        layer_sizes: Sequence[int],
        activations: Sequence[str] | None = None,
        learning_rate: float = 0.5,
        seed: int | None = None,
    ) -> None:
        if len(layer_sizes) < 2 or any(
            not isinstance(size, int) or size <= 0 for size in layer_sizes
        ):
            raise ValueError("layer_sizes must contain at least two positive integers")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

        if activations is None:
            activations = ["sigmoid"] * (len(layer_sizes) - 1)
        if len(activations) != len(layer_sizes) - 1:
            raise ValueError("Provide one activation for each non-input layer")
        invalid = set(activations) - set(SUPPORTED_ACTIVATIONS)
        if invalid:
            raise ValueError(f"Unsupported activations: {sorted(invalid)}")

        self.layer_sizes = list(layer_sizes)
        self.activations = list(activations)
        self.learning_rate = float(learning_rate)
        self._random = random.Random(seed)

        self.weights: list[list[list[float]]] = []
        self.biases: list[list[float]] = []
        for fan_in, fan_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            limit = (6.0 / (fan_in + fan_out)) ** 0.5
            self.weights.append([
                [self._random.uniform(-limit, limit) for _ in range(fan_in)]
                for _ in range(fan_out)
            ])
            self.biases.append([0.0 for _ in range(fan_out)])

    def _forward(self, inputs: Vector) -> tuple[list[list[float]], list[list[float]]]:
        if len(inputs) != self.layer_sizes[0]:
            raise ValueError(
                f"Expected {self.layer_sizes[0]} inputs, received {len(inputs)}"
            )
        values = [[float(value) for value in inputs]]
        pre_activations: list[list[float]] = []

        for layer_weights, layer_biases, activation_name in zip(
            self.weights, self.biases, self.activations
        ):
            previous = values[-1]
            z_values = [
                sum(weight * value for weight, value in zip(row, previous)) + bias
                for row, bias in zip(layer_weights, layer_biases)
            ]
            pre_activations.append(z_values)
            values.append([activate(activation_name, z) for z in z_values])

        return values, pre_activations

    def predict(self, inputs: Vector) -> list[float]:
        """Return the network output for one input sample."""
        values, _ = self._forward(inputs)
        return values[-1][:]

    def train_sample(self, inputs: Vector, targets: Vector) -> float:
        """Train on one sample and return its mean squared error."""
        if len(targets) != self.layer_sizes[-1]:
            raise ValueError(
                f"Expected {self.layer_sizes[-1]} targets, received {len(targets)}"
            )

        values, z_values = self._forward(inputs)
        prediction = values[-1]
        expected = [float(value) for value in targets]
        output_count = len(expected)
        loss = sum(
            (actual - target) ** 2
            for actual, target in zip(prediction, expected)
        ) / output_count

        deltas: list[list[float]] = [[] for _ in self.weights]
        last = len(self.weights) - 1
        deltas[last] = [
            (2.0 / output_count) * (actual - target)
            * derivative(self.activations[last], z, actual)
            for actual, target, z in zip(prediction, expected, z_values[last])
        ]

        for layer_index in range(last - 1, -1, -1):
            next_weights = self.weights[layer_index + 1]
            next_delta = deltas[layer_index + 1]
            current_delta = []
            for neuron_index, z in enumerate(z_values[layer_index]):
                downstream = sum(
                    next_weights[next_neuron][neuron_index] * next_delta[next_neuron]
                    for next_neuron in range(len(next_delta))
                )
                output = values[layer_index + 1][neuron_index]
                current_delta.append(
                    downstream * derivative(self.activations[layer_index], z, output)
                )
            deltas[layer_index] = current_delta

        # Apply updates only after all layer deltas have been calculated.
        for layer_index, layer_delta in enumerate(deltas):
            previous = values[layer_index]
            for neuron_index, delta in enumerate(layer_delta):
                for input_index, input_value in enumerate(previous):
                    self.weights[layer_index][neuron_index][input_index] -= (
                        self.learning_rate * delta * input_value
                    )
                self.biases[layer_index][neuron_index] -= self.learning_rate * delta

        return loss

    def train(
        self,
        inputs: Sequence[Vector],
        targets: Sequence[Vector],
        epochs: int = 1_000,
        shuffle: bool = True,
    ) -> list[float]:
        """Train over a dataset and return mean loss for each epoch."""
        if not inputs or len(inputs) != len(targets):
            raise ValueError("inputs and targets must be non-empty and equally sized")
        if epochs <= 0:
            raise ValueError("epochs must be positive")

        indices = list(range(len(inputs)))
        history: list[float] = []
        for _ in range(epochs):
            if shuffle:
                self._random.shuffle(indices)
            total_loss = 0.0
            for index in indices:
                total_loss += self.train_sample(inputs[index], targets[index])
            history.append(total_loss / len(indices))
        return history
