"""A small fully connected neural network implemented with pure Python."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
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
        if not math.isfinite(float(learning_rate)) or learning_rate <= 0:
            raise ValueError("learning_rate must be a finite positive number")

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

    def to_dict(self) -> dict:
        """Return a JSON-serializable snapshot of this trained network."""
        return {
            "format": "neuroforge-model",
            "version": 1,
            "layer_sizes": self.layer_sizes[:],
            "activations": self.activations[:],
            "learning_rate": self.learning_rate,
            "weights": self.weights,
            "biases": self.biases,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "NeuralNetwork":
        """Restore a network from a validated model dictionary."""
        if not isinstance(data, dict) or data.get("format") != "neuroforge-model":
            raise ValueError("Not a NeuroForge model file")
        if data.get("version") != 1:
            raise ValueError("Unsupported NeuroForge model version")

        network = cls(
            layer_sizes=data.get("layer_sizes", []),
            activations=data.get("activations"),
            learning_rate=data.get("learning_rate", 0.5),
            seed=0,
        )
        weights = data.get("weights")
        biases = data.get("biases")
        if not isinstance(weights, list) or not isinstance(biases, list):
            raise ValueError("Model weights and biases must be lists")
        if len(weights) != len(network.layer_sizes) - 1 or len(biases) != len(weights):
            raise ValueError("Model layer data does not match its architecture")

        checked_weights = []
        checked_biases = []
        for index, (matrix, bias_row) in enumerate(zip(weights, biases)):
            fan_in = network.layer_sizes[index]
            fan_out = network.layer_sizes[index + 1]
            if not isinstance(matrix, list) or len(matrix) != fan_out:
                raise ValueError("Invalid weight matrix shape")
            if not isinstance(bias_row, list) or len(bias_row) != fan_out:
                raise ValueError("Invalid bias vector shape")
            layer_matrix = []
            for row in matrix:
                if not isinstance(row, list) or len(row) != fan_in:
                    raise ValueError("Invalid weight row shape")
                values = [float(value) for value in row]
                if not all(math.isfinite(value) for value in values):
                    raise ValueError("Model parameters must be finite numbers")
                layer_matrix.append(values)
            layer_biases = [float(value) for value in bias_row]
            if not all(math.isfinite(value) for value in layer_biases):
                raise ValueError("Model parameters must be finite numbers")
            checked_weights.append(layer_matrix)
            checked_biases.append(layer_biases)

        network.weights = checked_weights
        network.biases = checked_biases
        return network

    def save(self, path: str | Path) -> None:
        """Save the model as a portable, human-readable JSON file."""
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "NeuralNetwork":
        """Load a model previously written with save()."""
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Could not read NeuroForge model: {error}") from error
        return cls.from_dict(data)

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

    def forward_trace(self, inputs: Vector) -> list[dict]:
        """Explain each layer's weighted sums and activation outputs."""
        values, pre_activations = self._forward(inputs)
        trace = [{
            "index": 0,
            "kind": "input",
            "activation": "identity",
            "values": values[0][:],
        }]
        for index, (z_values, outputs, activation_name) in enumerate(
            zip(pre_activations, values[1:], self.activations), start=1
        ):
            trace.append({
                "index": index,
                "kind": "output" if index == len(self.weights) else "hidden",
                "activation": activation_name,
                "weighted_sums": z_values[:],
                "values": outputs[:],
            })
        return trace

    def learn_step_trace(self, inputs: Vector, targets: Vector) -> dict:
        """Perform one training step and explain the error signals and updates."""
        if len(targets) != self.layer_sizes[-1]:
            raise ValueError(
                f"Expected {self.layer_sizes[-1]} targets, received {len(targets)}"
            )
        values, z_values = self._forward(inputs)
        expected = [float(value) for value in targets]
        prediction = values[-1]
        output_count = len(expected)
        loss = sum((actual - target) ** 2 for actual, target in zip(prediction, expected)) / output_count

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

        layers = []
        for layer_index, layer_delta in enumerate(deltas):
            previous = values[layer_index]
            neurons = []
            for neuron_index, delta in enumerate(layer_delta):
                before = self.weights[layer_index][neuron_index][:]
                bias_before = self.biases[layer_index][neuron_index]
                gradients = [delta * input_value for input_value in previous]
                for input_index, gradient in enumerate(gradients):
                    self.weights[layer_index][neuron_index][input_index] -= self.learning_rate * gradient
                self.biases[layer_index][neuron_index] -= self.learning_rate * delta
                neurons.append({
                    "neuron": neuron_index + 1,
                    "error_signal": delta,
                    "weight_gradients": gradients,
                    "weights_before": before,
                    "weights_after": self.weights[layer_index][neuron_index][:],
                    "bias_before": bias_before,
                    "bias_after": self.biases[layer_index][neuron_index],
                })
            layers.append({"layer": layer_index + 1, "neurons": neurons})

        return {
            "loss": loss,
            "prediction_before": prediction[:],
            "target": expected,
            "learning_rate": self.learning_rate,
            "layers": layers,
            "model": self.to_dict(),
        }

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
