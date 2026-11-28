"""A compact softmax classifier for multi-class educational experiments."""

from __future__ import annotations

import math
import random

from .activations import activate, derivative


class MultiClassNetwork:
    """Dense MLP with a softmax output and categorical cross-entropy."""

    def __init__(self, layer_sizes, activation="tanh", learning_rate=0.05, seed=7):
        if len(layer_sizes) < 2 or any(not isinstance(n, int) or n < 1 for n in layer_sizes):
            raise ValueError("Architecture must contain positive layer sizes")
        if layer_sizes[-1] < 3:
            raise ValueError("Multi-class models need at least three output classes")
        if activation not in ("sigmoid", "tanh", "relu"):
            raise ValueError("Hidden activation must be sigmoid, tanh, or relu")
        if not math.isfinite(float(learning_rate)) or not 0.0001 <= learning_rate <= 2:
            raise ValueError("Learning rate must be between 0.0001 and 2")
        self.layer_sizes = list(layer_sizes)
        self.activation = activation
        self.learning_rate = float(learning_rate)
        self.rng = random.Random(seed)
        self.weights, self.biases = [], []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            limit = math.sqrt(6 / (fan_in + fan_out))
            self.weights.append([[self.rng.uniform(-limit, limit) for _ in range(fan_in)]
                                 for _ in range(fan_out)])
            self.biases.append([0.0] * fan_out)

    def _forward(self, inputs):
        if len(inputs) != self.layer_sizes[0]:
            raise ValueError(f"Expected {self.layer_sizes[0]} input features")
        values = [[float(v) for v in inputs]]
        zs = []
        for index, (matrix, biases) in enumerate(zip(self.weights, self.biases)):
            z = [sum(w * x for w, x in zip(row, values[-1])) + b
                 for row, b in zip(matrix, biases)]
            zs.append(z)
            if index == len(self.weights) - 1:
                peak = max(z)
                exps = [math.exp(max(-60.0, value - peak)) for value in z]
                total = sum(exps)
                output = [value / total for value in exps]
            else:
                output = [activate(self.activation, value) for value in z]
            values.append(output)
        return values, zs

    def predict(self, inputs):
        return self._forward(inputs)[0][-1]

    def train(self, inputs, targets, epochs=1000):
        if not inputs or len(inputs) != len(targets):
            raise ValueError("Inputs and targets must be non-empty and equally sized")
        if not 1 <= epochs <= 20000:
            raise ValueError("Epochs must be between 1 and 20000")
        history = []
        indices = list(range(len(inputs)))
        for _ in range(epochs):
            self.rng.shuffle(indices)
            total_loss = 0.0
            for index in indices:
                values, zs = self._forward(inputs[index])
                target = targets[index]
                if len(target) != self.layer_sizes[-1] or abs(sum(target) - 1.0) > 1e-6:
                    raise ValueError("Targets must be one-hot vectors matching the class count")
                prediction = values[-1]
                total_loss += -sum(t * math.log(max(p, 1e-12))
                                   for t, p in zip(target, prediction))
                deltas = [[] for _ in self.weights]
                deltas[-1] = [p - t for p, t in zip(prediction, target)]
                for layer in range(len(self.weights) - 2, -1, -1):
                    next_delta = deltas[layer + 1]
                    current = []
                    for neuron, z in enumerate(zs[layer]):
                        downstream = sum(self.weights[layer + 1][k][neuron] * next_delta[k]
                                         for k in range(len(next_delta)))
                        current.append(downstream * derivative(
                            self.activation, z, values[layer + 1][neuron]))
                    deltas[layer] = current
                for layer, delta in enumerate(deltas):
                    previous = values[layer]
                    for neuron, signal in enumerate(delta):
                        for feature, value in enumerate(previous):
                            self.weights[layer][neuron][feature] -= self.learning_rate * signal * value
                        self.biases[layer][neuron] -= self.learning_rate * signal
            history.append(total_loss / len(inputs))
        return history


    @classmethod
    def from_dict(cls, data):
        """Restore a multi-class model after validating every parameter shape."""
        if not isinstance(data, dict) or data.get("format") != "neuroforge-multiclass" or data.get("version") != 1:
            raise ValueError("Not a supported NeuroForge multi-class model")
        network = cls(data.get("layer_sizes", []), data.get("activation", "tanh"),
                      data.get("learning_rate", 0.05), seed=0)
        weights, biases = data.get("weights"), data.get("biases")
        if not isinstance(weights, list) or not isinstance(biases, list) or len(weights) != len(network.layer_sizes)-1 or len(biases) != len(weights):
            raise ValueError("Invalid multi-class model layer data")
        checked_w, checked_b = [], []
        for index, (matrix, bias_row) in enumerate(zip(weights, biases)):
            fan_in, fan_out = network.layer_sizes[index:index+2]
            if not isinstance(matrix, list) or len(matrix) != fan_out or not isinstance(bias_row, list) or len(bias_row) != fan_out:
                raise ValueError("Invalid multi-class model shape")
            rows = []
            for row in matrix:
                if not isinstance(row, list) or len(row) != fan_in:
                    raise ValueError("Invalid multi-class weight row")
                values = [float(v) for v in row]
                if not all(math.isfinite(v) for v in values):
                    raise ValueError("Model parameters must be finite")
                rows.append(values)
            biases_checked = [float(v) for v in bias_row]
            if not all(math.isfinite(v) for v in biases_checked):
                raise ValueError("Model parameters must be finite")
            checked_w.append(rows)
            checked_b.append(biases_checked)
        network.weights, network.biases = checked_w, checked_b
        network.class_labels = data.get("class_labels", list(range(network.layer_sizes[-1])))
        if not isinstance(network.class_labels, list) or len(network.class_labels) != network.layer_sizes[-1]:
            raise ValueError("Invalid multi-class label mapping")
        return network

    def to_dict(self):
        return {"format": "neuroforge-multiclass", "version": 1,
                "layer_sizes": self.layer_sizes, "activation": self.activation,
                "learning_rate": self.learning_rate,
                "class_labels": getattr(self, "class_labels", list(range(self.layer_sizes[-1]))),
                "weights": self.weights, "biases": self.biases}
