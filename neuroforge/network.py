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
        optimizer: str = "sgd",
        loss: str = "mse",
        l2: float = 0.0,
        residual: bool = False,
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

        if not isinstance(residual, bool):
            raise ValueError("residual must be a boolean")
        self.residual = residual
        self.layer_sizes = list(layer_sizes)
        self.activations = list(activations)
        if optimizer not in ("sgd", "momentum", "adam"):
            raise ValueError("optimizer must be sgd, momentum, or adam")
        if loss not in ("mse", "binary_cross_entropy"):
            raise ValueError("loss must be mse or binary_cross_entropy")
        self.learning_rate = float(learning_rate)
        self.optimizer = optimizer
        if not math.isfinite(float(l2)) or l2 < 0:
            raise ValueError("l2 must be a finite non-negative number")
        self.loss_name = loss
        self.l2 = float(l2)
        self._step = 0
        self._velocity_w = []
        self._velocity_b = []
        self._moment_w = []
        self._moment_b = []
        self._variance_w = []
        self._variance_b = []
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
            "optimizer": self.optimizer,
            "loss": self.loss_name,
            "l2": self.l2,
            "residual": self.residual,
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
            optimizer=data.get("optimizer", "sgd"),
            loss=data.get("loss", "mse"),
            l2=data.get("l2", 0.0),
            residual=data.get("residual", False),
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

        for layer_index, (layer_weights, layer_biases, activation_name) in enumerate(zip(
            self.weights, self.biases, self.activations
        )):
            previous = values[-1]
            z_values = [
                sum(weight * value for weight, value in zip(row, previous)) + bias
                + (previous[neuron] if self.residual and layer_index < len(self.weights) - 1
                   and len(previous) == len(layer_weights) else 0.0)
                for neuron, (row, bias) in enumerate(zip(layer_weights, layer_biases))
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
                "skip_connection": bool(self.residual and index < len(self.weights)
                    and self.layer_sizes[index - 1] == self.layer_sizes[index]),
            })
        return trace

    def learn_step_trace(self, inputs: Vector, targets: Vector) -> dict:
        """Perform one optimizer-aware training step and explain its gradients."""
        if len(targets) != self.layer_sizes[-1]:
            raise ValueError(f"Expected {self.layer_sizes[-1]} targets, received {len(targets)}")
        values, z_values = self._forward(inputs)
        expected = [float(value) for value in targets]
        prediction = values[-1]
        if self.loss_name == "binary_cross_entropy":
            if self.activations[-1] != "sigmoid":
                raise ValueError("Binary cross-entropy requires a sigmoid output activation")
            if any(value < 0 or value > 1 for value in expected):
                raise ValueError("Binary cross-entropy targets must be between 0 and 1")
        loss = self._loss(prediction, expected)
        output_count = len(expected)
        deltas: list[list[float]] = [[] for _ in self.weights]
        last = len(self.weights) - 1
        if self.loss_name == "binary_cross_entropy":
            deltas[last] = [(a - y) / output_count for a, y in zip(prediction, expected)]
        else:
            deltas[last] = [
                (2.0 / output_count) * (a - y) * derivative(self.activations[last], z, a)
                for a, y, z in zip(prediction, expected, z_values[last])
            ]
        for layer_index in range(last - 1, -1, -1):
            next_weights, next_delta = self.weights[layer_index + 1], deltas[layer_index + 1]
            current_delta = []
            for neuron_index, z in enumerate(z_values[layer_index]):
                downstream = sum(next_weights[n][neuron_index] * next_delta[n] for n in range(len(next_delta)))
                if self.residual and layer_index + 1 < last and self.layer_sizes[layer_index + 1] == self.layer_sizes[layer_index + 2]:
                    downstream += next_delta[neuron_index]
                output = values[layer_index + 1][neuron_index]
                current_delta.append(downstream * derivative(self.activations[layer_index], z, output))
            deltas[layer_index] = current_delta

        gradients_w, gradients_b, layers = [], [], []
        for layer_index, layer_delta in enumerate(deltas):
            previous = values[layer_index]
            layer_gradients = []
            neurons = []
            for neuron_index, delta in enumerate(layer_delta):
                gradients = [delta * value for value in previous]
                layer_gradients.append(gradients)
                neurons.append({
                    "neuron": neuron_index + 1,
                    "error_signal": delta,
                    "weight_gradients": gradients,
                    "weights_before": self.weights[layer_index][neuron_index][:],
                    "bias_before": self.biases[layer_index][neuron_index],
                })
            gradients_w.append(layer_gradients)
            gradients_b.append(layer_delta[:])
            layers.append({"layer": layer_index + 1, "neurons": neurons})

        self._apply_gradients(gradients_w, gradients_b)
        for layer_index, layer in enumerate(layers):
            for neuron in layer["neurons"]:
                index = neuron["neuron"] - 1
                neuron["weights_after"] = self.weights[layer_index][index][:]
                neuron["bias_after"] = self.biases[layer_index][index]
        return {
            "loss": loss,
            "prediction_before": prediction[:],
            "target": expected,
            "learning_rate": self.learning_rate,
            "optimizer": self.optimizer,
            "loss_function": self.loss_name,
            "layers": layers,
            "model": self.to_dict(),
        }

    def _loss(self, prediction, expected):
        if self.loss_name == "binary_cross_entropy":
            epsilon = 1e-12
            return -sum(
                target * math.log(max(epsilon, min(1 - epsilon, actual)))
                + (1 - target) * math.log(max(epsilon, min(1 - epsilon, 1 - actual)))
                for actual, target in zip(prediction, expected)
            ) / len(expected)
        return sum((actual - target) ** 2 for actual, target in zip(prediction, expected)) / len(expected)

    def _apply_gradients(self, gradients_w, gradients_b):
        self._step += 1
        beta1, beta2, epsilon = 0.9, 0.999, 1e-8
        if not self._velocity_w:
            def zeros_w():
                return [[[0.0 for _ in row] for row in layer] for layer in self.weights]
            def zeros_b():
                return [[0.0 for _ in row] for row in self.biases]
            self._velocity_w, self._moment_w, self._variance_w = zeros_w(), zeros_w(), zeros_w()
            self._velocity_b, self._moment_b, self._variance_b = zeros_b(), zeros_b(), zeros_b()
        for li, layer in enumerate(self.weights):
            for ni, row in enumerate(layer):
                for wi, _ in enumerate(row):
                    grad = gradients_w[li][ni][wi]
                    if self.optimizer == "sgd":
                        update = grad
                    elif self.optimizer == "momentum":
                        value = 0.9 * self._velocity_w[li][ni][wi] + grad
                        self._velocity_w[li][ni][wi] = value
                        update = value
                    else:
                        m = beta1 * self._moment_w[li][ni][wi] + (1-beta1) * grad
                        v = beta2 * self._variance_w[li][ni][wi] + (1-beta2) * grad * grad
                        self._moment_w[li][ni][wi], self._variance_w[li][ni][wi] = m, v
                        update = (m / (1-beta1**self._step)) / (math.sqrt(v / (1-beta2**self._step)) + epsilon)
                    row[wi] -= self.learning_rate * update
            for ni, bias in enumerate(self.biases[li]):
                grad = gradients_b[li][ni]
                if self.optimizer == "sgd":
                    update = grad
                elif self.optimizer == "momentum":
                    value = 0.9 * self._velocity_b[li][ni] + grad
                    self._velocity_b[li][ni] = value
                    update = value
                else:
                    m = beta1 * self._moment_b[li][ni] + (1-beta1) * grad
                    v = beta2 * self._variance_b[li][ni] + (1-beta2) * grad * grad
                    self._moment_b[li][ni], self._variance_b[li][ni] = m, v
                    update = (m / (1-beta1**self._step)) / (math.sqrt(v / (1-beta2**self._step)) + epsilon)
                self.biases[li][ni] = bias - self.learning_rate * update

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
        if self.loss_name == "binary_cross_entropy":
            if self.activations[-1] != "sigmoid":
                raise ValueError("Binary cross-entropy requires a sigmoid output activation")
            if any(value < 0 or value > 1 for value in expected):
                raise ValueError("Binary cross-entropy targets must be between 0 and 1")
        loss = self._loss(prediction, expected)

        deltas: list[list[float]] = [[] for _ in self.weights]
        last = len(self.weights) - 1
        if self.loss_name == "binary_cross_entropy":
            deltas[last] = [(actual - target) / output_count for actual, target in zip(prediction, expected)]
        else:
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
                if (
                    self.residual
                    and layer_index + 1 < last
                    and self.layer_sizes[layer_index + 1] == self.layer_sizes[layer_index + 2]
                ):
                    downstream += next_delta[neuron_index]
                output = values[layer_index + 1][neuron_index]
                current_delta.append(
                    downstream * derivative(self.activations[layer_index], z, output)
                )
            deltas[layer_index] = current_delta

        gradients_w = []
        gradients_b = []
        for layer_index, layer_delta in enumerate(deltas):
            previous = values[layer_index]
            gradients_w.append([[delta * value for value in previous] for delta in layer_delta])
            gradients_b.append(layer_delta[:])
        self._apply_gradients(gradients_w, gradients_b)
        return loss

    def _sample_gradients(self, inputs: Vector, targets: Vector):
        """Return loss and un-applied gradients for one sample."""
        if len(targets) != self.layer_sizes[-1]:
            raise ValueError(f"Expected {self.layer_sizes[-1]} targets, received {len(targets)}")
        values, z_values = self._forward(inputs)
        expected = [float(value) for value in targets]
        prediction = values[-1]
        if self.loss_name == "binary_cross_entropy":
            if self.activations[-1] != "sigmoid":
                raise ValueError("Binary cross-entropy requires a sigmoid output activation")
            if any(value < 0 or value > 1 for value in expected):
                raise ValueError("Binary cross-entropy targets must be between 0 and 1")
        loss = self._loss(prediction, expected)
        count = len(expected)
        deltas = [[] for _ in self.weights]
        last = len(self.weights) - 1
        if self.loss_name == "binary_cross_entropy":
            deltas[last] = [(a-y)/count for a,y in zip(prediction,expected)]
        else:
            deltas[last] = [
                (2.0/count)*(a-y)*derivative(self.activations[last],z,a)
                for a,y,z in zip(prediction,expected,z_values[last])
            ]
        for li in range(last-1,-1,-1):
            current=[]
            for ni,z in enumerate(z_values[li]):
                downstream=sum(self.weights[li+1][n][ni]*deltas[li+1][n] for n in range(len(deltas[li+1])))
                if self.residual and li + 1 < last and self.layer_sizes[li + 1] == self.layer_sizes[li + 2]:
                    downstream += deltas[li + 1][ni]
                current.append(downstream*derivative(self.activations[li],z,values[li+1][ni]))
            deltas[li]=current
        gw=[]; gb=[]
        for li, layer_delta in enumerate(deltas):
            previous=values[li]
            gw.append([[delta*value for value in previous] for delta in layer_delta])
            gb.append(layer_delta[:])
        return loss,gw,gb

    def train(
        self,
        inputs: Sequence[Vector],
        targets: Sequence[Vector],
        epochs: int = 1_000,
        shuffle: bool = True,
        batch_size: int = 1,
    ) -> list[float]:
        """Train with mini-batch gradient descent and optional L2 weight decay."""
        if not inputs or len(inputs) != len(targets):
            raise ValueError("inputs and targets must be non-empty and equally sized")
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        if not isinstance(batch_size,int) or not 1 <= batch_size <= len(inputs):
            raise ValueError("batch_size must be between 1 and the dataset size")

        indices=list(range(len(inputs)))
        history=[]
        for _ in range(epochs):
            if shuffle:
                self._random.shuffle(indices)
            epoch_loss=0.0
            for start in range(0,len(indices),batch_size):
                batch=indices[start:start+batch_size]
                sum_w=[[[0.0 for _ in row] for row in layer] for layer in self.weights]
                sum_b=[[0.0 for _ in row] for row in self.biases]
                for index in batch:
                    loss,gw,gb=self._sample_gradients(inputs[index],targets[index])
                    epoch_loss+=loss
                    for li in range(len(sum_w)):
                        for ni in range(len(sum_w[li])):
                            sum_b[li][ni]+=gb[li][ni]
                            for wi in range(len(sum_w[li][ni])):
                                sum_w[li][ni][wi]+=gw[li][ni][wi]
                scale=1.0/len(batch)
                for li in range(len(sum_w)):
                    for ni,row in enumerate(sum_w[li]):
                        for wi in range(len(row)):
                            row[wi]=row[wi]*scale+self.l2*self.weights[li][ni][wi]
                    sum_b[li]=[value*scale for value in sum_b[li]]
                self._apply_gradients(sum_w,sum_b)
            history.append(epoch_loss/len(indices))
        return history
