"""Serve the NeuroForge browser laboratory using only the Python standard library."""

from __future__ import annotations

import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .datasets import (AND_INPUTS, AND_TARGETS, OR_INPUTS, OR_TARGETS, XOR_INPUTS, XOR_TARGETS, classification_metrics, validate_binary_dataset, split_binary_dataset, make_synthetic_dataset, validate_multiclass_dataset, multiclass_metrics, make_three_class_dataset)
from .activations import SUPPORTED_ACTIVATIONS
from .network import NeuralNetwork
from .multiclass import MultiClassNetwork
from .regression import validate_regression_dataset, regression_metrics, split_regression_dataset
from . import library

ROOT = Path(__file__).resolve().parent.parent
WEB_ROOT = ROOT / "web"
DATASETS = {
    "xor": (XOR_INPUTS, XOR_TARGETS),
    "and": (AND_INPUTS, AND_TARGETS),
    "or": (OR_INPUTS, OR_TARGETS),
    "circles": make_synthetic_dataset("circles"),
    "diagonal": make_synthetic_dataset("diagonal"),
}


class NeuroForgeHandler(BaseHTTPRequestHandler):
    server_version = "NeuroForge/0.1"

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "same-origin")
        self.end_headers()
        self.wfile.write(body)

    def _static(self, path: str) -> None:
        relative = "index.html" if path in ("", "/") else path.lstrip("/")
        target = (WEB_ROOT / relative).resolve()
        if WEB_ROOT.resolve() not in target.parents and target != WEB_ROOT.resolve():
            self.send_error(403)
            return
        if not target.is_file():
            self.send_error(404)
            return
        content_type = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "text/javascript; charset=utf-8",
        }.get(target.suffix, "application/octet-stream")
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            self._json(200, {"status": "ok", "name": "NeuroForge"})
        elif parsed.path == "/api/library":
            self._json(200, {"datasets": library.list_items("datasets"),
                             "models": library.list_items("models"),
                             "experiments": library.list_items("experiments")})
        elif parsed.path == "/api/experiments":
            self._json(200, {"experiments": library.list_items("experiments")})
        elif parsed.path.startswith("/api/experiments/"):
            try:
                identifier = parsed.path.rsplit("/", 1)[1]
                self._json(200, library.load_item("experiments", identifier))
            except ValueError as error:
                self._json(404, {"error": str(error)})
        elif parsed.path.startswith("/api/library/"):
            try:
                parts = parsed.path.strip("/").split("/")
                if len(parts) != 4 or parts[2] not in ("datasets", "models"):
                    raise ValueError("Invalid library path")
                item = library.load_item(parts[2], parts[3])
                self._json(200, item)
            except ValueError as error:
                self._json(404, {"error": str(error)})
        else:
            self._static(parsed.path)

    def do_POST(self) -> None:
        route = urlparse(self.path).path
        if route == "/api/experiment":
            self._experiment()
            return
        if route == "/api/sweep":
            self._sweep()
            return
        if route == "/api/train-multiclass":
            self._train_multiclass()
            return
        if route == "/api/predict-multiclass":
            self._predict_multiclass()
            return
        if route == "/api/train-regression":
            self._train_regression()
            return
        if route == "/api/train-image":
            self._train_image()
            return
        if route == "/api/predict-image":
            self._predict_image()
            return
        if route.startswith("/api/library/"):
            self._library_save(route)
            return
        if route == "/api/predict":
            self._predict()
            return
        if route == "/api/predict-batch":
            self._predict_batch()
            return
        if route == "/api/inspect":
            self._inspect()
            return
        if route == "/api/learn-step":
            self._learn_step()
            return
        if route != "/api/train":
            self._json(404, {"error": "Endpoint not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 262_144:
                raise ValueError("Request body must be between 1 byte and 256 KB")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Request body must be a JSON object")
            dataset_name = payload.get("dataset", "xor")
            if dataset_name not in (*DATASETS, "custom"):
                raise ValueError("Dataset must be xor, and, or, circles, diagonal, or custom")
            hidden_layers = payload.get("hidden_layers")
            if hidden_layers is None:
                hidden_layers = [int(payload.get("hidden_neurons", 4))]
            if (
                not isinstance(hidden_layers, list)
                or not 1 <= len(hidden_layers) <= 5
                or any(not isinstance(size, int) or not 1 <= size <= 32 for size in hidden_layers)
            ):
                raise ValueError("Use 1 to 5 hidden layers, each with 1 to 32 neurons")
            hidden_activation = payload.get("hidden_activation", "sigmoid")
            if hidden_activation not in SUPPORTED_ACTIVATIONS:
                raise ValueError(
                    f"Activation must be one of: {', '.join(SUPPORTED_ACTIVATIONS)}"
                )
            epochs = int(payload.get("epochs", 5000))
            learning_rate = float(payload.get("learning_rate", 0.8))
            optimizer = payload.get("optimizer", "sgd")
            loss_name = payload.get("loss", "mse")
            batch_size = int(payload.get("batch_size", 1))
            l2 = float(payload.get("l2", 0.0))
            if optimizer not in ("sgd", "momentum", "adam"):
                raise ValueError("Optimizer must be sgd, momentum, or adam")
            if loss_name not in ("mse", "binary_cross_entropy"):
                raise ValueError("Loss must be mse or binary_cross_entropy")
            if not 1 <= epochs <= 50_000:
                raise ValueError("Epochs must be between 1 and 50000")
            if not math.isfinite(learning_rate) or not 0.001 <= learning_rate <= 5:
                raise ValueError("Learning rate must be between 0.001 and 5")
            if not math.isfinite(l2) or not 0 <= l2 <= 10:
                raise ValueError("L2 strength must be between 0 and 10")

            if dataset_name == "custom":
                inputs, targets = validate_binary_dataset(
                    payload.get("custom_inputs"),
                    payload.get("custom_targets"),
                )
            else:
                inputs, targets = DATASETS[dataset_name]
            if not 1 <= batch_size <= len(inputs):
                raise ValueError("Batch size must be between 1 and the dataset size")
            if len(inputs) >= 20:
                partitions = split_binary_dataset(inputs, targets, seed=7)
            else:
                partitions = {"train": (inputs, targets), "validation": ([], []), "test": ([], [])}
            train_inputs, train_targets = partitions["train"]
            network = NeuralNetwork(
                [2, *hidden_layers, 1],
                activations=[hidden_activation] * len(hidden_layers) + ["sigmoid"],
                learning_rate=learning_rate,
                seed=7,
                optimizer=optimizer,
                loss=loss_name,
                l2=l2,
                residual=payload.get("residual", False),
            )
            history = network.train(train_inputs, train_targets, epochs=epochs, batch_size=min(batch_size, len(train_inputs)))
            predictions = [network.predict(sample)[0] for sample in train_inputs]
            metrics = classification_metrics([row[0] for row in train_targets], predictions)
            evaluation = {}
            for name in ("train", "validation", "test"):
                part_inputs, part_targets = partitions[name]
                if part_inputs:
                    part_predictions = [network.predict(sample)[0] for sample in part_inputs]
                    evaluation[name] = classification_metrics([row[0] for row in part_targets], part_predictions)
                else:
                    evaluation[name] = None
            stride = max(1, len(history) // 250)
            run = library.save_experiment("Binary · " + dataset_name, "binary",
                {"dataset": dataset_name, "architecture": network.layer_sizes,
                 "optimizer": optimizer, "learning_rate": learning_rate,
                 "loss": loss_name, "epochs": epochs, "batch_size": batch_size, "l2": l2,
                 "residual": network.residual},
                evaluation, history[::stride], model=network.to_dict())
            self._json(200, {
                "experiment_id": run["id"],
                "dataset": dataset_name,
                "architecture": network.layer_sizes,
                "predictions": predictions,
                "inputs": train_inputs,
                "targets": [row[0] for row in train_targets],
                "evaluation": evaluation,
                "split_sizes": {name: len(partitions[name][0]) for name in ("train", "validation", "test")},
                "loss": history[-1],
                "metrics": metrics,
                "history": history[::stride],
                "weights": network.weights,
                "biases": network.biases,
                "model": network.to_dict(),
            })
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self._json(400, {"error": str(error)})



    def _read_json(self, maximum: int = 1_048_576) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > maximum:
            raise ValueError("Invalid request body size")
        payload = json.loads(self.rfile.read(length))
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object")
        return payload

    def _library_save(self, route: str) -> None:
        try:
            payload = self._read_json(maximum=16 * 1024 * 1024)
            if route == "/api/library/datasets":
                item = library.save_dataset(payload.get("name"), payload.get("inputs"),
                                             payload.get("targets"), payload.get("task", "binary"),
                                             payload.get("image_size", 28))
            elif route == "/api/library/models":
                item = library.save_model(payload.get("name"), payload.get("model"))
            else:
                raise ValueError("Unknown library collection")
            self._json(201, item)
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self._json(400, {"error": str(error)})

    def do_DELETE(self) -> None:
        parts = urlparse(self.path).path.strip("/").split("/")
        try:
            if len(parts) == 3 and parts[:2] == ["api", "experiments"]:
                library.delete_item("experiments", parts[2])
            elif len(parts) == 4 and parts[:2] == ["api", "library"]:
                library.delete_item(parts[2], parts[3])
            else:
                raise ValueError("Invalid library path")
            self._json(200, {"deleted": True})
        except ValueError as error:
            self._json(404, {"error": str(error)})

    def _experiment(self) -> None:
        """Compare SGD, Momentum, and Adam on identical data and settings."""
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 262_144:
                raise ValueError("Request body must be between 1 byte and 256 KB")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Request body must be a JSON object")
            dataset_name = payload.get("dataset", "xor")
            if dataset_name == "custom":
                inputs, targets = validate_binary_dataset(payload.get("custom_inputs"), payload.get("custom_targets"))
            elif dataset_name in DATASETS:
                inputs, targets = DATASETS[dataset_name]
            else:
                raise ValueError("Unknown dataset")
            hidden = payload.get("hidden_layers", [4])
            if not isinstance(hidden, list) or not 1 <= len(hidden) <= 5 or any(not isinstance(v, int) or not 1 <= v <= 32 for v in hidden):
                raise ValueError("Invalid hidden-layer configuration")
            epochs = int(payload.get("epochs", 1000))
            batch_size = int(payload.get("batch_size", 1))
            rate = float(payload.get("learning_rate", 0.1))
            l2 = float(payload.get("l2", 0.0))
            loss_name = payload.get("loss", "mse")
            activation = payload.get("hidden_activation", "sigmoid")
            if not 1 <= epochs <= 10000 or not 1 <= batch_size <= len(inputs):
                raise ValueError("Epochs or batch size is outside the supported range")
            if not math.isfinite(rate) or not 0.001 <= rate <= 5 or not math.isfinite(l2) or not 0 <= l2 <= 10:
                raise ValueError("Invalid learning rate or L2 strength")
            if activation not in SUPPORTED_ACTIVATIONS or loss_name not in ("mse", "binary_cross_entropy"):
                raise ValueError("Invalid activation or loss")
            partitions = split_binary_dataset(inputs, targets, seed=7) if len(inputs) >= 20 else {
                "train": (inputs, targets), "validation": ([], []), "test": ([], [])
            }
            train_x, train_y = partitions["train"]
            results = []
            for optimizer in ("sgd", "momentum", "adam"):
                suggested_rate = rate if "learning_rate" in payload else {"sgd": 0.8, "momentum": 0.1, "adam": 0.03}[optimizer]
                model = NeuralNetwork([2, *hidden, 1],
                    activations=[activation] * len(hidden) + ["sigmoid"],
                    learning_rate=suggested_rate, seed=7, optimizer=optimizer,
                    loss=loss_name, l2=l2, residual=payload.get("residual", False))
                history = model.train(train_x, train_y, epochs=epochs, batch_size=min(batch_size, len(train_x)))
                scored = {}
                for name in ("train", "validation", "test"):
                    part_x, part_y = partitions[name]
                    if part_x:
                        probs = [model.predict(row)[0] for row in part_x]
                        scored[name] = classification_metrics([row[0] for row in part_y], probs)
                    else:
                        scored[name] = None
                results.append({"optimizer": optimizer, "learning_rate": suggested_rate,
                    "final_loss": history[-1], "metrics": scored, "model": model.to_dict()})
            run = library.save_experiment("Optimizer comparison · " + dataset_name, "optimizer_comparison",
                {"dataset": dataset_name, "architecture": [2, *hidden, 1],
                 "epochs": epochs, "batch_size": batch_size, "learning_rate": rate,
                 "loss": loss_name, "residual": payload.get("residual", False)},
                {"results": [{key: value for key, value in item.items() if key != "model"}
                             for item in results]})
            self._json(200, {"experiment_id": run["id"], "results": results,
                "split_sizes": {name: len(partitions[name][0]) for name in ("train", "validation", "test")}})
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self._json(400, {"error": str(error)})


    def _sweep(self) -> None:
        """Compare a bounded grid of optimizers and learning rates."""
        try:
            payload = self._read_json()
            dataset_name = payload.get("dataset", "xor")
            if dataset_name == "custom":
                inputs, targets = validate_binary_dataset(payload.get("custom_inputs"), payload.get("custom_targets"))
            elif dataset_name in DATASETS:
                inputs, targets = DATASETS[dataset_name]
            else:
                raise ValueError("Unknown dataset")
            hidden = payload.get("hidden_layers", [4])
            if not isinstance(hidden, list) or not 1 <= len(hidden) <= 5 or any(not isinstance(v, int) or not 1 <= v <= 32 for v in hidden):
                raise ValueError("Invalid hidden-layer configuration")
            epochs = int(payload.get("epochs", 500))
            batch_size = int(payload.get("batch_size", 1))
            base_rate = float(payload.get("learning_rate", 0.1))
            l2 = float(payload.get("l2", 0.0))
            activation = payload.get("hidden_activation", "sigmoid")
            loss_name = payload.get("loss", "mse")
            if not 1 <= epochs <= 5000 or not 1 <= batch_size <= len(inputs):
                raise ValueError("Sweep epochs or batch size is outside the supported range")
            if not math.isfinite(base_rate) or not 0.001 <= base_rate <= 5:
                raise ValueError("Learning rate must be between 0.001 and 5")
            if not math.isfinite(l2) or not 0 <= l2 <= 10:
                raise ValueError("Invalid L2 strength")
            if activation not in SUPPORTED_ACTIVATIONS or loss_name not in ("mse", "binary_cross_entropy"):
                raise ValueError("Invalid activation or loss")
            partitions = split_binary_dataset(inputs, targets, seed=7) if len(inputs) >= 20 else {
                "train": (inputs, targets), "validation": ([], []), "test": ([], [])
            }
            train_x, train_y = partitions["train"]
            rates = sorted(set(round(min(5.0, max(0.001, base_rate * factor)), 6)
                               for factor in (0.25, 0.5, 1.0, 2.0, 4.0)))
            results = []
            for optimizer in ("sgd", "momentum", "adam"):
                for rate in rates:
                    model = NeuralNetwork([2, *hidden, 1],
                        activations=[activation] * len(hidden) + ["sigmoid"],
                        learning_rate=rate, seed=7, optimizer=optimizer,
                        loss=loss_name, l2=l2, residual=payload.get("residual", False))
                    history = model.train(train_x, train_y, epochs=epochs,
                                          batch_size=min(batch_size, len(train_x)))
                    scores = {}
                    for name in ("train", "validation", "test"):
                        part_x, part_y = partitions[name]
                        if part_x:
                            probs = [model.predict(row)[0] for row in part_x]
                            scores[name] = classification_metrics([row[0] for row in part_y], probs)
                        else:
                            scores[name] = None
                    results.append({"optimizer": optimizer, "learning_rate": rate,
                                    "final_loss": history[-1], "metrics": scores})
            score_key = ("test" if partitions["test"][0] else
                         "validation" if partitions["validation"][0] else "train")
            results.sort(key=lambda item: (-(item["metrics"][score_key]["f1"] if item["metrics"][score_key] else 0),
                                           item["final_loss"]))
            run = library.save_experiment("Optimizer and learning-rate sweep", "hyperparameter_sweep",
                {"dataset": dataset_name, "architecture": [2, *hidden, 1],
                 "epochs": epochs, "rates": rates, "optimizers": ["sgd", "momentum", "adam"]},
                {"ranked_results": results, "score_partition": score_key})
            self._json(200, {"experiment_id": run["id"], "results": results, "rates_tested": rates,
                             "optimizers_tested": 3, "score_partition": score_key})
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self._json(400, {"error": str(error)})


    def _train_multiclass(self) -> None:
        """Train a softmax classifier and report held-out multi-class metrics."""
        try:
            payload = self._read_json()
            if payload.get("dataset", "three_class") == "custom":
                inputs, targets, class_labels = validate_multiclass_dataset(
                    payload.get("custom_inputs"), payload.get("custom_labels"))
            else:
                count = int(payload.get("sample_count", 300))
                inputs, raw_labels = make_three_class_dataset(count=count)
                inputs, targets, class_labels = validate_multiclass_dataset(inputs, raw_labels)
            hidden = payload.get("hidden_layers", [8, 6])
            if not isinstance(hidden, list) or not 1 <= len(hidden) <= 5 or any(not isinstance(v, int) or not 1 <= v <= 64 for v in hidden):
                raise ValueError("Use 1 to 5 hidden layers with 1 to 64 neurons")
            epochs = int(payload.get("epochs", 800))
            rate = float(payload.get("learning_rate", 0.05))
            if not 1 <= epochs <= 20000:
                raise ValueError("Epochs must be between 1 and 20000")
            partitions = split_binary_dataset(inputs, targets, seed=17)
            train_x, train_y = partitions["train"]
            model = MultiClassNetwork([2, *hidden, len(class_labels)],
                                      activation=payload.get("activation", "tanh"),
                                      learning_rate=rate, seed=17)
            history = model.train(train_x, train_y, epochs=epochs)
            model.class_labels = class_labels
            evaluation = {}
            for name in ("train", "validation", "test"):
                part_x, part_y = partitions[name]
                probs = [model.predict(row) for row in part_x]
                evaluation[name] = multiclass_metrics(part_y, probs) if part_x else None
            run = library.save_experiment("Multi-class experiment", "multiclass",
                {"architecture": model.layer_sizes, "activation": model.activation,
                 "epochs": epochs, "learning_rate": rate, "classes": class_labels},
                evaluation, history[::max(1, len(history)//250)], model=model.to_dict())
            self._json(200, {
                "experiment_id": run["id"],
                "model": model.to_dict(), "class_labels": class_labels,
                "architecture": model.layer_sizes, "history": history[::max(1, len(history)//250)],
                "loss": history[-1], "evaluation": evaluation,
                "split_sizes": {name: len(partitions[name][0]) for name in partitions},
                "predictions": [model.predict(row) for row in train_x],
                "inputs": train_x, "targets": train_y,
            })
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self._json(400, {"error": str(error)})


    def _predict_multiclass(self) -> None:
        try:
            payload = self._read_json()
            model = MultiClassNetwork.from_dict(payload.get("model"))
            inputs = payload.get("inputs")
            if not isinstance(inputs, list) or len(inputs) != model.layer_sizes[0]:
                raise ValueError("Input feature count does not match the model")
            values = [float(value) for value in inputs]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("Inputs must be finite numbers")
            probabilities = model.predict(values)
            winner = max(range(len(probabilities)), key=probabilities.__getitem__)
            labels = getattr(model, "class_labels", list(range(len(probabilities))))
            self._json(200, {"probabilities": probabilities, "predicted_class": labels[winner]})
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self._json(400, {"error": str(error)})


    def _train_regression(self) -> None:
        """Train a linear-output MLP and report regression metrics."""
        try:
            payload = self._read_json()
            inputs, targets = validate_regression_dataset(
                payload.get("custom_inputs"), payload.get("custom_targets"))
            hidden = payload.get("hidden_layers", [8, 6])
            if not isinstance(hidden, list) or not 1 <= len(hidden) <= 5 or any(not isinstance(v, int) or not 1 <= v <= 64 for v in hidden):
                raise ValueError("Use 1 to 5 hidden layers with 1 to 64 neurons")
            epochs = int(payload.get("epochs", 1000))
            rate = float(payload.get("learning_rate", 0.03))
            batch_size = int(payload.get("batch_size", 8))
            l2 = float(payload.get("l2", 0.0))
            optimizer = payload.get("optimizer", "adam")
            if not 1 <= epochs <= 20000 or not 1 <= batch_size <= len(inputs):
                raise ValueError("Epochs or batch size is outside the supported range")
            if not math.isfinite(rate) or not 0.0001 <= rate <= 2:
                raise ValueError("Learning rate must be between 0.0001 and 2")
            if not math.isfinite(l2) or not 0 <= l2 <= 10:
                raise ValueError("L2 strength must be between 0 and 10")
            if optimizer not in ("sgd", "momentum", "adam"):
                raise ValueError("Unknown optimizer")
            partitions = split_regression_dataset(inputs, targets, seed=7)
            train_x, train_y = partitions["train"]
            model = NeuralNetwork([2, *hidden, 1],
                activations=["tanh"] * len(hidden) + ["linear"],
                learning_rate=rate, seed=7, optimizer=optimizer, loss="mse", l2=l2,
                residual=payload.get("residual", False))
            history = model.train(train_x, train_y, epochs=epochs,
                                  batch_size=min(batch_size, len(train_x)))
            evaluation = {}
            for name in ("train", "validation", "test"):
                part_x, part_y = partitions[name]
                evaluation[name] = regression_metrics(
                    part_y, [model.predict(row) for row in part_x]) if part_x else None
            stride = max(1, len(history) // 250)
            run = library.save_experiment("Regression experiment", "regression",
                {"architecture": model.layer_sizes, "optimizer": optimizer,
                 "epochs": epochs, "learning_rate": rate, "batch_size": batch_size, "l2": l2,
                 "residual": model.residual},
                evaluation, history[::stride], model=model.to_dict())
            self._json(200, {"experiment_id": run["id"], "task": "regression", "model": model.to_dict(),
                "architecture": model.layer_sizes, "history": history[::stride],
                "loss": history[-1], "evaluation": evaluation,
                "split_sizes": {name: len(partitions[name][0]) for name in partitions}})
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self._json(400, {"error": str(error)})


    def _train_image(self) -> None:
        """Train the optional residual CNN image classifier."""
        try:
            from .vision import train_cnn
            payload = self._read_json(maximum=16 * 1024 * 1024)
            result = train_cnn(payload.get("images"), payload.get("labels"),
                image_size=int(payload.get("image_size", 28)),
                epochs=int(payload.get("epochs", 12)),
                batch_size=int(payload.get("batch_size", 16)),
                learning_rate=float(payload.get("learning_rate", 0.001)))
            run = library.save_experiment("CNN image classification", "image_classification",
                {"architecture": result["architecture"], "device": result["device"],
                 "epochs": int(payload.get("epochs", 12)), "image_size": int(payload.get("image_size", 28)),
                 "classes": result["model"]["classes"]}, result["evaluation"], result["history"],
                model=result["model"])
            result["experiment_id"] = run["id"]
            self._json(200, result)
        except RuntimeError as error:
            self._json(501, {"error": str(error)})
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self._json(400, {"error": str(error)})

    def _predict_image(self) -> None:
        """Run image inference with a serialized residual CNN."""
        try:
            from .vision import predict_cnn
            payload = self._read_json(maximum=8 * 1024 * 1024)
            result = predict_cnn(payload.get("model"), payload.get("pixels"))
            self._json(200, result)
        except RuntimeError as error:
            self._json(501, {"error": str(error)})
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self._json(400, {"error": str(error)})

    def _predict_batch(self) -> None:
        """Evaluate a bounded batch of points for visualization."""
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 1_048_576:
                raise ValueError("Request body must be between 1 byte and 1 MB")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Request body must be a JSON object")
            network = NeuralNetwork.from_dict(payload.get("model"))
            samples = payload.get("inputs")
            if not isinstance(samples, list) or not 1 <= len(samples) <= 10_000:
                raise ValueError("Provide between 1 and 10000 input samples")
            predictions = []
            for sample in samples:
                if not isinstance(sample, list) or len(sample) != network.layer_sizes[0]:
                    raise ValueError(f"Each sample must contain {network.layer_sizes[0]} input values")
                values = [float(value) for value in sample]
                if not all(math.isfinite(value) for value in values):
                    raise ValueError("Input values must be finite numbers")
                predictions.append(network.predict(values))
            self._json(200, {"predictions": predictions})
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self._json(400, {"error": str(error)})

    def _inspect(self) -> None:
        """Return a layer-by-layer forward propagation trace."""
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 262_144:
                raise ValueError("Request body must be between 1 byte and 256 KB")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Request body must be a JSON object")
            network = NeuralNetwork.from_dict(payload.get("model"))
            inputs = payload.get("inputs")
            if not isinstance(inputs, list) or len(inputs) != network.layer_sizes[0]:
                raise ValueError(
                    f"Expected {network.layer_sizes[0]} input values for this model"
                )
            values = [float(value) for value in inputs]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("Input values must be finite numbers")
            self._json(200, {
                "architecture": network.layer_sizes,
                "trace": network.forward_trace(values),
            })
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self._json(400, {"error": str(error)})

    def _learn_step(self) -> None:
        """Apply one sample's backpropagation update and return its explanation."""
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 262_144:
                raise ValueError("Request body must be between 1 byte and 256 KB")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Request body must be a JSON object")
            network = NeuralNetwork.from_dict(payload.get("model"))
            inputs, targets = payload.get("inputs"), payload.get("targets")
            if not isinstance(inputs, list) or len(inputs) != network.layer_sizes[0]:
                raise ValueError(f"Expected {network.layer_sizes[0]} input values")
            if not isinstance(targets, list) or len(targets) != network.layer_sizes[-1]:
                raise ValueError(f"Expected {network.layer_sizes[-1]} target values")
            inputs = [float(value) for value in inputs]
            targets = [float(value) for value in targets]
            if not all(math.isfinite(value) for value in inputs + targets):
                raise ValueError("Inputs and targets must be finite numbers")
            result = network.learn_step_trace(inputs, targets)
            self._json(200, result)
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self._json(400, {"error": str(error)})

    def _predict(self) -> None:
        """Run inference with a model supplied by the browser."""
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 262_144:
                raise ValueError("Request body must be between 1 byte and 256 KB")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Request body must be a JSON object")
            network = NeuralNetwork.from_dict(payload.get("model"))
            inputs = payload.get("inputs")
            if not isinstance(inputs, list) or len(inputs) != network.layer_sizes[0]:
                raise ValueError(
                    f"Expected {network.layer_sizes[0]} input values for this model"
                )
            values = [float(value) for value in inputs]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("Input values must be finite numbers")
            self._json(200, {
                "architecture": network.layer_sizes,
                "output": network.predict(values),
            })
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self._json(400, {"error": str(error)})

    def log_message(self, format: str, *args) -> None:
        print(f"[NeuroForge] {args[0]}")


def main() -> None:
    host, port = "127.0.0.1", 8000
    server = ThreadingHTTPServer((host, port), NeuroForgeHandler)
    print(f"NeuroForge is running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down NeuroForge...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
