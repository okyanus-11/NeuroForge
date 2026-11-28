import json
import threading
import importlib.util
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from neuroforge.server import NeuroForgeHandler


class ServerApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), NeuroForgeHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def post_json(self, route, payload):
        request = Request(
            self.base_url + route,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=5) as response:
            return json.loads(response.read())

    def test_health_endpoint(self):
        with urlopen(self.base_url + "/api/health", timeout=5) as response:
            self.assertEqual(json.loads(response.read())["status"], "ok")

    def test_train_returns_model_and_metrics(self):
        result = self.post_json("/api/train", {
            "dataset": "and",
            "hidden_layers": [3],
            "epochs": 50,
            "learning_rate": 0.3,
            "optimizer": "adam",
            "loss": "binary_cross_entropy",
        })
        self.assertEqual(result["model"]["optimizer"], "adam")
        self.assertIn("precision", result["metrics"])
        self.assertEqual(len(result["predictions"]), 4)

    def test_large_custom_dataset_returns_held_out_metrics(self):
        inputs = [[i / 19, (19 - i) / 19] for i in range(20)]
        targets = [[1 if row[0] > 0.5 else 0] for row in inputs]
        result = self.post_json("/api/train", {
            "dataset": "custom", "custom_inputs": inputs, "custom_targets": targets,
            "hidden_layers": [3], "epochs": 10, "batch_size": 4,
        })
        self.assertEqual(result["split_sizes"], {"train": 14, "validation": 3, "test": 3})
        self.assertIsNotNone(result["evaluation"]["validation"])
        self.assertIsNotNone(result["evaluation"]["test"])

    def test_optimizer_experiment_returns_three_comparisons(self):
        result = self.post_json("/api/experiment", {
            "dataset": "and", "hidden_layers": [3], "epochs": 10,
            "batch_size": 2, "l2": 0.001,
        })
        self.assertEqual([item["optimizer"] for item in result["results"]],
                         ["sgd", "momentum", "adam"])

    def test_training_accepts_batch_and_regularization(self):
        result = self.post_json("/api/train", {
            "dataset": "and", "hidden_layers": [3], "epochs": 20,
            "batch_size": 2, "l2": 0.01,
        })
        self.assertEqual(result["model"]["l2"], 0.01)

    def test_batch_prediction_returns_one_output_per_sample(self):
        trained = self.post_json("/api/train", {
            "dataset": "and",
            "hidden_layers": [3],
            "epochs": 20,
        })
        result = self.post_json("/api/predict-batch", {
            "model": trained["model"],
            "inputs": [[0, 0], [0, 1], [1, 1]],
        })
        self.assertEqual(len(result["predictions"]), 3)
        self.assertEqual(len(result["predictions"][0]), 1)

    def test_batch_prediction_rejects_wrong_input_dimensions(self):
        trained = self.post_json("/api/train", {
            "dataset": "and",
            "hidden_layers": [3],
            "epochs": 5,
        })
        with self.assertRaises(HTTPError) as error:
            self.post_json("/api/predict-batch", {
                "model": trained["model"],
                "inputs": [[0, 1, 2]],
            })
        self.assertEqual(error.exception.code, 400)



    def test_learning_rate_sweep_returns_ranked_combinations(self):
        result = self.post_json("/api/sweep", {
            "dataset": "and", "hidden_layers": [3], "epochs": 5,
            "batch_size": 1, "learning_rate": 0.1,
        })
        self.assertEqual(len(result["results"]), 15)
        self.assertEqual(result["optimizers_tested"], 3)
        self.assertEqual(result["score_partition"], "train")

    def test_persistent_library_api_saves_loads_and_deletes_model(self):
        trained = self.post_json("/api/train", {
            "dataset": "and", "hidden_layers": [2], "epochs": 5,
        })
        saved = self.post_json("/api/library/models", {
            "name": "API test model", "model": trained["model"],
        })
        with urlopen(self.base_url + "/api/library/models/" + saved["id"], timeout=5) as response:
            loaded = json.loads(response.read())
        self.assertEqual(loaded["name"], "API test model")
        request = Request(self.base_url + "/api/library/models/" + saved["id"], method="DELETE")
        with urlopen(request, timeout=5) as response:
            self.assertTrue(json.loads(response.read())["deleted"])


    def test_multiclass_training_returns_softmax_metrics(self):
        result = self.post_json("/api/train-multiclass", {
            "dataset": "three_class", "epochs": 100, "hidden_layers": [8],
        })
        self.assertEqual(result["architecture"][-1], 3)
        self.assertEqual(len(result["class_labels"]), 3)
        self.assertIsNotNone(result["evaluation"]["test"])
        self.assertEqual(len(result["evaluation"]["test"]["confusion_matrix"]), 3)


    def test_multiclass_model_can_run_inference(self):
        trained = self.post_json("/api/train-multiclass", {
            "dataset": "three_class", "epochs": 20, "hidden_layers": [5],
        })
        result = self.post_json("/api/predict-multiclass", {
            "model": trained["model"], "inputs": [0.5, 0.5],
        })
        self.assertIn(result["predicted_class"], trained["class_labels"])
        self.assertAlmostEqual(sum(result["probabilities"]), 1.0, places=6)


    def test_custom_multiclass_csv_data_accepts_nonsequential_labels(self):
        inputs = []
        labels = []
        for index in range(30):
            label = [2, 5, 9][index % 3]
            center = {2: (0.2, 0.2), 5: (0.8, 0.2), 9: (0.5, 0.8)}[label]
            inputs.append([center[0] + (index % 4) * 0.005, center[1] + (index % 5) * 0.005])
            labels.append(label)
        result = self.post_json("/api/train-multiclass", {
            "dataset": "custom", "custom_inputs": inputs, "custom_labels": labels,
            "epochs": 10, "hidden_layers": [5],
        })
        self.assertEqual(result["class_labels"], [2, 5, 9])
        self.assertEqual(result["model"]["class_labels"], [2, 5, 9])


    def test_regression_training_returns_held_out_metrics(self):
        inputs = [[i / 20, (20 - i) / 20] for i in range(40)]
        targets = [[2 * row[0] - 3 * row[1] + 0.5] for row in inputs]
        result = self.post_json("/api/train-regression", {
            "custom_inputs": inputs, "custom_targets": targets,
            "epochs": 30, "hidden_layers": [6], "learning_rate": 0.03,
        })
        self.assertEqual(result["task"], "regression")
        self.assertEqual(result["model"]["activations"][-1], "linear")
        self.assertIsNotNone(result["evaluation"]["test"])
        self.assertIn("rmse", result["evaluation"]["test"])


    def test_training_run_is_saved_in_experiment_history(self):
        result = self.post_json("/api/train-regression", {
            "custom_inputs": [[i / 10, i / 20] for i in range(20)],
            "custom_targets": [[i / 5] for i in range(20)],
            "epochs": 5, "hidden_layers": [3],
        })
        self.assertTrue(result["experiment_id"])
        with urlopen(self.base_url + "/api/experiments/" + result["experiment_id"], timeout=5) as response:
            record = json.loads(response.read())
        self.assertEqual(record["task"], "regression")
        self.assertIn("test", record["metrics"])
        request = Request(self.base_url + "/api/experiments/" + result["experiment_id"], method="DELETE")
        with urlopen(request, timeout=5) as response:
            self.assertTrue(json.loads(response.read())["deleted"])

    def test_library_api_saves_regression_dataset(self):
        saved = self.post_json("/api/library/datasets", {
            "name": "Regression API data", "task": "regression",
            "inputs": [[i / 10, i / 20] for i in range(10)],
            "targets": [[i * 0.2] for i in range(10)],
        })
        with urlopen(self.base_url + "/api/library/datasets/" + saved["id"], timeout=5) as response:
            loaded = json.loads(response.read())
        self.assertEqual(loaded["task"], "regression")
        request = Request(self.base_url + "/api/library/datasets/" + saved["id"], method="DELETE")
        with urlopen(request, timeout=5) as response:
            self.assertTrue(json.loads(response.read())["deleted"])


    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch vision extra is not installed")
    def test_image_api_trains_and_predicts_with_cnn(self):
        images, labels = [], []
        for label, base in (("dark", 0.1), ("light", 0.9)):
            for index in range(8):
                images.append([base + (index % 3) * 0.01] * 784)
                labels.append(label)
        trained = self.post_json("/api/train-image", {
            "images": images, "labels": labels, "image_size": 28,
            "epochs": 1, "batch_size": 4,
        })
        self.assertEqual(trained["model"]["format"], "neuroforge-cnn")
        self.assertTrue(trained["experiment_id"])
        with urlopen(self.base_url + "/api/experiments/" + trained["experiment_id"], timeout=5) as response:
            run = json.loads(response.read())
        self.assertEqual(run["model"]["format"], "neuroforge-cnn")
        predicted = self.post_json("/api/predict-image", {
            "model": trained["model"], "pixels": images[0],
        })
        self.assertIn(predicted["predicted_class"], ["dark", "light"])
        self.assertAlmostEqual(sum(predicted["probabilities"].values()), 1.0, places=5)

if __name__ == "__main__":
    unittest.main()
