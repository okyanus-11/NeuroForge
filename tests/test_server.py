import json
import threading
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


if __name__ == "__main__":
    unittest.main()
