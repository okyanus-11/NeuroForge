import unittest

from neuroforge import library
from neuroforge.network import NeuralNetwork
from neuroforge.multiclass import MultiClassNetwork


class LibraryTests(unittest.TestCase):
    def test_dataset_round_trip_and_delete(self):
        saved = library.save_dataset("Tiny set", [[0, 0], [1, 1]], [[0], [1]])
        try:
            loaded = library.load_item("datasets", saved["id"])
            self.assertEqual(loaded["inputs"], [[0.0, 0.0], [1.0, 1.0]])
            self.assertIn(saved["id"], [item["id"] for item in library.list_items("datasets")])
        finally:
            library.delete_item("datasets", saved["id"])
        with self.assertRaises(ValueError):
            library.load_item("datasets", saved["id"])

    def test_model_round_trip(self):
        model = NeuralNetwork([2, 3, 1], seed=2).to_dict()
        saved = library.save_model("Demo model", model)
        try:
            loaded = library.load_item("models", saved["id"])
            restored = NeuralNetwork.from_dict(loaded["model"])
            self.assertEqual(restored.layer_sizes, [2, 3, 1])
        finally:
            library.delete_item("models", saved["id"])

    def test_invalid_library_id_is_rejected(self):
        with self.assertRaises(ValueError):
            library.load_item("models", "../../README")



    def test_multiclass_model_can_be_saved_and_loaded(self):
        model = MultiClassNetwork([2, 4, 3], seed=8)
        model.class_labels = [1, 4, 8]
        saved = library.save_model("Three class model", model.to_dict())
        try:
            restored = MultiClassNetwork.from_dict(
                library.load_item("models", saved["id"])["model"])
            self.assertEqual(restored.class_labels, [1, 4, 8])
        finally:
            library.delete_item("models", saved["id"])


    def test_regression_dataset_round_trip(self):
        inputs = [[i / 10, i / 20] for i in range(10)]
        targets = [[i * 0.5] for i in range(10)]
        saved = library.save_dataset("Regression set", inputs, targets, task="regression")
        try:
            loaded = library.load_item("datasets", saved["id"])
            self.assertEqual(loaded["task"], "regression")
            self.assertEqual(len(loaded["targets"]), 10)
        finally:
            library.delete_item("datasets", saved["id"])

    def test_multiclass_dataset_round_trip(self):
        inputs = [[i / 10, i / 20] for i in range(12)]
        labels = [i % 3 for i in range(12)]
        saved = library.save_dataset("Classes", inputs, labels, task="multiclass")
        try:
            loaded = library.load_item("datasets", saved["id"])
            self.assertEqual(loaded["classes"], [0, 1, 2])
            self.assertEqual(loaded["targets"], labels)
        finally:
            library.delete_item("datasets", saved["id"])

    def test_experiment_history_round_trip(self):
        model = NeuralNetwork([2, 3, 1], activations=["tanh", "linear"]).to_dict()
        saved = library.save_experiment("Test run", "regression",
            {"epochs": 20}, {"test": {"rmse": 0.12}}, [1.0, 0.5, 0.2], model=model)
        try:
            loaded = library.load_item("experiments", saved["id"])
            self.assertEqual(loaded["task"], "regression")
            self.assertEqual(loaded["history"], [1.0, 0.5, 0.2])
            self.assertEqual(loaded["model"]["format"], "neuroforge-model")
        finally:
            library.delete_item("experiments", saved["id"])


    def test_cnn_model_can_be_saved_and_loaded_without_torch(self):
        model = {"format": "neuroforge-cnn", "version": 1, "image_size": 28,
                 "classes": ["cats", "dogs"], "state_dict": {"weights": [0.1, 0.2]}}
        saved = library.save_model("CNN model", model)
        try:
            loaded = library.load_item("models", saved["id"])
            self.assertEqual(loaded["model"]["format"], "neuroforge-cnn")
            self.assertEqual(loaded["model"]["classes"], ["cats", "dogs"])
        finally:
            library.delete_item("models", saved["id"])


    def test_image_dataset_round_trip(self):
        images = [[0.25] * 784 for _ in range(15)]
        labels = ["cats"] * 8 + ["dogs"] * 7
        saved = library.save_dataset("Image set", images, labels,
                                     task="image_classification", image_size=28)
        try:
            loaded = library.load_item("datasets", saved["id"])
            self.assertEqual(loaded["task"], "image_classification")
            self.assertEqual(loaded["classes"], ["cats", "dogs"])
            self.assertEqual(loaded["image_size"], 28)
        finally:
            library.delete_item("datasets", saved["id"])

if __name__ == "__main__":
    unittest.main()
