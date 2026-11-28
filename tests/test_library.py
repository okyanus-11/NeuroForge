import unittest

from neuroforge import library
from neuroforge.network import NeuralNetwork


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


if __name__ == "__main__":
    unittest.main()
