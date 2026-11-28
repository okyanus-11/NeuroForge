import unittest
import importlib.util

from neuroforge.vision import validate_image_dataset, validate_vision_model, train_cnn, predict_cnn


class VisionValidationTests(unittest.TestCase):
    def test_image_data_is_normalized_and_labels_are_preserved(self):
        images = [[0.25] * (28 * 28) for _ in range(15)]
        labels = ["cats"] * 8 + ["dogs"] * 7
        pixels, checked_labels, classes = validate_image_dataset(images, labels)
        self.assertEqual(len(pixels), 15)
        self.assertEqual(checked_labels, labels)
        self.assertEqual(classes, ["cats", "dogs"])

    def test_rejects_invalid_image_values_and_rare_classes(self):
        with self.assertRaises(ValueError):
            validate_image_dataset([[2.0] * 784 for _ in range(15)],
                                   ["a"] * 8 + ["b"] * 7)
        with self.assertRaises(ValueError):
            validate_image_dataset([[0.0] * 784 for _ in range(15)],
                                   ["a"] * 13 + ["b"] * 2)

    def test_cnn_model_metadata_is_validated(self):
        state = {"weights": [0.1, -0.2], "counter": 1}
        model = {"format": "neuroforge-cnn", "version": 1,
                 "image_size": 28, "classes": ["cat", "dog"],
                 "state_dict": state}
        self.assertIs(validate_vision_model(model), model)
        model["state_dict"]["weights"][0] = float("nan")
        with self.assertRaises(ValueError):
            validate_vision_model(model)



    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch vision extra is not installed")
    def test_residual_cnn_trains_and_predicts(self):
        images, labels = [], []
        for label, base in (("dark", 0.15), ("bright", 0.85)):
            for index in range(8):
                images.append([min(1.0, max(0.0, base + (index % 3) * 0.01))] * 784)
                labels.append(label)
        result = train_cnn(images, labels, epochs=1, batch_size=4)
        self.assertEqual(result["model"]["format"], "neuroforge-cnn")
        prediction = predict_cnn(result["model"], images[0])
        self.assertIn(prediction["predicted_class"], ["dark", "bright"])
        self.assertAlmostEqual(sum(prediction["probabilities"].values()), 1.0, places=5)
        from neuroforge import library
        saved = library.save_model("CNN round trip", result["model"])
        try:
            restored = library.load_item("models", saved["id"])["model"]
            repeated = predict_cnn(restored, images[0])
            self.assertEqual(repeated["predicted_class"], prediction["predicted_class"])
        finally:
            library.delete_item("models", saved["id"])

if __name__ == "__main__":
    unittest.main()
