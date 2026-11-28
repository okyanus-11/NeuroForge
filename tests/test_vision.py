import unittest

from neuroforge.vision import validate_image_dataset, validate_vision_model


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


if __name__ == "__main__":
    unittest.main()
