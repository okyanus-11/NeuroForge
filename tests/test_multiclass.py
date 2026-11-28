import unittest

from neuroforge.datasets import make_three_class_dataset, validate_multiclass_dataset, multiclass_metrics
from neuroforge.multiclass import MultiClassNetwork


class MultiClassTests(unittest.TestCase):
    def test_softmax_outputs_sum_to_one(self):
        network = MultiClassNetwork([2, 6, 3], seed=4)
        probabilities = network.predict([0.2, 0.8])
        self.assertAlmostEqual(sum(probabilities), 1.0, places=7)
        self.assertEqual(len(probabilities), 3)

    def test_three_class_training_learns_clusters(self):
        inputs, labels = make_three_class_dataset(180, seed=5)
        x, one_hot, classes = validate_multiclass_dataset(inputs, labels)
        network = MultiClassNetwork([2, 10, 3], learning_rate=0.08, seed=5)
        history = network.train(x, one_hot, epochs=600)
        self.assertLess(history[-1], history[0])
        scores = multiclass_metrics(one_hot, [network.predict(row) for row in x])
        self.assertGreater(scores["accuracy"], 0.85)
        self.assertEqual(classes, [0, 1, 2])

    def test_multiclass_validation_requires_three_classes(self):
        with self.assertRaises(ValueError):
            validate_multiclass_dataset([[0, 0]] * 10, [0] * 10)



    def test_model_serialization_preserves_class_labels(self):
        model = MultiClassNetwork([2, 4, 3], seed=3)
        model.class_labels = [2, 5, 9]
        restored = MultiClassNetwork.from_dict(model.to_dict())
        self.assertEqual(restored.class_labels, [2, 5, 9])
        self.assertEqual(restored.predict([0.2, 0.7]), model.predict([0.2, 0.7]))

if __name__ == "__main__":
    unittest.main()
