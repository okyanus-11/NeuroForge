import unittest

from neuroforge.regression import (
    regression_metrics, split_regression_dataset, validate_regression_dataset,
)


class RegressionTests(unittest.TestCase):
    def test_validation_and_metrics(self):
        x, y = validate_regression_dataset([[0, 0]] * 10, [float(i) for i in range(10)])
        self.assertEqual(len(x), 10)
        score = regression_metrics([[1], [3]], [[2], [2]])
        self.assertEqual(score["mae"], 1.0)
        self.assertEqual(score["mse"], 1.0)
        self.assertAlmostEqual(score["rmse"], 1.0)

    def test_split_is_reproducible_and_disjoint(self):
        x = [[i, i + 1] for i in range(40)]
        y = [[i * 2] for i in range(40)]
        first = split_regression_dataset(x, y, seed=19)
        second = split_regression_dataset(x, y, seed=19)
        self.assertEqual(first, second)
        self.assertEqual(sum(len(first[key][0]) for key in first), 40)

    def test_rejects_non_finite_and_mismatched_data(self):
        with self.assertRaises(ValueError):
            validate_regression_dataset([[0, float("nan")]] * 10, [0] * 10)
        with self.assertRaises(ValueError):
            validate_regression_dataset([[0, 1]] * 10, [0] * 9)


if __name__ == "__main__":
    unittest.main()
