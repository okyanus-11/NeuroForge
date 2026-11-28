import unittest
from neuroforge.datasets import make_synthetic_dataset, split_binary_dataset

class DatasetSplitTests(unittest.TestCase):
    def test_split_is_reproducible_and_has_expected_sizes(self):
        x, y = make_synthetic_dataset("diagonal", count=100)
        first = split_binary_dataset(x, y, seed=4)
        self.assertEqual(first, split_binary_dataset(x, y, seed=4))
        self.assertEqual(sum(len(first[k][0]) for k in first), 100)
        self.assertEqual([len(first[k][0]) for k in ("train", "validation", "test")], [70, 15, 15])

    def test_synthetic_datasets_have_binary_labels(self):
        for name in ("circles", "diagonal"):
            x, y = make_synthetic_dataset(name, count=80)
            self.assertEqual(len(x), 80)
            self.assertTrue(set(row[0] for row in y) <= {0.0, 1.0})

if __name__ == "__main__":
    unittest.main()
