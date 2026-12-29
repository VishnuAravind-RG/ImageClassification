import unittest
import numpy as np
from nnScript import split_digits, baseline


class DigitTest(unittest.TestCase):
    def setUp(self):
        self.data = {f"train{i}": np.array([[i, j, 0] for j in range(5)])
                     for i in range(10)}
        self.data.update({f"test{i}": np.array([[i, 0, 255]]) for i in range(10)})

    def test_split_and_alignment(self):
        result = split_digits(self.data, 2)
        for left, right in zip(result, split_digits(self.data, 2)):
            np.testing.assert_array_equal(left, right)
        x, y, v, vy, t, ty, features = result
        self.assertEqual(features, [0, 1])
        for rows, labels, count in [(x,y,3), (v,vy,2), (t,ty,1)]:
            np.testing.assert_allclose(rows[:, 0]*255, labels)
            np.testing.assert_array_equal(np.bincount(labels), [count]*10)
        self.assertEqual(len(set(map(tuple, np.vstack([x,v])))), 50)
        self.assertEqual(baseline(y, vy), .1)

    def test_validation_only_signal(self):
        row = np.random.default_rng(42).permutation(5)[0]
        self.data["train0"][row, 2] = 255
        self.assertEqual(split_digits(self.data, 1)[-1], [0, 1])

    def test_invalid_inputs(self):
        for bad in [None, [[1]], [[0,0,np.nan]], [[0,-1,1]], [[0,0,256]]]:
            with self.assertRaisesRegex(ValueError, "test3"):
                split_digits(dict(self.data, test3=bad), 1)
        for size in [0, 5]:
            with self.assertRaises(ValueError):
                split_digits(self.data, size)
        with self.assertRaisesRegex(ValueError, "constant"):
            split_digits({k: np.zeros_like(v) for k,v in self.data.items()}, 1)
