"""Synthetic checks. No Kaggle files are needed."""
import unittest
import numpy as np
from Rohlik_Study.forecast import score


class MetricTests(unittest.TestCase):
    def test_bias_cancellation(self):
        result = score(np.array([10., 10.]), np.array([8., 12.]), np.ones(2))
        self.assertEqual(result["Bias"], 0)
        self.assertEqual(result["WAPE"], 20)

    def test_missing_is_not_zero(self):
        result = score(np.array([0., np.nan, 10.]), np.array([2., 99., 9.]), np.ones(3))
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["WAPE"], 30)
        self.assertEqual(result["Bias"], 10)

    def test_zero_denominator(self):
        result = score(np.zeros(2), np.ones(2), np.ones(2))
        self.assertTrue(np.isnan(result["WAPE"]))
        self.assertEqual(result["MAE"], 1)

    def test_weights_broadcast_across_dates(self):
        result = score(np.ones((2, 2)), np.array([[1., 5.], [1., 5.]]), np.array([1., 3.]))
        self.assertEqual(result["WMAE"], 3)
        self.assertEqual(result["MAE"], 2)


if __name__ == "__main__":
    unittest.main()
