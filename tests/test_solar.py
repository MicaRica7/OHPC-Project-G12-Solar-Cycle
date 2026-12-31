"""Functional tests for the solar cycle model and optimisation."""

import unittest
from math import isclose

from src.solar import START, Loss, anneal, cycle_value, predict


class TestSolarModel(unittest.TestCase):

    def setUp(self):
        self.times = tuple(1810.0 + i * 0.5 for i in range(226))
        self.predicted = predict(self.times, START)
        self.observed = tuple(1.1 * y + 3.0 for y in self.predicted)
        self.data = (self.times, self.observed)

    def test_cycle_start(self):
        """Sunspot activity must be zero at the cycle start."""
        self.assertAlmostEqual(
            cycle_value(START[0][0], START[0]),
            0.0
        )

    def test_prediction_length(self):
        """Each observation time must have one prediction."""
        self.assertEqual(len(self.predicted), len(self.times))

    def test_perfect_fit(self):
        """Identical observations and predictions must give zero MSE."""
        loss = Loss((self.times, self.predicted))
        self.assertAlmostEqual(loss.full(START), 0.0)

    def test_incremental_loss(self):
        """Partial loss calculations must reproduce the full MSE."""
        loss = Loss(self.data)

        modified = [list(row) for row in START]
        modified[0][0] += 0.2

        for parameters in (START, modified):
            full_mse = loss.full(parameters)

            partial_mse = sum(
                loss.part(parameters, i)
                for i in range(-1, len(parameters))
            ) / len(self.times)

            self.assertTrue(
                isclose(full_mse, partial_mse, rel_tol=1e-9)
            )

    def test_annealing_consistency(self):
        """Baseline and optimised annealing must agree for the same seed."""
        baseline = anneal(
            self.data, START, 1.0, 0.1, 40, 123,
            incremental=False
        )

        optimised = anneal(
            self.data, START, 1.0, 0.1, 40, 123,
            incremental=True
        )

        self.assertTrue(
            isclose(
                baseline["best_mse"],
                optimised["best_mse"],
                rel_tol=1e-9,
                abs_tol=1e-9
            )
        )


if __name__ == "__main__":
    unittest.main()