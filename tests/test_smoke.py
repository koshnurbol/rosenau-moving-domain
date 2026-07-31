"""Lightweight checks for the reproducibility package."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiments as rosenau  # noqa: E402


class RosenauSmokeTests(unittest.TestCase):
    def test_modified_basis_satisfies_boundary_conditions(self) -> None:
        endpoints = np.array([0.0, 1.0])
        values = rosenau.evaluate_basis(8, endpoints, derivative=0)
        first_derivatives = rosenau.evaluate_basis(8, endpoints, derivative=1)
        np.testing.assert_allclose(values, 0.0, atol=1.0e-13)
        np.testing.assert_allclose(first_derivatives, 0.0, atol=1.0e-12)

    def test_small_manufactured_solution_run_is_finite(self) -> None:
        l2_error, energy_error = rosenau.run("H1", N=8, nsteps=4)
        self.assertTrue(np.isfinite(l2_error))
        self.assertTrue(np.isfinite(energy_error))
        self.assertGreater(l2_error, 0.0)
        self.assertGreater(energy_error, 0.0)

    def test_short_unforced_energy_history(self) -> None:
        history = rosenau.energy_history("H1", N=8, nsteps=4)
        self.assertEqual(history.shape, (5, 2))
        self.assertTrue(np.all(np.isfinite(history)))
        self.assertTrue(np.all(np.diff(history[:, 0]) > 0.0))


if __name__ == "__main__":
    unittest.main()

