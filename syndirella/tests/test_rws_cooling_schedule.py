#!/usr/bin/env python3
"""Unit tests for cooling_rws probability and schedule behavior."""

import unittest

import numpy as np

from syndirella.sampling_methods.ts_rws.rws_sampling import compute_cooling_gamma, compute_roulette_probabilities


def _entropy(probs: np.ndarray) -> float:
    safe = probs[probs > 0]
    return float(-(safe * np.log(safe)).sum())


class TestRWSCoolingSchedule(unittest.TestCase):
    def test_probability_flattening_at_high_temperature(self):
        sampled_scores = np.array([-1.5, -0.1, 0.4, 1.3, 2.2], dtype=float)
        probs_hot = compute_roulette_probabilities(sampled_scores, gamma_t=1.0)
        probs_cold = compute_roulette_probabilities(sampled_scores, gamma_t=0.1)

        self.assertGreater(_entropy(probs_hot), _entropy(probs_cold))

    def test_top_probability_increases_as_gamma_decreases(self):
        sampled_scores = np.array([-1.0, 0.2, 0.6, 1.1, 2.4], dtype=float)
        gammas = [1.0, 0.7, 0.4, 0.2, 0.1]
        top_probs = [float(np.max(compute_roulette_probabilities(sampled_scores, g))) for g in gammas]

        for prev, cur in zip(top_probs[:-1], top_probs[1:]):
            self.assertGreaterEqual(cur + 1e-12, prev)

    def test_mode_parity_when_gamma_fixed(self):
        gamma_vals = [
            compute_cooling_gamma(
                cycle_idx=t,
                total_cycles=50,
                schedule="exponential",
                gamma_0=0.1,
                gamma_min=0.1,
                gamma_decay=0.97,
            )
            for t in range(10)
        ]
        for gamma_t in gamma_vals:
            self.assertAlmostEqual(gamma_t, 0.1, places=12)

    def test_no_reheating_monotonic_non_increasing(self):
        for schedule in ("exponential", "linear", "cosine"):
            gammas = [
                compute_cooling_gamma(
                    cycle_idx=t,
                    total_cycles=100,
                    schedule=schedule,
                    gamma_0=1.0,
                    gamma_min=0.1,
                    gamma_decay=0.97,
                )
                for t in range(100)
            ]
            for prev, cur in zip(gammas[:-1], gammas[1:]):
                self.assertLessEqual(cur, prev + 1e-12)


if __name__ == "__main__":
    unittest.main()
