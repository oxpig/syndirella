#!/usr/bin/env python3
"""
Acquisition maths shared by the reactant-space sampling methods.

compute_roulette_probabilities and compute_cooling_gamma are the surrogate
active-learning acquisition functions (see surrogate_al/loop.py), despite the
module's rws_ lineage: they were factored out of the roulette-wheel sampler
that this package no longer ships.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)


def compute_roulette_probabilities(sampled_scores: np.ndarray, gamma_t: float) -> np.ndarray:
    """
    Convert sampled predictive scores to roulette probabilities.

    Uses p_i proportional to exp(score_i / (gamma_t * sigma)), where sigma is
    the sampled-score standard deviation for the current component.
    """
    scores = np.asarray(sampled_scores, dtype=float)
    n = len(scores)
    if n == 0:
        return scores
    if not np.isfinite(gamma_t) or gamma_t <= 0:
        return np.ones(n, dtype=float) / n

    sigma = float(np.std(scores))
    if sigma < 1e-10 or not np.isfinite(sigma):
        return np.ones(n, dtype=float) / n

    scaled = scores / (gamma_t * sigma)
    scaled = np.clip(scaled, -700, 700)
    weights = np.exp(scaled)
    denom = float(np.sum(weights))
    if denom <= 0 or not np.isfinite(denom):
        return np.ones(n, dtype=float) / n

    probs = weights / denom
    probs = np.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    total = float(np.sum(probs))
    if total <= 0:
        return np.ones(n, dtype=float) / n
    return probs / total


def compute_cooling_gamma(
    cycle_idx: int,
    total_cycles: int,
    schedule: str,
    gamma_0: float,
    gamma_min: float,
    gamma_decay: float,
) -> float:
    """Compute monotonic cooling gamma_t for the selected schedule."""
    if gamma_0 <= 0 or gamma_min <= 0:
        raise ValueError("gamma_0 and gamma_min must be > 0")
    if gamma_min > gamma_0:
        raise ValueError("gamma_min must be <= gamma_0")
    if not (0 < gamma_decay <= 1.0):
        raise ValueError("gamma_decay must be in (0, 1]")

    t = max(0, int(cycle_idx))
    n = max(1, int(total_cycles))
    schedule_norm = str(schedule or "exponential").lower()

    if schedule_norm == "exponential":
        gamma_t = gamma_0 * (gamma_decay ** t)
    elif schedule_norm == "linear":
        progress = min(1.0, t / max(1, n - 1))
        gamma_t = gamma_0 + (gamma_min - gamma_0) * progress
    elif schedule_norm == "cosine":
        progress = min(1.0, t / max(1, n - 1))
        gamma_t = gamma_min + 0.5 * (gamma_0 - gamma_min) * (1 + np.cos(np.pi * progress))
    else:
        raise ValueError(f"Unknown cooling schedule '{schedule}'. Choose exponential, linear, or cosine.")

    return float(max(gamma_min, gamma_t))
