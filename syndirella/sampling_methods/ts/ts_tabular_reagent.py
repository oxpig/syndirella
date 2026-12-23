#!/usr/bin/env python3
"""
Tabular Thompson Sampling reagent with Normal-Normal conjugate Bayesian updates.

Ported from the original TS repository (Klarich et al. 2024) (TS/reagent.py) with minor adaptations:
  - to_dict / from_dict for checkpointing
  - optional reagent_name (defaults to smiles)
  - no RDKit mol object (not needed for lookup-only evaluation)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np


class TabularTSReagent:
    """
    Bayesian reagent for tabular Thompson Sampling.

    Maintains a Normal posterior over the reagent's expected score and performs
    Normal-Normal conjugate updates each time a score is observed.

    Phases:
      "warmup" — scores are collected into initial_scores (not yet integrated).
      "search" — init_given_prior() has been called; scores update the posterior.
    """

    __slots__ = [
        "reagent_name",
        "smiles",
        "initial_scores",
        "known_var",
        "current_mean",
        "current_std",
        "current_phase",
    ]

    def __init__(self, smiles: str, reagent_name: Optional[str] = None) -> None:
        self.smiles: str = smiles
        self.reagent_name: str = reagent_name if reagent_name is not None else smiles
        self.initial_scores: List[float] = []
        self.known_var: Optional[float] = None
        self.current_phase: str = "warmup"
        self.current_mean: float = 0.0
        self.current_std: float = 0.0

    # ──────────────────────────────────────────────────────────────────────────
    # Score update
    # ──────────────────────────────────────────────────────────────────────────

    def add_score(self, score: float) -> None:
        """
        Record an observed score.

        During warmup: appended to initial_scores (replayed during init_given_prior).
        During search: Normal-Normal conjugate posterior update.
        """
        if self.current_phase == "warmup":
            self.initial_scores.append(float(score))
        elif self.current_phase == "search":
            current_var = self.current_std ** 2
            self.current_mean = self._update_mean(current_var, float(score))
            self.current_std = self._update_std(current_var)
        else:
            raise ValueError(
                f"current_phase must be 'warmup' or 'search', got {self.current_phase!r}"
            )

    # ──────────────────────────────────────────────────────────────────────────
    # Sampling
    # ──────────────────────────────────────────────────────────────────────────

    def sample(self) -> float:
        """Sample from the current Normal posterior. Only valid after init_given_prior()."""
        if self.current_phase != "search":
            raise ValueError(
                "Must call init_given_prior() before sampling from reagent "
                f"{self.reagent_name!r}"
            )
        return float(np.random.normal(loc=self.current_mean, scale=self.current_std))

    # ──────────────────────────────────────────────────────────────────────────
    # Initialise from prior (called once after warmup)
    # ──────────────────────────────────────────────────────────────────────────

    def init_given_prior(self, prior_mean: float, prior_std: float) -> None:
        """
        Transition from warmup to search phase.

        Sets the prior distribution, stores known_var = prior_std², then replays
        all warmup scores as posterior updates.

        :param prior_mean: Mean of the global warmup prior (mean across all warmup scores).
        :param prior_std:  Std of the global warmup prior (std across all warmup scores).
        """
        if self.current_phase != "warmup":
            raise ValueError(
                f"Reagent {self.reagent_name!r} has already been initialized "
                f"(current_phase={self.current_phase!r})"
            )
        if not self.initial_scores:
            raise ValueError(
                f"Reagent {self.reagent_name!r} has no warmup scores; "
                "cannot initialize prior."
            )
        self.current_mean = float(prior_mean)
        self.current_std = float(prior_std)
        self.known_var = float(prior_std) ** 2
        self.current_phase = "search"
        # Replay warmup observations to update the posterior
        for score in self.initial_scores:
            self.add_score(score)

    # ──────────────────────────────────────────────────────────────────────────
    # Internal Bayesian update helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _update_mean(self, current_var: float, observed_value: float) -> float:
        """Normal-Normal conjugate mean update."""
        numerator = current_var * observed_value + self.known_var * self.current_mean
        denominator = current_var + self.known_var
        return numerator / denominator

    def _update_std(self, current_var: float) -> float:
        """Normal-Normal conjugate std update."""
        numerator = current_var * self.known_var
        denominator = current_var + self.known_var
        return float(np.sqrt(numerator / denominator))

    # ──────────────────────────────────────────────────────────────────────────
    # Serialisation
    # ──────────────────────────────────────────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        return {
            "smiles": self.smiles,
            "reagent_name": self.reagent_name,
            "initial_scores": list(self.initial_scores),
            "known_var": self.known_var,
            "current_mean": self.current_mean,
            "current_std": self.current_std,
            "current_phase": self.current_phase,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TabularTSReagent":
        obj: "TabularTSReagent" = cls.__new__(cls)
        obj.smiles = d["smiles"]
        obj.reagent_name = d.get("reagent_name", d["smiles"])
        obj.initial_scores = list(d.get("initial_scores", []))
        obj.known_var = d.get("known_var")
        obj.current_mean = float(d.get("current_mean", 0.0))
        obj.current_std = float(d.get("current_std", 0.0))
        obj.current_phase = d.get("current_phase", "warmup")
        return obj

    def __repr__(self) -> str:
        return (
            f"TabularTSReagent(name={self.reagent_name!r}, "
            f"phase={self.current_phase!r}, "
            f"mean={self.current_mean:.4f}, std={self.current_std:.4f})"
        )
