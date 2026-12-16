#!/usr/bin/env python3
"""
RWS Reagent class with Boltzmann-weighted Bayesian updates.
Ported from TS_2025/src/rws_reagent.py
"""

import math
from typing import Any, Dict, Optional

import numpy as np
from rdkit import Chem


class Reagent:
    """
    Reagent class for RWS with Boltzmann-weighted Bayesian updates.
    """
    
    def __init__(self, reagent_name: str, smiles: str):
        """
        Initialize a reagent.
        
        Args:
            reagent_name: Reagent name/identifier
            smiles: SMILES string for the reagent
        """
        self.reagent_name = reagent_name
        self.smiles = smiles
        self.mol = Chem.MolFromSmiles(self.smiles)
        self.scores_batch = []
        self.n = 0  # Number of observations (scores) collected for this reagent
        # Will be initialized during init_prior
        self.var_score_known: Optional[float] = None
        self.std_score_known: Optional[float] = None
        self.posterior_mean: Optional[float] = None
        self.posterior_std: Optional[float] = None
        self.sum_w: Optional[float] = None

    def init_prior(self, prior_mean_score: float, prior_std_score: float):
        """
        Initialize prior distribution from the score distribution seen across all reagents during warmup.
        
        Args:
            prior_mean_score: Mean of the prior distribution
            prior_std_score: Standard deviation of the prior distribution (can be 0 if all scores identical)
        """
        self.var_score_known = prior_std_score**2
        self.posterior_std = prior_std_score
        self.posterior_mean = prior_mean_score
        self.std_score_known = prior_std_score
        # When std=0, exp(mean/0) is undefined, so we set sum_w to 1.0 (uniform weighting)
        if self.std_score_known == 0 or self.std_score_known < 1e-10:
            self.sum_w = 1.0
        else:
            self.sum_w = math.exp(self.posterior_mean / self.std_score_known)

    def single_update(self, observed_value: float):
        """
        Perform Bayesian update of the posterior mean and standard deviation using Boltzmann weighting.
        
        Args:
            observed_value: New score collected for the reagent
        """
        self.n += 1  # Increment observation count
        # The posterior variance now serves as the prior
        prior_var = self.posterior_std**2
        denominator = prior_var + self.var_score_known
        
        # Handle std=0 case: when all scores are identical, use simple average
        if self.std_score_known == 0 or self.std_score_known < 1e-10:
            # All scores are identical, use simple average (no Boltzmann weighting)
            self.sum_w += 1.0
            self.posterior_mean = self.posterior_mean + (1.0 / self.sum_w) * (observed_value - self.posterior_mean)
            # std remains 0 (all scores identical)
            self.posterior_std = 0.0
        else:
            # mean --> Boltzmann weighted average
            w = math.exp(observed_value / self.std_score_known)
            self.sum_w += w
            self.posterior_mean = self.posterior_mean + (w / self.sum_w) * (observed_value - self.posterior_mean)
            # std
            numerator = prior_var * self.var_score_known
            self.posterior_std = np.sqrt(numerator / denominator)

    def add_score(self, score: float):
        """
        Add a score to the batch for later batch update.
        
        Args:
            score: Score to add to batch
        """
        self.scores_batch.append(score)
        self.n += 1  # Increment observation count

    def multiple_update(self):
        """
        Perform batch update using all scores collected in scores_batch.
        Uses Boltzmann-weighted average for the mean update.
        """
        if self.scores_batch:
            n = len(self.scores_batch)
            prior_var = self.posterior_std**2
            denominator = n * prior_var + self.var_score_known
            
            scores_batch = np.array(self.scores_batch)
            
            # Handle std=0 case: when all scores are identical, use simple average
            if self.std_score_known == 0 or self.std_score_known < 1e-10:
                # All scores are identical, use simple average (no Boltzmann weighting)
                mean_batch = np.mean(scores_batch)
                w_sum_batch = n  # Uniform weights
                self.sum_w += w_sum_batch
                self.posterior_mean = self.posterior_mean + (w_sum_batch / self.sum_w) * (mean_batch - self.posterior_mean)
                # std remains 0 (all scores identical)
                self.posterior_std = 0.0
            else:
                # mean --> Boltzmann weighted average
                w_batch = np.exp(scores_batch / self.std_score_known)
                mean_batch = np.average(scores_batch, weights=w_batch)
                w_sum_batch = np.sum(w_batch)
                self.sum_w += w_sum_batch
                self.posterior_mean = self.posterior_mean + (w_sum_batch / self.sum_w) * (mean_batch - self.posterior_mean)
                # std
                numerator = prior_var * self.var_score_known
                self.posterior_std = np.sqrt(numerator / denominator)
            
            # reset scores_batch for next batch update
            self.scores_batch = []

    def to_dict(self) -> Dict[str, Any]:
        """
        Serialize posterior state for checkpointing (no RDKit mol).
        Used to save/restore reagent state so search can resume after preemption.
        """
        return {
            "smiles": self.smiles,
            "posterior_mean": self.posterior_mean,
            "posterior_std": self.posterior_std,
            "var_score_known": self.var_score_known,
            "std_score_known": self.std_score_known,
            "sum_w": self.sum_w,
            "n": self.n,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any], reagent_name: Optional[str] = None) -> "Reagent":
        """
        Restore a Reagent from a checkpoint dict (e.g. from load_checkpoint).
        Creates Reagent(smiles), sets posterior state, leaves scores_batch empty.
        """
        smiles = d["smiles"]
        name = reagent_name if reagent_name is not None else smiles
        r = cls(reagent_name=name, smiles=smiles)
        r.posterior_mean = d["posterior_mean"]
        r.posterior_std = d["posterior_std"]
        r.var_score_known = d["var_score_known"]
        r.std_score_known = d["std_score_known"]
        r.sum_w = d["sum_w"]
        r.n = d["n"]
        r.scores_batch = []
        return r

