#!/usr/bin/env python3
"""
Tabular Thompson Sampling sampler.

Implements true Thompson Sampling (argmax of sampled Normal posteriors) with:
  - Matrix-based warmup, shared with the other samplers
  - Serial, one-evaluation-per-cycle search (no batch accumulation)
  - Normal-Normal conjugate Bayesian updates via TabularTSReagent
  - Incremental CSV output compatible with make_presentation_figures_13may.py

This is intentionally NOT batched; the search loop is fully serial.
"""

from __future__ import annotations

import gzip
import logging
import os
import pickle
import random
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from syndirella.sampling_methods.ts_rws.ts_tabular_reagent import TabularTSReagent
from syndirella.sampling_methods.ts_rws.disallow_tracker import DisallowTracker

logger = logging.getLogger(__name__)

CHECKPOINT_FILENAME = "tabular_ts_checkpoint.pkl.gz"
CHECKPOINT_VERSION = 1


# ──────────────────────────────────────────────────────────────────────────────
# Checkpoint helpers
# ──────────────────────────────────────────────────────────────────────────────

def load_ts_checkpoint(output_dir: str) -> Optional[Dict[str, Any]]:
    """Load checkpoint from output_dir. Returns None if absent or invalid."""
    path = os.path.join(output_dir, CHECKPOINT_FILENAME)
    if not os.path.isfile(path):
        return None
    try:
        with gzip.open(path, "rb") as f:
            payload = pickle.load(f)
        if payload.get("version") != CHECKPOINT_VERSION:
            logger.warning(
                "Checkpoint version %s != %s; ignoring.",
                payload.get("version"),
                CHECKPOINT_VERSION,
            )
            return None
        return payload
    except Exception as e:
        logger.warning("Failed to load checkpoint from %s: %s", path, e)
        return None


# ──────────────────────────────────────────────────────────────────────────────
# Reagent factory
# ──────────────────────────────────────────────────────────────────────────────

def _create_ts_reagents_from_list(smiles_list: List[str]) -> List[TabularTSReagent]:
    """Create a list of TabularTSReagent objects from a list of SMILES strings."""
    reagents = []
    for smiles in smiles_list:
        if not smiles or not isinstance(smiles, str):
            continue
        reagents.append(TabularTSReagent(smiles=smiles.strip()))
    return reagents


def _create_ts_reagents_from_pkl_gz(filepath: str) -> List[TabularTSReagent]:
    """Create TabularTSReagent objects from a syndirella .pkl.gz reagent file."""
    with gzip.open(filepath, "rb") as f:
        df = pickle.load(f)

    smiles_col = next(
        (c for c in df.columns if "smiles" in c.lower()), None
    )
    if smiles_col is None:
        raise ValueError(f"No SMILES column found in {filepath}")

    reagents = []
    for idx, row in df.iterrows():
        smiles = row[smiles_col]
        if pd.isna(smiles) or not smiles:
            continue
        name = str(row.get("name", f"reagent-{idx}"))
        reagents.append(TabularTSReagent(smiles=str(smiles), reagent_name=name))
    return reagents


# ──────────────────────────────────────────────────────────────────────────────
# Main sampler
# ──────────────────────────────────────────────────────────────────────────────

class TabularTSSampler:
    """
    True (tabular) Thompson Sampling sampler for combinatorial reagent libraries.

    Warmup uses the same matrix-based parallel pairing as the other samplers so that
    every reagent is evaluated at least once per warmup trial.

    Search is strictly serial: one reagent pair is selected per cycle by taking
    the argmax of samples drawn from each reagent's current Normal posterior.
    """

    def __init__(
        self,
        evaluator=None,
        seed: Optional[int] = None,
        output_dir: Optional[str] = None,
        save_incremental_csv: bool = True,
        series_id: Optional[str] = None,
    ) -> None:
        """
        Args:
            evaluator:             DatabaseLookupEvaluator (must implement lookup_by_reactants).
            seed:                  Optional RNG seed for reproducibility.
            output_dir:            Directory for incremental CSV and checkpoint output.
            save_incremental_csv:  Write CSV rows as they are evaluated.
            series_id:             series_id passed through to the evaluator's lookup, for
                                    evaluators backed by a multi-series lookup table.
        """
        self.evaluator = evaluator
        self.seed = seed
        self.output_dir = output_dir
        self.save_incremental_csv = save_incremental_csv
        self.series_id = series_id

        self.reagent_lists: List[List[TabularTSReagent]] = []
        self.num_prods: int = 0
        self.num_warmup: Optional[int] = None
        self.hide_progress: bool = False
        self._disallow_tracker: Optional[DisallowTracker] = None

        # Tracking
        self._all_results: List[Dict[str, Any]] = []

    # ──────────────────────────────────────────────────────────────────────────
    # Setup
    # ──────────────────────────────────────────────────────────────────────────

    def read_reagents_from_lists(
        self,
        reagent_lists: List[List[str]],
        num_to_select: Optional[int] = None,
    ) -> None:
        """Populate self.reagent_lists from lists of SMILES strings."""
        self.reagent_lists = []
        for smiles_list in reagent_lists:
            rg_list = _create_ts_reagents_from_list(smiles_list)
            if num_to_select is not None and len(rg_list) > num_to_select:
                rg_list = rg_list[:num_to_select]
            self.reagent_lists.append(rg_list)
        self.num_prods = int(np.prod([len(x) for x in self.reagent_lists]))
        self._disallow_tracker = DisallowTracker([len(x) for x in self.reagent_lists])
        logger.info("%.2e possible products", self.num_prods)

    def read_reagents_from_files(
        self,
        reagent_file_list: List[str],
        num_to_select: Optional[int] = None,
    ) -> None:
        """Populate self.reagent_lists from .pkl.gz files."""
        self.reagent_lists = []
        for filepath in reagent_file_list:
            rg_list = _create_ts_reagents_from_pkl_gz(filepath)
            if num_to_select is not None and len(rg_list) > num_to_select:
                rg_list = rg_list[:num_to_select]
            self.reagent_lists.append(rg_list)
        self.num_prods = int(np.prod([len(x) for x in self.reagent_lists]))
        self._disallow_tracker = DisallowTracker([len(x) for x in self.reagent_lists])
        logger.info("%.2e possible products", self.num_prods)

    def set_evaluator(self, evaluator) -> None:
        self.evaluator = evaluator

    def set_hide_progress(self, hide_progress: bool) -> None:
        self.hide_progress = hide_progress

    def get_num_prods(self) -> int:
        return self.num_prods

    # ──────────────────────────────────────────────────────────────────────────
    # Evaluator helper
    # ──────────────────────────────────────────────────────────────────────────

    def _lookup_pair(self, r1_smiles: str, r2_smiles: str) -> Tuple[float, float]:
        """
        Evaluate one reagent pair via the lookup evaluator.

        Returns (score, rmsd).  Score is np.nan if not found.
        """
        if self.evaluator is None:
            return np.nan, np.nan

        if hasattr(self.evaluator, "lookup_by_reactants"):
            result = self.evaluator.lookup_by_reactants(r1_smiles, r2_smiles, self.series_id)
            score = result.get("score", np.nan)
            rmsd = result.get("rmsd", np.nan)
        else:
            score = self.evaluator.evaluate(
                {"r1_smiles": r1_smiles, "r2_smiles": r2_smiles},
                r1_smiles=r1_smiles,
                r2_smiles=r2_smiles,
                series_id=self.series_id,
            )
            rmsd = np.nan

        score = float(score) if pd.notna(score) else np.nan
        rmsd = float(rmsd) if pd.notna(rmsd) else np.nan
        return score, rmsd

    # ──────────────────────────────────────────────────────────────────────────
    # Warm-up (matrix-based, same layout as the other samplers)
    # ──────────────────────────────────────────────────────────────────────────

    def warm_up(
        self,
        num_warmup_trials: int = 1,
        results_filename: str = "ts_results.csv",
        max_warmup_pairs: Optional[int] = None,
    ) -> int:
        """
        Warm-up phase: pair every reagent with random partners using the same
        shuffled-matrix approach as the other samplers.

        Each pair is evaluated once; scores accumulate in reagent.initial_scores.
        After all pairs are evaluated, global prior statistics are computed and
        each reagent transitions to the search phase via init_given_prior().

        Returns the number of warmup evaluations attempted.
        """
        # ── Build matrix pairs ────────────────────────────────────────────────
        reagent_count_list = [len(x) for x in self.reagent_lists]
        idx_max = int(np.argmax(reagent_count_list))
        rmax = reagent_count_list[idx_max]

        pack = []
        for cnt in reagent_count_list:
            if cnt < rmax:
                pack.append((1, rmax // cnt, rmax % cnt))
            else:
                pack.append((0,))

        pairs: List[List[int]] = []
        for _ in range(num_warmup_trials):
            matrix = []
            for j, nr in enumerate(reagent_count_list):
                idx_r = list(range(nr))
                random.shuffle(idx_r)
                if pack[j][0]:
                    matrix.append(idx_r * pack[j][1] + idx_r[: pack[j][2]])
                else:
                    matrix.append(idx_r)
            pairs.extend(np.array(matrix).transpose().tolist())

        if max_warmup_pairs is not None and len(pairs) > max_warmup_pairs:
            logger.info(
                "Limiting warmup from %d to %d pairs", len(pairs), max_warmup_pairs
            )
            pairs = pairs[:max_warmup_pairs]

        logger.info("Warmup: %d pairs to evaluate (%d trials)", len(pairs), num_warmup_trials)

        # ── Evaluate pairs one at a time ──────────────────────────────────────
        warmup_scores: List[float] = []
        warmup_rows: List[Dict[str, Any]] = []
        step = 0

        for pair in tqdm(pairs, desc="Warmup", disable=self.hide_progress):
            r1_idx = pair[0] if len(pair) > 0 else 0
            r2_idx = pair[1] if len(pair) > 1 else 0
            r1_reagent = self.reagent_lists[0][r1_idx]
            r2_reagent = self.reagent_lists[1][r2_idx] if len(self.reagent_lists) > 1 else r1_reagent

            score, rmsd = self._lookup_pair(r1_reagent.smiles, r2_reagent.smiles)

            if np.isfinite(score):
                warmup_scores.append(score)
                for pos_idx, r_idx in enumerate(pair):
                    self.reagent_lists[pos_idx][r_idx].add_score(score)

            # Register this pair so it cannot be re-evaluated during search
            if self._disallow_tracker is not None:
                self._disallow_tracker.update(list(pair))

            warmup_rows.append({
                "step": step,
                "phase": "warmup",
                "r1": r1_reagent.smiles,
                "r2": r2_reagent.smiles,
                "score": score,
                "rmsd": rmsd,
                "timestamp": datetime.now().isoformat(),
            })
            step += 1

        if not warmup_scores:
            raise ValueError(
                f"No finite scores during warmup ({len(pairs)} pairs evaluated). "
                "Check the evaluator and reagent files."
            )

        logger.info(
            "Warmup score stats: cnt=%d, mean=%.4f, std=%.4f, min=%.4f, max=%.4f",
            len(warmup_scores),
            np.mean(warmup_scores),
            np.std(warmup_scores),
            np.min(warmup_scores),
            np.max(warmup_scores),
        )

        # ── Compute prior and initialise reagents ─────────────────────────────
        prior_mean = float(np.mean(warmup_scores))
        prior_std = float(np.std(warmup_scores))
        if prior_std < 1e-10:
            logger.warning(
                "All warmup scores are identical (std=%.6f); using prior_std=0.1 to avoid "
                "divide-by-zero in conjugate updates.",
                prior_std,
            )
            prior_std = 0.1

        for pos_idx, rg_list in enumerate(self.reagent_lists):
            for j, reagent in enumerate(rg_list):
                try:
                    reagent.init_given_prior(prior_mean=prior_mean, prior_std=prior_std)
                except ValueError:
                    # No warmup scores for this reagent — use prior as-is
                    logger.debug(
                        "Reagent %s (pos=%d, idx=%d) had no warmup scores; "
                        "initialising with global prior.",
                        reagent.reagent_name,
                        pos_idx,
                        j,
                    )
                    reagent.known_var = prior_std ** 2
                    reagent.current_mean = prior_mean
                    reagent.current_std = prior_std
                    reagent.current_phase = "search"

        self.num_warmup = len(pairs)

        # ── Write warmup rows to CSV ──────────────────────────────────────────
        if self.save_incremental_csv and warmup_rows and results_filename:
            self._write_rows_to_csv(warmup_rows, results_filename, write_header=True)

        self._all_results.extend(warmup_rows)
        return len(pairs)

    # ──────────────────────────────────────────────────────────────────────────
    # Search (serial argmax Thompson Sampling)
    # ──────────────────────────────────────────────────────────────────────────

    def search(
        self,
        num_cycles: int = 50000,
        stop: int = 5000,
        results_filename: str = "ts_results.csv",
    ) -> List[Dict[str, Any]]:
        """
        Serial Thompson Sampling search.

        Each cycle:
          1. Randomise component order.
          2. For each component: draw Normal(mu, std) samples for every reagent;
             select the argmax.
          3. Look up the selected pair.
          4. Update the selected reagents' posteriors.

        Stops early when `stop` consecutive cycles pick an already-evaluated pair.

        Args:
            num_cycles:       Maximum number of search evaluations.
            stop:             Consecutive-duplicate termination threshold.
            results_filename: Filename for incremental CSV output.

        Returns:
            List of result row dicts (search phase only).
        """
        rng = np.random.default_rng(self.seed)
        n_components = len(self.reagent_lists)

        search_rows: List[Dict[str, Any]] = []
        n_exhausted = 0  # consecutive cycles where all choices are NaN (space exhausted)

        # CSV file already has warmup header if warmup was run
        _results_path = (
            os.path.join(self.output_dir, results_filename)
            if (self.output_dir and results_filename)
            else None
        )
        search_header_written = bool(
            _results_path and self.save_incremental_csv and os.path.isfile(_results_path)
        )

        logger.info(
            "Starting serial TS search: num_cycles=%d, stop=%d", num_cycles, stop
        )

        with tqdm(
            total=num_cycles,
            desc="TS Search",
            disable=self.hide_progress,
        ) as pbar:
            for step in range(num_cycles):

                # ── Sample one index per component (with disallow masking) ─────
                component_order = random.sample(range(n_components), n_components)
                selected = [DisallowTracker.Empty] * n_components
                cycle_ok = True

                for comp_idx in component_order:
                    rg_list = self.reagent_lists[comp_idx]
                    stds = np.array([r.current_std for r in rg_list])
                    mus = np.array([r.current_mean for r in rg_list])
                    sampled = rng.normal(size=len(rg_list)) * stds + mus

                    # Apply disallow mask for already-evaluated combinations
                    if self._disallow_tracker is not None:
                        query = list(selected)
                        query[comp_idx] = DisallowTracker.To_Fill
                        disallowed = self._disallow_tracker.get_disallowed_selection_mask(query)
                        if disallowed:
                            sampled[np.array(list(disallowed))] = np.nan

                    if np.all(np.isnan(sampled)):
                        logger.warning(
                            "Step %d: all reagents disallowed for component %d — space may be exhausted.",
                            step, comp_idx,
                        )
                        cycle_ok = False
                        break

                    selected[comp_idx] = int(np.nanargmax(sampled))

                if not cycle_ok:
                    n_exhausted += 1
                    if n_exhausted >= stop:
                        logger.info(
                            "Stop criterion reached: %d consecutive exhausted cycles at step %d.",
                            n_exhausted, step,
                        )
                        break
                    pbar.update(1)
                    continue
                n_exhausted = 0

                # Register this pair so it won't be sampled again
                if self._disallow_tracker is not None:
                    self._disallow_tracker.update(selected)

                # ── Evaluate ──────────────────────────────────────────────────
                r1_reagent = self.reagent_lists[0][selected[0]]
                r2_reagent = (
                    self.reagent_lists[1][selected[1]]
                    if n_components > 1
                    else r1_reagent
                )
                score, rmsd = self._lookup_pair(r1_reagent.smiles, r2_reagent.smiles)

                # ── Posterior update ──────────────────────────────────────────
                if np.isfinite(score):
                    for comp_idx, r_idx in enumerate(selected):
                        self.reagent_lists[comp_idx][r_idx].add_score(score)

                # ── Record ────────────────────────────────────────────────────
                row = {
                    "step": step,
                    "phase": "search",
                    "r1": r1_reagent.smiles,
                    "r2": r2_reagent.smiles,
                    "score": score,
                    "rmsd": rmsd,
                    "timestamp": datetime.now().isoformat(),
                }
                search_rows.append(row)

                # ── Incremental write (one row at a time) ─────────────────────
                if self.save_incremental_csv and results_filename:
                    write_header = not search_header_written
                    self._write_rows_to_csv([row], results_filename, write_header=write_header)
                    search_header_written = True

                pbar.update(1)

                if step % 1000 == 0 and search_rows:
                    n_found = sum(1 for r in search_rows if np.isfinite(r["score"]))
                    logger.info(
                        "Step %d/%d | unique pairs evaluated: %d | finite scores: %d",
                        step,
                        num_cycles,
                        len(search_rows),
                        n_found,
                    )

        logger.info(
            "Search complete: %d cycles run, %d pairs evaluated",
            len(search_rows),
            len(search_rows),
        )
        self._all_results.extend(search_rows)
        return search_rows

    # ──────────────────────────────────────────────────────────────────────────
    # Batched search (round-based, mirrors surrogate-AL acquisition loop)
    # ──────────────────────────────────────────────────────────────────────────

    def search_batched(
        self,
        target_samples: int,
        batch_size: int,
        n_batches: int,
        results_filename: str = "ts_results.csv",
        max_attempts_per_batch: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Batched Thompson Sampling search.

        Acquires molecules the same way the surrogate-AL methods do (see
        surrogate_al/loop.py): each round freezes every reagent's current
        posterior, repeatedly draws from it to fill a batch of unseen pairs,
        evaluates the whole batch, then performs Bayesian updates once at
        round-end. The only difference from the surrogate methods is that the
        "predictive distribution" sampled from is each reagent's own
        Normal-Normal conjugate posterior (TabularTSReagent) rather than a
        surrogate model's prediction.

        Each round:
          1. Freeze every reagent's (current_mean, current_std) — these do not
             change mid-round, even if the same reagent is drawn again.
          2. Repeatedly draw one Normal sample per reagent for r1 and r2 and
             take the argmax of each, until `batch_size` unseen pairs have
             been collected (or `max_attempts_per_batch` draws are exhausted).
          3. Evaluate the whole batch via the lookup evaluator.
          4. Apply `add_score()` once per touched reagent, in batch order, so
             posteriors reflect the round's observations before the next round.

        Blacklisting mirrors loop.py's pruned/evaluated/pending key sets, keyed
        on (r1_smiles, r2_smiles): once a pair is seen as a duplicate it is
        permanently blacklisted for the remainder of the run.

        Args:
            target_samples:         Total number of pairs to evaluate (post-warmup).
            batch_size:             Target number of unseen pairs to fill per round.
            n_batches:              Maximum number of rounds to run.
            results_filename:       Filename for incremental CSV output.
            max_attempts_per_batch: Cap on TS draws per round before giving up on
                                    filling the batch (defaults to 20x batch_size).

        Returns:
            List of result row dicts (search phase only).
        """
        if len(self.reagent_lists) < 2:
            raise ValueError("search_batched requires two reagent components (r1, r2).")

        rng = np.random.default_rng(self.seed)
        r1_list = self.reagent_lists[0]
        r2_list = self.reagent_lists[1]

        if max_attempts_per_batch is None:
            max_attempts_per_batch = max(batch_size * 20, 1000)

        # Run-scoped permanent blacklist, mirroring loop.py's pruned/evaluated/pending sets.
        evaluated_keys: set = set()
        pending_keys: set = set()
        pruned_keys: set = set()

        _results_path = (
            os.path.join(self.output_dir, results_filename)
            if (self.output_dir and results_filename)
            else None
        )
        search_header_written = bool(
            _results_path and self.save_incremental_csv and os.path.isfile(_results_path)
        )

        logger.info(
            "Starting batched TS search: target_samples=%d, batch_size=%d, n_batches=%d",
            target_samples, batch_size, n_batches,
        )

        all_search_rows: List[Dict[str, Any]] = []
        step = 0
        n_evaluated = 0

        for round_idx in range(1, n_batches + 1):
            if n_evaluated >= target_samples:
                logger.info(
                    "Target samples (%d) reached before round %d; stopping.",
                    target_samples, round_idx,
                )
                break

            # ── Freeze posteriors for the whole round ─────────────────────────
            r1_mu = np.array([r.current_mean for r in r1_list], dtype=np.float64)
            r1_std = np.array([r.current_std for r in r1_list], dtype=np.float64)
            r2_mu = np.array([r.current_mean for r in r2_list], dtype=np.float64)
            r2_std = np.array([r.current_std for r in r2_list], dtype=np.float64)

            round_target = min(batch_size, target_samples - n_evaluated)
            batch: List[Dict[str, Any]] = []
            attempts = 0

            while len(batch) < round_target and attempts < max_attempts_per_batch:
                attempts += 1

                r1_sampled = rng.normal(size=len(r1_list)) * r1_std + r1_mu
                r2_sampled = rng.normal(size=len(r2_list)) * r2_std + r2_mu
                if not np.isfinite(r1_sampled).any() or not np.isfinite(r2_sampled).any():
                    logger.warning(
                        "Round %d: non-finite TS draw encountered; skipping attempt %d.",
                        round_idx, attempts,
                    )
                    continue

                r1_idx = int(np.nanargmax(r1_sampled))
                r2_idx = int(np.nanargmax(r2_sampled))
                r1_reagent = r1_list[r1_idx]
                r2_reagent = r2_list[r2_idx]
                key = (r1_reagent.smiles, r2_reagent.smiles)

                if key in pruned_keys:
                    continue  # already blacklisted this run; silently skip
                if key in evaluated_keys or key in pending_keys:
                    # First time we see this as a duplicate — permanently blacklist it
                    pruned_keys.add(key)
                    continue

                pending_keys.add(key)
                batch.append({"r1_idx": r1_idx, "r2_idx": r2_idx, "r1": r1_reagent, "r2": r2_reagent, "key": key})

            if not batch:
                logger.info(
                    "Round %d: no unseen pairs found after %d attempts "
                    "(candidate space likely exhausted). Stopping.",
                    round_idx, attempts,
                )
                break

            if len(batch) < round_target:
                logger.info(
                    "Round %d: batch partially filled %d/%d after %d attempts "
                    "(candidate space likely exhausted).",
                    round_idx, len(batch), round_target, attempts,
                )

            # ── Evaluate the whole batch (frozen-posterior phase) ─────────────
            round_rows: List[Dict[str, Any]] = []
            for entry in batch:
                r1_reagent = entry["r1"]
                r2_reagent = entry["r2"]
                score, rmsd = self._lookup_pair(r1_reagent.smiles, r2_reagent.smiles)
                entry["score"] = score

                round_rows.append({
                    "step": step,
                    "phase": "search",
                    "r1": r1_reagent.smiles,
                    "r2": r2_reagent.smiles,
                    "score": score,
                    "rmsd": rmsd,
                    "timestamp": datetime.now().isoformat(),
                })
                step += 1

            # ── Bayesian updates once at round-end ────────────────────────────
            for entry in batch:
                key = entry["key"]
                pending_keys.discard(key)
                evaluated_keys.add(key)
                score = entry["score"]
                if np.isfinite(score):
                    entry["r1"].add_score(score)
                    entry["r2"].add_score(score)
                if self._disallow_tracker is not None:
                    self._disallow_tracker.update([entry["r1_idx"], entry["r2_idx"]])

            all_search_rows.extend(round_rows)
            n_evaluated += len(round_rows)

            # ── Incremental write ──────────────────────────────────────────────
            if self.save_incremental_csv and results_filename and round_rows:
                write_header = not search_header_written
                self._write_rows_to_csv(round_rows, results_filename, write_header=write_header)
                search_header_written = True

            n_found = sum(1 for r in round_rows if np.isfinite(r["score"]))
            logger.info(
                "Round %d/%d complete | batch=%d | finite scores=%d | total evaluated=%d/%d",
                round_idx, n_batches, len(round_rows), n_found, n_evaluated, target_samples,
            )

        logger.info(
            "Batched search complete: %d pairs evaluated across %d round(s)",
            len(all_search_rows),
            min(round_idx, n_batches) if all_search_rows else 0,
        )
        self._all_results.extend(all_search_rows)
        return all_search_rows

    # ──────────────────────────────────────────────────────────────────────────
    # CSV helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _write_rows_to_csv(
        self,
        rows: List[Dict[str, Any]],
        results_filename: str,
        write_header: bool = False,
    ) -> None:
        """Append rows to the results CSV in output_dir."""
        if not rows or not self.output_dir:
            return
        path = os.path.join(self.output_dir, results_filename)
        os.makedirs(self.output_dir, exist_ok=True)
        df = pd.DataFrame(rows)
        df.to_csv(
            path,
            mode="w" if write_header else "a",
            header=write_header,
            index=False,
            na_rep="nan",
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Checkpoint
    # ──────────────────────────────────────────────────────────────────────────

    def save_checkpoint(
        self,
        output_dir: str,
        seen_pairs: set,
        count: int,
    ) -> str:
        """Save a lightweight checkpoint (seen pairs + reagent posteriors)."""
        payload = {
            "version": CHECKPOINT_VERSION,
            "count": count,
            "seen_pairs": seen_pairs,
            "reagent_state": [
                [r.to_dict() for r in rg_list]
                for rg_list in self.reagent_lists
            ],
        }
        path = os.path.join(output_dir, CHECKPOINT_FILENAME)
        with gzip.open(path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Saved TS checkpoint to %s (count=%d, uniq=%d)", path, count, len(seen_pairs))
        return path
