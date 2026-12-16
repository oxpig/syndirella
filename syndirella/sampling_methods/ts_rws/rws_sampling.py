#!/usr/bin/env python3
"""
RWS Sampler class with roulette wheel selection and thermal cycling.
Ported from TS_2025/src/rws_sampling.py, adapted for Fragmenstein integration.
"""

import gzip
import logging
import os
import pickle
import random
import json
from datetime import datetime
from typing import Any, List, Optional, Tuple, Dict, Callable

import numpy as np
import pandas as pd
from rdkit import Chem
from tqdm.auto import tqdm

from syndirella.sampling_methods.ts_rws.rws_reagent import Reagent
from syndirella.sampling_methods.ts_rws.rws_utils import read_reagents, create_reagents_from_list

logger = logging.getLogger(__name__)

CHECKPOINT_FILENAME = "rws_checkpoint.pkl.gz"
REAGENT_STATS_FILENAME = "reagent_stats_over_iterations.pkl.gz"
CYCLE_METRICS_FILENAME = "rws_cycle_metrics.csv"
CHECKPOINT_VERSION = 1


def load_checkpoint(output_dir: str) -> Optional[Dict[str, Any]]:
    """
    Load checkpoint dict from output_dir if present. Returns None if file missing or invalid.
    Caller is responsible for restoring reagent_lists from payload["reagent_state"].
    """
    path = os.path.join(output_dir, CHECKPOINT_FILENAME)
    if not os.path.isfile(path):
        return None
    try:
        with gzip.open(path, "rb") as f:
            payload = pickle.load(f)
        if payload.get("version") != CHECKPOINT_VERSION:
            logger.warning(f"Checkpoint version {payload.get('version')} != {CHECKPOINT_VERSION}; ignoring.")
            return None
        return payload
    except Exception as e:
        logger.warning(f"Failed to load checkpoint from {path}: {e}")
        return None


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


class RWSSampler:
    """
    Roulette Wheel Selection sampler with thermal cycling.
    Adapted from TS_2025 to work with Fragmenstein pose placement.
    """
    
    def __init__(self, 
                 processes: int, 
                 scaling: float, 
                 log_filename: Optional[str] = None,
                 fitter=None,
                 evaluator=None,
                 reaction_smarts: Optional[str] = None,
                 scaffold: Optional[str] = None,
                 output_dir: Optional[str] = None,
                 route_uuid: Optional[str] = None,
                 atom_diff_min: int = 0,
                 atom_diff_max: int = 10,
                 base_reactant_mols: Optional[Dict[int, Chem.Mol]] = None,
                 reaction_name: str = "RWS_Reaction",
                 save_results_incrementally: Optional[Callable] = None,
                 sampling_method: str = "roulette",
                 cooling_schedule: str = "exponential",
                 gamma_0: float = 1.0,
                 gamma_min: float = 0.1,
                 gamma_decay: float = 0.97,
                 seed: Optional[int] = None,
                 save_incremental_csv: bool = True,
                 series_id: Optional[str] = None):
        """
        Initialize RWS sampler.
        
        Args:
            processes: Number of processes (used for batch size calculation, not parallelization)
            scaling: Scaling factor for scores
            log_filename: Optional filename to write logging to
            fitter: SlipperFitter instance for pose placement
            evaluator: Evaluator instance for scoring
            reaction_smarts: Reaction SMARTS string
            scaffold: Scaffold SMILES string
            output_dir: Output directory
            route_uuid: Route UUID
            atom_diff_min: Minimum atom difference
            atom_diff_max: Maximum atom difference
            base_reactant_mols: Base reactant molecules
            reaction_name: Reaction name
            save_results_incrementally: Function to save results incrementally
            sampling_method: "roulette", "random", or "cooling_rws"
            cooling_schedule: Cooling schedule for cooling_rws (exponential, linear, cosine)
            gamma_0: Initial gamma for cooling_rws
            gamma_min: Minimum gamma for cooling_rws
            gamma_decay: Exponential decay factor for cooling_rws
            seed: Optional random seed for reproducible search phase
            save_incremental_csv: If True, write warmup and search results to CSV incrementally; if False, only .pkl.gz is written
            series_id: Series identifier passed through to the evaluator's lookup, for
                evaluators configured with series_id_column (e.g. DatabaseLookupEvaluator)
        """
        # A list of lists of Reagents. Each component in the reaction will have one list of Reagents in this list
        self.reagent_lists: List[List[Reagent]] = []
        self.reaction_smarts = reaction_smarts
        self.fitter = fitter
        self.evaluator = evaluator
        self.series_id = series_id
        self.num_prods = 0
        self.processes = processes
        self.scaling = scaling
        self.hide_progress = False
        self.num_warmup = None
        self.alpha = 0.5  # Higher starting value for more exploration
        self.beta = self.alpha
        self.sampling_method = sampling_method
        self.cooling_schedule = cooling_schedule
        self.gamma_0 = float(gamma_0)
        self.gamma_min = float(gamma_min)
        self.gamma_decay = float(gamma_decay)
        self.current_gamma = self.gamma_0
        self.seed = seed
        self.logger = logger if log_filename is None else self._get_logger(log_filename)
        
        # Fragmenstein-specific parameters
        self.scaffold = scaffold
        self.output_dir = output_dir
        self.route_uuid = route_uuid
        self.atom_diff_min = atom_diff_min
        self.atom_diff_max = atom_diff_max
        self.base_reactant_mols = base_reactant_mols or {}
        self.reaction_name = reaction_name
        self.save_results_incrementally = save_results_incrementally
        self.save_incremental_csv = save_incremental_csv
        
        # Track results
        self.all_results = []
        # Store last batch's full placements DataFrame for writing to CSV
        self._last_batch_full_results = None
        # Accumulate each batch (with minimized_mol) for final combined .pkl.gz
        self._accumulated_results_dfs = []
        # Timing metadata for run_summary.json enrichment.
        self.warmup_start_time: Optional[str] = None
        self.warmup_end_time: Optional[str] = None
        self.search_start_time: Optional[str] = None
        self.search_end_time: Optional[str] = None
        self.batch_timings: Dict[str, Dict[str, str]] = {}

    def _append_cycle_metrics(self, output_dir: str, row: Dict[str, Any]) -> None:
        """Append one cycle metrics row to rws_cycle_metrics.csv."""
        path = os.path.join(output_dir, CYCLE_METRICS_FILENAME)
        row_df = pd.DataFrame([row])
        write_header = not os.path.isfile(path)
        row_df.to_csv(path, mode="w" if write_header else "a", header=write_header, index=False)
    
    def _collapse_interaction_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Collapse all interaction columns (tuple-named columns) into a single JSON column.
        This simplifies CSV structure and avoids column tracking complexity.
        
        Args:
            df: DataFrame with interaction columns
            
        Returns:
            DataFrame with interactions collapsed into 'interactions_json' column
        """
        df = df.copy()
        
        # Find all tuple-named columns (these are interaction columns from PLIP)
        interaction_cols = [c for c in df.columns if isinstance(c, tuple)]
        
        if not interaction_cols:
            # No interaction columns, add empty interactions_json
            df['interactions_json'] = '{}'
            return df
        
        self.logger.debug(f"Collapsing {len(interaction_cols)} interaction columns into JSON")
        
        # Create interactions_json column: dict mapping interaction tuple to value
        interactions_list = []
        for idx, row in df.iterrows():
            interactions_dict = {}
            for col in interaction_cols:
                value = row.get(col)
                if pd.notna(value) and value != 0:
                    # Convert tuple column name to string key for JSON
                    col_key = str(col)  # e.g., "('hbond', 'SER', 87)"
                    interactions_dict[col_key] = float(value) if pd.notna(value) else None
            interactions_list.append(json.dumps(interactions_dict) if interactions_dict else '{}')
        
        df['interactions_json'] = interactions_list
        
        # Drop the individual interaction columns
        df = df.drop(columns=interaction_cols)
        
        return df

    def _drop_mol_columns_for_csv(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop mol object columns and path_to_mol (files removed by cleanup_rws_batch) for CSV."""
        drop_cols = [c for c in ['minimized_mol', 'unminimized_mol', 'path_to_mol'] if c in df.columns]
        if drop_cols:
            return df.drop(columns=drop_cols)
        return df

    def get_combined_results_df(self) -> Optional[pd.DataFrame]:
        """Return combined warmup + search results with mol column for saving as .pkl.gz."""
        if not self._accumulated_results_dfs:
            return None
        return pd.concat(self._accumulated_results_dfs, ignore_index=True)

    def save_checkpoint(
        self,
        output_dir: str,
        count: int,
        uniq: Dict[str, Any],
        max_products_to_evaluate: int,
    ) -> str:
        """
        Save checkpoint (reagent state + progress) so search can resume after preemption.
        Returns the path to the checkpoint file.
        """
        reagent_state = []
        for pos_idx, rg_list in enumerate(self.reagent_lists):
            reagent_state.append([r.to_dict() for r in rg_list])
        payload = {
            "version": CHECKPOINT_VERSION,
            "count": count,
            "num_warmup": self.num_warmup,
            "max_products_to_evaluate": max_products_to_evaluate,
            "alpha": self.alpha,
            "beta": self.beta,
            "reagent_state": reagent_state,
            "uniq_keys": list(uniq.keys()),
        }
        path = os.path.join(output_dir, CHECKPOINT_FILENAME)
        with gzip.open(path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        self.logger.info(f"Saved checkpoint to {path} (count={count}, uniq={len(uniq)})")
        return path

    def _append_reagent_stats_over_iterations(
        self, output_dir: str, iteration: int
    ) -> None:
        """Append one snapshot of per-reagent mean/std to reagent_stats_over_iterations.pkl.gz."""
        path = os.path.join(output_dir, REAGENT_STATS_FILENAME)
        rows = []
        for pos_idx, rg_list in enumerate(self.reagent_lists):
            for reagent_idx, r in enumerate(rg_list):
                rows.append({
                    "iteration": iteration,
                    "pos_idx": pos_idx,
                    "reagent_idx": reagent_idx,
                    "mean": r.posterior_mean,
                    "std": r.posterior_std,
                })
        new_df = pd.DataFrame(rows)
        if os.path.isfile(path):
            try:
                existing = pd.read_pickle(path)
                combined = pd.concat([existing, new_df], ignore_index=True)
            except Exception as e:
                self.logger.warning(f"Could not read existing reagent stats {path}: {e}; overwriting.")
                combined = new_df
        else:
            combined = new_df
        combined.to_pickle(path, compression="gzip")
        self.logger.debug(f"Appended reagent stats at iteration {iteration} to {path}")

    def _get_logger(self, log_filename: str):
        """Get logger with file handler that flushes immediately."""
        import logging.handlers
        logger = logging.getLogger(f"{__name__}.{log_filename}")
        if not logger.handlers:
            # Open file in line-buffered mode for immediate flushing
            handler = logging.FileHandler(log_filename, mode='a', encoding='utf-8')
            # Force immediate flushing by wrapping the stream
            import sys
            if hasattr(handler.stream, 'reconfigure'):
                # Python 3.7+ supports reconfigure
                try:
                    handler.stream.reconfigure(line_buffering=True)
                except (AttributeError, ValueError):
                    # Fallback: manually flush after each write
                    pass
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            # Create a custom handler that flushes after each emit
            class FlushingFileHandler(logging.FileHandler):
                def emit(self, record):
                    super().emit(record)
                    self.flush()
            
            flushing_handler = FlushingFileHandler(log_filename, mode='a', encoding='utf-8')
            flushing_handler.setFormatter(formatter)
            logger.addHandler(flushing_handler)
            logger.setLevel(logging.INFO)
        return logger

    def set_hide_progress(self, hide_progress: bool) -> None:
        """
        Hide the progress bars.
        
        Args:
            hide_progress: set to True to hide the progress bars
        """
        self.hide_progress = hide_progress

    def read_reagents(self, reagent_file_list, num_to_select: Optional[int] = None):
        """
        Reads the reagents from reagent_file_list.
        
        Args:
            reagent_file_list: List of reagent filepaths or list of lists of SMILES
            num_to_select: Max number of reagents to select (for dev purposes only)
        """
        self.reagent_lists = read_reagents(reagent_file_list, num_to_select)
        self.num_prods = np.prod([len(x) for x in self.reagent_lists])
        self.logger.info(f"{self.num_prods:.2e} possible products")

    def read_reagents_from_lists(self, reagent_lists: List[List[str]], num_to_select: Optional[int] = None):
        """
        Read reagents from list of lists of SMILES strings.
        
        Args:
            reagent_lists: List of lists of SMILES strings, one list per reactant position
            num_to_select: Max number of reagents to select (for dev purposes only)
        """
        self.reagent_lists = []
        for smiles_list in reagent_lists:
            reagent_list = create_reagents_from_list(smiles_list)
            if num_to_select is not None and len(reagent_list) > num_to_select:
                reagent_list = reagent_list[:num_to_select]
            self.reagent_lists.append(reagent_list)
        self.num_prods = np.prod([len(x) for x in self.reagent_lists])
        self.logger.info(f"{self.num_prods:.2e} possible products")

    def get_num_prods(self) -> int:
        """
        Get the total number of possible products.
        
        Returns:
            num_prods
        """
        return self.num_prods

    def set_evaluator(self, evaluator):
        """
        Define the evaluator.
        
        Args:
            evaluator: evaluator class, must define an evaluate method
        """
        self.evaluator = evaluator

    def set_reaction(self, rxn_smarts):
        """
        Define the reaction.
        
        Args:
            rxn_smarts: reaction SMARTS
        """
        self.reaction_smarts = rxn_smarts

    def _build_pair_metadata(self, pairs: List[List[int]]) -> List[Dict[str, Any]]:
        """Create pair metadata with reagent names and reactant smiles."""
        pair_metadata: List[Dict[str, Any]] = []
        for pair_idx, pair in enumerate(pairs):
            reagent_names: List[str] = []
            reactant_smiles: List[Optional[str]] = []
            for pos_idx, reagent_idx in enumerate(pair):
                if pos_idx < len(self.reagent_lists) and reagent_idx < len(self.reagent_lists[pos_idx]):
                    reagent = self.reagent_lists[pos_idx][reagent_idx]
                    reagent_names.append(reagent.reagent_name)
                    reactant_smiles.append(reagent.smiles)
                else:
                    reagent_names.append(f"r{pos_idx + 1}_{reagent_idx}")
                    reactant_smiles.append(None)
            pair_metadata.append(
                {
                    "pair_idx": pair_idx,
                    "pair": pair,
                    "reagent_names": reagent_names,
                    "r1_smiles": reactant_smiles[0] if len(reactant_smiles) > 0 else None,
                    "r2_smiles": reactant_smiles[1] if len(reactant_smiles) > 1 else None,
                }
            )
        return pair_metadata

    def _evaluate_batch_lookup_only(
        self, pair_metadata: List[Dict[str, Any]]
    ) -> Tuple[List[Tuple], List[List[int]]]:
        """
        Evaluate a batch using a lookup-only evaluator.

        This path bypasses synthesis and docking entirely and scores directly from
        precomputed reactant-pair lookup data.
        """
        results_expanded: List[Tuple] = []
        pairs_expanded: List[List[int]] = []
        lookup_rows: List[Dict[str, Any]] = []

        score_column = getattr(self.evaluator, "score_column", "CNN_VS")
        rmsd_column = getattr(self.evaluator, "rmsd_column", "minimizedRMSD")

        for meta in pair_metadata:
            r1_smiles = meta.get("r1_smiles")
            r2_smiles = meta.get("r2_smiles")
            pair = meta["pair"]
            product_name = "_".join(meta["reagent_names"]) if meta.get("reagent_names") else f"pair_{meta['pair_idx']}"

            lookup_result: Dict[str, Any]
            if hasattr(self.evaluator, "lookup_by_reactants"):
                lookup_result = self.evaluator.lookup_by_reactants(r1_smiles, r2_smiles, self.series_id)
                score = lookup_result.get("score", np.nan)
            else:
                score = self.evaluator.evaluate(
                    {
                        "r1_smiles": r1_smiles,
                        "r2_smiles": r2_smiles,
                        "series_id": self.series_id,
                    },
                    r1_smiles=r1_smiles,
                    r2_smiles=r2_smiles,
                    series_id=self.series_id,
                )
                lookup_result = {
                    "lookup_key": None,
                    "rmsd": np.nan,
                    "found": bool(np.isfinite(score)),
                }

            score = float(score) if pd.notna(score) else np.nan
            rmsd_value = lookup_result.get("rmsd", np.nan)
            rmsd_value = float(rmsd_value) if pd.notna(rmsd_value) else np.nan

            lookup_row: Dict[str, Any] = {
                "score": score,
                "name": product_name,
                "smiles": np.nan,
                "pose_path": "",
                "ddG": np.nan,
                "comRMSD": rmsd_value,
                "RMSD": rmsd_value,
                "n_interactions": np.nan,
                "_pair_idx": meta["pair_idx"],
                "_default_r1": r1_smiles,
                "_default_r2": r2_smiles,
                "r1_smiles": r1_smiles,
                "r2_smiles": r2_smiles,
                "r1_smiles_key": r1_smiles,
                "r2_smiles_key": r2_smiles,
                "lookup_key": lookup_result.get("lookup_key"),
            }
            lookup_row[score_column] = score
            if rmsd_column:
                lookup_row[rmsd_column] = rmsd_value
            lookup_rows.append(lookup_row)

            results_expanded.append((score, "LOOKUP", product_name, "", np.nan, rmsd_value, np.nan))
            pairs_expanded.append(pair)

        self._last_batch_full_results = pd.DataFrame(lookup_rows)

        n_found = int(np.isfinite(self._last_batch_full_results["score"]).sum()) if not self._last_batch_full_results.empty else 0
        self.logger.info(
            "Lookup-only batch complete: %d/%d pairs matched in parquet table",
            n_found,
            len(pair_metadata),
        )
        return (results_expanded, pairs_expanded)

    def _evaluate_batch_with_fragmenstein(self, pairs: List[List[int]]) -> Tuple[List[Tuple], List[List[int]]]:
        """
        Evaluate a batch of reagent pairs using Fragmenstein.

        Args:
            pairs: List of pairs, where each pair is a list of reagent indices

        Returns:
            (results_expanded, pairs_expanded): one (result tuple, pair) per product.
            Result tuple is (score, smiles, name, pose_path, ddG, rmsd, n_interactions).
        """
        if not pairs:
            return ([], [])

        pair_metadata = self._build_pair_metadata(pairs)
        if self.evaluator is not None and getattr(self.evaluator, "lookup_only", False):
            return self._evaluate_batch_lookup_only(pair_metadata)

        results_expanded = []
        pairs_expanded = []
        
        try:
            from syndirella.sampling_methods.ts_rws.ts_runner import create_minimal_library
            from syndirella.slipper.slipper_synthesizer.SlipperSynthesizer import SlipperSynthesizer
            import syndirella.utils.fairy as fairy
            
            # Convert pairs (reagent indices) to reagent SMILES lists
            selected_reagents_per_position_list = []
            pair_metadata = []  # Track which pair each combination came from
            
            for pair_idx, pair in enumerate(pairs):
                selected_reagents_per_position = []
                for pos_idx, reagent_idx in enumerate(pair):
                    if pos_idx < len(self.reagent_lists) and reagent_idx < len(self.reagent_lists[pos_idx]):
                        reagent = self.reagent_lists[pos_idx][reagent_idx]
                        selected_reagents_per_position.append([reagent.smiles])
                    else:
                        selected_reagents_per_position.append([])
                
                selected_reagents_per_position_list.append(selected_reagents_per_position)
                pair_metadata.append({
                    'pair_idx': pair_idx,
                    'pair': pair,
                    'reagent_names': [
                        self.reagent_lists[i][pair[i]].reagent_name 
                        if i < len(self.reagent_lists) and pair[i] < len(self.reagent_lists[i]) 
                        else f"r{i+1}_{pair[i]}"
                        for i in range(len(pair))
                    ]
                })
            
            # Generate products for all pairs in batch
            all_products_dfs = []
            for combo_idx, selected_reagents_per_position in enumerate(selected_reagents_per_position_list):
                try:
                    temp_library = create_minimal_library(
                        reagent_lists=selected_reagents_per_position,
                        reaction_smarts=self.reaction_smarts,
                        scaffold_smiles=self.scaffold,
                        output_dir=self.output_dir,
                        route_uuid=self.route_uuid,
                        atom_diff_min=self.atom_diff_min,
                        atom_diff_max=self.atom_diff_max,
                        reaction_name=self.reaction_name,
                        base_reactant_mols=self.base_reactant_mols
                    )
                    
                    # Skip stereoisomer enumeration if expand_isomers is True (let Fragmenstein handle it)
                    skip_stereoisomer_enumeration = (
                        hasattr(self.fitter, 'expand_isomers') and self.fitter.expand_isomers
                    ) if self.fitter else False
                    
                    synthesizer = SlipperSynthesizer(
                        library=temp_library,
                        output_dir=self.output_dir,
                        skip_filtering=True,
                        skip_stereoisomer_enumeration=skip_stereoisomer_enumeration
                    )
                    products_df = synthesizer.get_products()
                    
                    if not products_df.empty:
                        # Add metadata to track which pair this came from
                        products_df['_pair_idx'] = combo_idx
                        # Store default reactant SMILES for this combination
                        default_r1 = selected_reagents_per_position[0][0] if len(selected_reagents_per_position) > 0 and len(selected_reagents_per_position[0]) > 0 else ''
                        default_r2 = selected_reagents_per_position[1][0] if len(selected_reagents_per_position) > 1 and len(selected_reagents_per_position[1]) > 0 else ''
                        products_df['_default_r1'] = default_r1
                        products_df['_default_r2'] = default_r2
                        
                        # Make product names unique by appending pair index and reagent names
                        # This ensures each pair's products have distinct names even if SMILES are identical
                        # Use hyphens to match Fragmenstein's directory naming convention
                        if combo_idx < len(pair_metadata):
                            reagent_names_str = "-".join(pair_metadata[combo_idx]['reagent_names'])
                            pair_suffix = f"-pair{combo_idx}-{reagent_names_str}"
                        else:
                            pair_suffix = f"-pair{combo_idx}"
                        
                        if 'name' in products_df.columns:
                            # Append pair suffix to existing names to make them unique
                            products_df['name'] = products_df['name'].astype(str) + pair_suffix
                        else:
                            # If name doesn't exist, create it from SMILES + pair suffix
                            products_df['name'] = products_df['smiles'].astype(str).apply(
                                lambda x: f"{x[:50]}{pair_suffix}" if len(x) > 50 else f"{x}{pair_suffix}"
                            )
                        
                        all_products_dfs.append(products_df)
                    
                    del temp_library
                    del synthesizer
                except Exception as e:
                    self.logger.warning(f"Error generating products for pair {combo_idx}: {e}")
                    continue
            
            if not all_products_dfs:
                # Return NaN scores for all pairs (one result per pair, lengths match)
                nan_results = [(np.nan, "FAIL", "_".join(meta['reagent_names']), '', np.nan, np.nan, np.nan) for meta in pair_metadata]
                nan_pairs = [meta['pair'] for meta in pair_metadata]
                return (nan_results, nan_pairs)
            
            # Combine all products
            all_products = pd.concat(all_products_dfs, ignore_index=True)
            
            # Store a mapping of name -> smiles for fallback lookup
            name_to_smiles = {}
            if 'name' in all_products.columns and 'smiles' in all_products.columns:
                name_to_smiles = dict(zip(all_products['name'], all_products['smiles']))
            
            # Place all products together using Fragmenstein (parallelized internally)
            batch_output_dir = os.path.join(self.output_dir, 'rws_batch')
            os.makedirs(batch_output_dir, exist_ok=True)
            
            self.fitter.output_dir = batch_output_dir
            # Ensure output_path is also set (used by add_paths_to_placements)
            # This will be set again in place_products, but set it here to be safe
            self.fitter.output_path = batch_output_dir
            self.fitter.final_products = all_products
            self.fitter.final_products_pkl_path = None
            self.fitter.final_products_csv_path = None
            
            placements_df = self.fitter.fit_products()
            
            # Save placements DataFrame for debugging/analysis
            # Only save if batch is small (e.g., warmup batches or test runs) to avoid large files
            should_save_placements = len(placements_df) < 100  # Only save for small batches
            if not placements_df.empty and should_save_placements:
                placements_pkl_path = os.path.join(batch_output_dir, 'rws_batch_placements.pkl.gz')
                placements_csv_path = os.path.join(batch_output_dir, 'rws_batch_placements.csv')
                try:
                    placements_df.to_pickle(placements_pkl_path)
                    self.logger.info(f"[Placements save] Saved placements DataFrame to {placements_pkl_path} ({len(placements_df)} rows)")
                    
                    # Log key columns for debugging
                    key_columns = ['name', 'smiles', 'n_interactions', '∆∆G', 'comRMSD', 'path_to_mol']
                    available_key_cols = [col for col in key_columns if col in placements_df.columns]
                    self.logger.info(f"[Placements save] Key columns in placements: {available_key_cols}")
                    
                    # Log n_interactions statistics if available
                    if 'n_interactions' in placements_df.columns:
                        n_intxns = placements_df['n_interactions']
                        valid_intxns = n_intxns.dropna()
                        if len(valid_intxns) > 0:
                            self.logger.info(f"[Placements save] n_interactions stats: min={valid_intxns.min():.0f}, max={valid_intxns.max():.0f}, mean={valid_intxns.mean():.2f}, median={valid_intxns.median():.0f}")
                            self.logger.info(f"[Placements save] {len(valid_intxns)}/{len(placements_df)} placements have valid n_interactions")
                        else:
                            self.logger.warning(f"[Placements save] n_interactions column exists but all values are NaN")
                    
                    # Also save as CSV for easier inspection (but may be large)
                    # Only save CSV if it's not too large (e.g., < 1000 rows)
                    if len(placements_df) < 1000:
                        placements_df.to_csv(placements_csv_path, index=False)
                        self.logger.info(f"[Placements save] Also saved CSV to {placements_csv_path}")
                    else:
                        self.logger.debug(f"[Placements save] Skipping CSV save (too large: {len(placements_df)} rows), use PKL file instead")
                except Exception as e:
                    self.logger.warning(f"[Placements save] Failed to save placements DataFrame: {e}")
            elif not placements_df.empty and not should_save_placements:
                self.logger.debug(f"[Placements save] Skipping save (batch too large: {len(placements_df)} rows, threshold: 100)")
            
            # Debug: Check if path_to_mol column has any non-None values
            if not placements_df.empty and 'path_to_mol' in placements_df.columns:
                non_null_paths = placements_df['path_to_mol'].notna().sum()
                self.logger.info(f"Found {non_null_paths}/{len(placements_df)} non-null path_to_mol values")
                if non_null_paths == 0 or non_null_paths < len(placements_df) * 0.5:
                    # Try to find actual mol files in batch_output_dir and subdirectories
                    import glob
                    # Search in multiple possible locations
                    search_paths = [
                        os.path.join(batch_output_dir, '**/*.mol'),
                        os.path.join(batch_output_dir, '**/*.minimised.mol'),
                        os.path.join(batch_output_dir, 'output', '**/*.mol'),
                        os.path.join(batch_output_dir, 'output', '**/*.minimised.mol'),
                    ]
                    mol_files = []
                    for pattern in search_paths:
                        mol_files.extend(glob.glob(pattern, recursive=True))
                    mol_files = list(set(mol_files))  # Remove duplicates
                    
                    self.logger.warning(f"Only {non_null_paths}/{len(placements_df)} path_to_mol values found, but found {len(mol_files)} .mol files in {batch_output_dir}")
                    if mol_files:
                        self.logger.warning(f"Sample mol files: {mol_files[:5]}")
                        # Try to fix paths by matching names
                        self.logger.warning("Attempting to fix path_to_mol by matching product names to files...")
                        fixed_count = 0
                        for idx, row in placements_df.iterrows():
                            if pd.notna(row.get('path_to_mol')):
                                continue  # Already has a path
                            product_name = row.get('name', '')
                            if product_name:
                                # Try multiple matching strategies
                                # 1. Exact name match in filename
                                matching_files = [f for f in mol_files if product_name in os.path.basename(f)]
                                # 2. Try without the pair suffix
                                if not matching_files:
                                    name_base = product_name.split('-pair')[0] if '-pair' in product_name else product_name
                                    matching_files = [f for f in mol_files if name_base in os.path.basename(f)]
                                # 3. Try just the InChI key part
                                if not matching_files and '-' in product_name:
                                    inchi_part = product_name.split('-')[0]
                                    matching_files = [f for f in mol_files if inchi_part in os.path.basename(f)]
                                
                                if matching_files:
                                    # Prefer .minimised.mol files
                                    preferred = [f for f in matching_files if 'minimised' in f]
                                    chosen_file = preferred[0] if preferred else matching_files[0]
                                    placements_df.at[idx, 'path_to_mol'] = chosen_file
                                    fixed_count += 1
                                    if fixed_count <= 3:
                                        self.logger.info(f"Fixed path for {product_name[:50]}...: {chosen_file}")
                        non_null_after = placements_df['path_to_mol'].notna().sum()
                        self.logger.info(f"After fixing: {non_null_after}/{len(placements_df)} non-null path_to_mol values (fixed {fixed_count})")
            
            # Debug: Log information about placements_df
            self.logger.info(f"fit_products() returned DataFrame with shape: {placements_df.shape}")
            if not placements_df.empty:
                self.logger.info(f"placements_df columns: {list(placements_df.columns)}")
                self.logger.info(f"First few names in placements_df: {list(placements_df['name'].head(5)) if 'name' in placements_df.columns else 'NO NAME COLUMN'}")
                self.logger.info(f"First few names in all_products: {list(all_products['name'].head(5)) if 'name' in all_products.columns else 'NO NAME COLUMN'}")
            else:
                self.logger.warning("placements_df is empty after fit_products()!")
                self.logger.warning(f"all_products shape: {all_products.shape}")
                self.logger.warning(f"all_products columns: {list(all_products.columns)}")
                return [(np.nan, "FAIL", "_".join(meta['reagent_names'])) for meta in pair_metadata]
            
            # Evaluate all placed products
            results_by_pair = {meta['pair_idx']: [] for meta in pair_metadata}
            
            # Debug: Check what columns are available
            if placements_df.empty:
                self.logger.warning("placements_df is empty after fit_products()")
            else:
                self.logger.debug(f"placements_df columns: {list(placements_df.columns)}")
                self.logger.debug(f"placements_df shape: {placements_df.shape}")
                # Check if 'smiles' column exists
                if 'smiles' not in placements_df.columns:
                    self.logger.warning(f"'smiles' column not found in placements_df. Available columns: {list(placements_df.columns)}")
            
            valid_evaluations = 0
            nan_scores = 0
            skipped_poses = 0
            
            for idx, row in placements_df.iterrows():
                pose_path = row.get('path_to_mol')
                pair_idx = int(row.get('_pair_idx', 0)) if pd.notna(row.get('_pair_idx')) else 0
                
                # Debug: Log first few pose paths to see what we're getting
                if skipped_poses < 3:
                    self.logger.debug(f"Checking pose_path: {repr(pose_path)} (type: {type(pose_path)})")
                    if pose_path and isinstance(pose_path, str):
                        self.logger.debug(f"  Path exists: {os.path.exists(pose_path)}")
                        if not os.path.exists(pose_path):
                            # Try to find similar paths
                            if self.output_dir:
                                batch_dir = os.path.join(self.output_dir, 'rws_batch')
                                if os.path.exists(batch_dir):
                                    # List some files in the batch directory
                                    try:
                                        files = os.listdir(batch_dir)
                                        self.logger.debug(f"  Files in batch_dir: {files[:5] if len(files) > 5 else files}")
                                    except:
                                        pass
                
                if pose_path is None or not isinstance(pose_path, str) or not os.path.exists(pose_path):
                    skipped_poses += 1
                    if skipped_poses <= 5:  # Log first few skipped poses
                        self.logger.warning(f"Skipping pose: path={repr(pose_path)}, type={type(pose_path)}, exists={os.path.exists(pose_path) if isinstance(pose_path, str) else 'N/A'}")
                    continue
                
                try:
                    # Try different possible column names for SMILES
                    product_smiles = None
                    for col_name in ['smiles', 'SMILES', 'product_smiles', 'r1_smiles', 'r2_smiles']:
                        if col_name in row and pd.notna(row[col_name]):
                            product_smiles = str(row[col_name])
                            break
                    
                    # Fallback: try to get SMILES from name lookup
                    if not product_smiles:
                        product_name = row.get('name', '')
                        if product_name and product_name in name_to_smiles:
                            product_smiles = name_to_smiles[product_name]
                    
                    if not product_smiles:
                        product_smiles = row.get('smiles', '')
                    
                    # Skip if SMILES is empty or invalid
                    if not product_smiles or pd.isna(product_smiles) or not isinstance(product_smiles, str) or len(product_smiles.strip()) == 0:
                        if skipped_poses < 5:  # Log first few
                            self.logger.warning(f"Skipping pose {pose_path}: invalid or empty SMILES (got: {repr(product_smiles)}). Available columns: {list(row.index)}")
                        skipped_poses += 1
                        continue
                    
                    ddG_value = row.get('∆∆G', np.nan)
                    rmsd_value = row.get('comRMSD', np.nan)
                    
                    # Extract LE and N_HA for interaction_mode support
                    LE_value = row.get('LE', np.nan)
                    if pd.notna(LE_value):
                        LE_value = float(LE_value)
                    else:
                        LE_value = None
                    
                    n_heavy_atoms_value = row.get('N_HA', None)
                    if pd.notna(n_heavy_atoms_value):
                        n_heavy_atoms_value = int(n_heavy_atoms_value)
                    else:
                        n_heavy_atoms_value = None
                    
                    # Check if using Fragmenstein interactions
                    use_fragmenstein_interactions = (
                        self.fitter is not None and 
                        hasattr(self.fitter, 'use_fragmenstein_interactions') and 
                        self.fitter.use_fragmenstein_interactions
                    )
                    
                    # Extract n_interactions from placements if using Fragmenstein interactions
                    n_interactions_from_fragmenstein = None
                    if use_fragmenstein_interactions:
                        n_interactions_from_fragmenstein = row.get('n_interactions', np.nan)
                        if pd.notna(n_interactions_from_fragmenstein):
                            n_interactions_from_fragmenstein = float(n_interactions_from_fragmenstein)
                        else:
                            n_interactions_from_fragmenstein = None
                    
                    # Log first few evaluations to show which path is being taken
                    if valid_evaluations < 3:
                        if use_fragmenstein_interactions:
                            self.logger.info(f"[use_fragmenstein_interactions] Using Fragmenstein interactions for evaluation {valid_evaluations + 1}")
                            if n_interactions_from_fragmenstein is not None:
                                self.logger.info(f"[use_fragmenstein_interactions]   n_interactions={n_interactions_from_fragmenstein} (from Fragmenstein)")
                            else:
                                self.logger.warning(f"[use_fragmenstein_interactions]   n_interactions not found in row, falling back to HIPPO")
                        else:
                            self.logger.debug(f"[use_fragmenstein_interactions] Using HIPPO interactions (use_fragmenstein_interactions=False)")
                    
                    # Evaluate pose (interactions are calculated once inside evaluator)
                    # If using Fragmenstein interactions, pass n_interactions directly and skip pose path
                    if use_fragmenstein_interactions and n_interactions_from_fragmenstein is not None:
                        # Use Fragmenstein interactions - pass None for pose_path to skip HIPPO registration
                        if valid_evaluations < 3:
                            self.logger.info(f"[use_fragmenstein_interactions] Skipping HIPPO pose registration, using n_interactions={n_interactions_from_fragmenstein}")
                        score = self.evaluator.evaluate(
                            None,  # Skip pose path when using Fragmenstein interactions
                            smiles=product_smiles,
                            iteration=None,  # RWS doesn't track iterations the same way
                            ddG=ddG_value,
                            rmsd=rmsd_value,
                            n_interactions=n_interactions_from_fragmenstein,
                            LE=LE_value,
                            n_heavy_atoms=n_heavy_atoms_value
                        )
                        n_interactions = n_interactions_from_fragmenstein
                    else:
                        # Use HIPPO interactions - normal flow
                        score = self.evaluator.evaluate(
                            pose_path,
                            smiles=product_smiles,
                            iteration=None,  # RWS doesn't track iterations the same way
                            ddG=ddG_value,
                            rmsd=rmsd_value,
                            LE=LE_value,
                            n_heavy_atoms=n_heavy_atoms_value
                        )
                        
                        # Extract n_interactions for CSV output
                        n_interactions = np.nan
                        if type(self.evaluator).__name__ == 'UniqueInteractionsEvaluator':
                            # For UniqueInteractionsEvaluator, the score IS n_interactions
                            if not np.isnan(score):
                                n_interactions = score
                        elif hasattr(self.evaluator, '_last_n_interactions'):
                            # For WeightedSumEvaluator and SoftThresholdEvaluator, get from stored value
                            n_interactions = self.evaluator._last_n_interactions
                    
                    if np.isnan(score) or not np.isfinite(score):
                        nan_scores += 1
                        if nan_scores <= 5:  # Log first few NaN scores for debugging
                            self.logger.debug(f"Evaluator returned NaN for pose {pose_path}, SMILES: {product_smiles[:50]}...")
                    else:
                        valid_evaluations += 1
                    
                    if not np.isnan(score):
                        product_name = row.get('name', '')
                        if not product_name and pair_idx < len(pair_metadata):
                            product_name = "_".join(pair_metadata[pair_idx]['reagent_names'])
                        
                        results_by_pair[pair_idx].append({
                            'score': score,
                            'smiles': product_smiles,
                            'name': product_name,
                            'pose_path': str(pose_path) if pose_path else '',
                            'ddG': ddG_value,
                            'rmsd': rmsd_value,
                            'n_interactions': n_interactions
                        })
                except Exception as e:
                    self.logger.warning(f"Error evaluating pose {pose_path}: {e}")
                    import traceback
                    self.logger.debug(traceback.format_exc())
                    skipped_poses += 1
                    continue
            
            # Log summary
            self.logger.info(f"Evaluation summary: {valid_evaluations} valid scores, {nan_scores} NaN scores, {skipped_poses} skipped poses")
            
            # Store full placements DataFrame with scores for CSV output
            # Add score column to placements_df
            placements_with_scores = placements_df.copy()
            placements_with_scores['score'] = np.nan  # Initialize score column
            
            # Map scores to placements using name matching
            for idx, row in placements_with_scores.iterrows():
                pair_idx = int(row.get('_pair_idx', 0)) if pd.notna(row.get('_pair_idx')) else 0
                product_name = row.get('name', '')
                
                # Find matching result
                pair_results = results_by_pair.get(pair_idx, [])
                for res in pair_results:
                    if res.get('name') == product_name:
                        placements_with_scores.at[idx, 'score'] = res['score']
                        break
            
            # Store full DataFrame for later use in writing to CSV
            self._last_batch_full_results = placements_with_scores
            
            # Return one (result, pair) per product so all scores update posteriors
            for meta in pair_metadata:
                pair = meta['pair']
                pair_idx = meta['pair_idx']
                pair_results = results_by_pair.get(pair_idx, [])
                if pair_results:
                    for res in pair_results:
                        results_expanded.append((
                            res['score'],
                            res['smiles'],
                            res['name'],
                            res.get('pose_path', ''),
                            res.get('ddG', np.nan),
                            res.get('rmsd', np.nan),
                            res.get('n_interactions', np.nan)
                        ))
                        pairs_expanded.append(pair)
                else:
                    results_expanded.append((np.nan, "FAIL", "_".join(meta['reagent_names']), '', np.nan, np.nan, np.nan))
                    pairs_expanded.append(pair)

            del all_products
            del placements_df

        except Exception as e:
            self.logger.error(f"Error in _evaluate_batch_with_fragmenstein: {e}")
            import traceback
            self.logger.debug(traceback.format_exc())
            # Return NaN scores for all pairs (one per pair, lengths match)
            return ([(np.nan, "FAIL", f"pair_{i}", '', np.nan, np.nan, np.nan) for i in range(len(pairs))], list(pairs))

        return (results_expanded, pairs_expanded)

    def warm_up(self, num_warmup_trials=2, results_filename="results.csv", max_warmup_pairs=None):
        """
        Warm-up phase by stochastic parallel pairing repeated for num_warmup_trials.
        Adapted to use Fragmenstein for pose placement.
        
        Args:
            num_warmup_trials: number of warm-up cycles
            results_filename: filename to save results
            max_warmup_pairs: maximum number of pairs to evaluate (for quick tests). If None, evaluates all pairs.
            
        Returns:
            Number of warmup evaluations
        """
        self.warmup_start_time = datetime.now().isoformat()
        pairs = []
        reagent_count_list = [len(x) for x in self.reagent_lists]
        idx = np.argmax(reagent_count_list)
        rmax = reagent_count_list[idx]

        pack = []
        for i in reagent_count_list:
            if i < rmax:
                pack.append((1, rmax // i, rmax % i))
            else:
                pack.append((0,))

        for i in range(num_warmup_trials):
            matrix = []
            for j, nr in enumerate(reagent_count_list):
                idx_r = list(range(0, nr))
                random.shuffle(idx_r)
                if pack[j][0]:
                    matrix.append(idx_r * pack[j][1] + idx_r[: pack[j][2]])
                else:
                    matrix.append(idx_r)
            pairs.extend(np.array(matrix).transpose().tolist())
        
        # Limit pairs if max_warmup_pairs is set (for 50% cap or quick tests)
        if max_warmup_pairs is not None and len(pairs) > max_warmup_pairs:
            estimated_products_per_pair = 1.5  # Conservative estimate for logging
            estimated_products = max_warmup_pairs * estimated_products_per_pair
            self.logger.info(
                f"Limiting warmup from {len(pairs)} to {max_warmup_pairs} pairs "
                f"(target: ≤{estimated_products:.0f} products, ensuring warmup ≤50% of total)"
            )
            pairs = pairs[:max_warmup_pairs]

        warmup_scores = []
        
        # Evaluate pairs in batches using Fragmenstein
        # Process in batches to avoid memory issues
        batch_size = 50  # Process 50 pairs at a time
        all_results = []
        all_pairs_expanded = []

        for batch_start in range(0, len(pairs), batch_size):
            batch_end = min(batch_start + batch_size, len(pairs))
            batch_pairs = pairs[batch_start:batch_end]

            self.logger.info(f"Evaluating warmup batch {batch_start//batch_size + 1}/{(len(pairs) + batch_size - 1)//batch_size} ({len(batch_pairs)} pairs)")

            batch_results, batch_pairs_expanded = self._evaluate_batch_with_fragmenstein(batch_pairs)
            all_results.extend(batch_results)
            all_pairs_expanded.extend(batch_pairs_expanded)
            
            # Always accumulate for combined .pkl.gz when we have full placements
            if self._last_batch_full_results is not None and not self._last_batch_full_results.empty:
                batch_df = self._last_batch_full_results.copy()
                batch_df['iteration'] = batch_start // batch_size
                batch_df['is_warmup'] = True
                batch_df['timestamp'] = datetime.now().isoformat()
                batch_for_pkl = self._collapse_interaction_columns(batch_df.copy())
                batch_for_pkl = batch_for_pkl.drop(columns=['path_to_mol'], errors='ignore')
                self._accumulated_results_dfs.append(batch_for_pkl)

            # Optionally write warmup results to CSV incrementally
            if results_filename and self.save_incremental_csv:
                results_path = os.path.join(self.output_dir, results_filename) if self.output_dir else results_filename
                if self._last_batch_full_results is not None and not self._last_batch_full_results.empty:
                    batch_df = self._last_batch_full_results.copy()
                    batch_df['iteration'] = batch_start // batch_size
                    batch_df['is_warmup'] = True
                    batch_df['timestamp'] = datetime.now().isoformat()
                    if len(batch_pairs_expanded) == len(batch_df):
                        batch_df['combo_key'] = ["_".join(str(x) for x in p) for p in batch_pairs_expanded]
                    batch_df = self._collapse_interaction_columns(batch_df)
                    batch_df = self._drop_mol_columns_for_csv(batch_df)
                    priority_cols = ['score', 'iteration', 'is_warmup', 'timestamp']
                    other_cols = [c for c in batch_df.columns if c not in priority_cols]
                    batch_df = batch_df[priority_cols + other_cols]
                    write_header = (batch_start == 0)
                    batch_df.to_csv(results_path, mode="a" if not write_header else "w", header=write_header, index=False, na_rep="nan")
                    self.logger.debug(f"Wrote {len(batch_df)} is_warmup=True rows to {results_path}")
                elif batch_results:
                    if len(batch_results) > 0 and len(batch_results[0]) > 3:
                        if len(batch_results[0]) >= 7:
                            batch_df = pd.DataFrame(batch_results, columns=["score", "SMILES", "Name", "pose_path", "ddG", "RMSD", "n_interactions"])
                        else:
                            batch_df = pd.DataFrame(batch_results, columns=["score", "SMILES", "Name", "ddG", "RMSD", "n_interactions"])
                    else:
                        batch_df = pd.DataFrame(batch_results, columns=["score", "SMILES", "Name"])
                    batch_df['iteration'] = batch_start // batch_size
                    batch_df['is_warmup'] = True
                    batch_df['timestamp'] = datetime.now().isoformat()
                    write_header = (batch_start == 0)
                    batch_df.to_csv(results_path, mode="a" if not write_header else "w", header=write_header, index=False, na_rep="nan")
        
        # Initialize each reagent (one add_score per product; multiple_update runs later)
        for r, p in zip(all_results, all_pairs_expanded):
            if np.isfinite(r[0]):
                warmup_scores.append(r[0])
                for idx, rdx in enumerate(p):
                    self.reagent_lists[idx][rdx].add_score(r[0] * self.scaling)
        
        # Check if we have any valid scores
        if len(warmup_scores) == 0:
            error_msg = (
                f"No valid scores found during warmup phase. "
                f"All {len(all_results)} evaluations returned NaN or infinite values. "
                f"This may indicate:\n"
                f"  1. The evaluator is not finding matches\n"
                f"  2. All reactions are failing\n"
                f"  3. The evaluator is misconfigured\n"
                f"Check the results file '{results_filename}' to see what was evaluated."
            )
            self.logger.error(error_msg)
            raise ValueError(error_msg)
        
        # Calculate prior statistics
        prior_mean = np.mean(warmup_scores) * self.scaling
        prior_std = np.std(warmup_scores)
        
        # Warn if all scores are identical (std=0)
        if prior_std < 1e-10:
            self.logger.warning(
                f"All warmup scores are identical (std={prior_std:.6f}). "
                f"This may indicate that all compounds have the same interaction count. "
                f"Using default std=0.1 for prior initialization to avoid divide-by-zero errors."
            )
        
        # Update all reagents
        for i in range(0, len(self.reagent_lists)):
            for j in range(0, len(self.reagent_lists[i])):
                reagent = self.reagent_lists[i][j]
                reagent.init_prior(prior_mean_score=prior_mean, prior_std_score=prior_std)
                reagent.multiple_update()

        # Results are already written incrementally during batch processing above
        # This section is kept for backward compatibility but results should already be in file
        
        # Logging
        self.logger.info(
            f"warmup score stats: "
            f"cnt={len(warmup_scores)}, "
            f"mean={np.mean(warmup_scores):0.4f}, "
            f"std={np.std(warmup_scores):0.4f}, "
            f"min={np.min(warmup_scores):0.4f}, "
            f"max={np.max(warmup_scores):0.4f}"
        )
        
        # Log per-reagent score distributions after warmup
        self.logger.info("=== Reagent Score Distributions After Warmup ===")
        for rg_idx, rg in enumerate(self.reagent_lists):
            if len(rg) == 0:
                continue
            # Collect posterior means and stds for this reagent group
            posterior_means = [r.posterior_mean for r in rg]
            posterior_stds = [r.posterior_std for r in rg]
            n_observations = [r.n for r in rg]
            
            self.logger.info(
                f"Reagent group {rg_idx} ({len(rg)} reagents): "
                f"posterior_mean: min={min(posterior_means):.4f}, max={max(posterior_means):.4f}, "
                f"mean={np.mean(posterior_means):.4f}, std={np.std(posterior_means):.4f} | "
                f"observations per reagent: min={min(n_observations)}, max={max(n_observations)}, mean={np.mean(n_observations):.1f}"
            )
            
            # Log top 5 and bottom 5 reagents by posterior mean
            sorted_reagents = sorted(rg, key=lambda r: r.posterior_mean, reverse=True)
            top5 = sorted_reagents[:5]
            bottom5 = sorted_reagents[-5:]
            
            self.logger.info(f"  Top 5 reagents (by posterior_mean):")
            for r in top5:
                self.logger.info(f"    {r.smiles[:50]}... mean={r.posterior_mean:.4f}, std={r.posterior_std:.4f}, n={r.n}")
            
            self.logger.info(f"  Bottom 5 reagents (by posterior_mean):")
            for r in bottom5:
                self.logger.info(f"    {r.smiles[:50]}... mean={r.posterior_mean:.4f}, std={r.posterior_std:.4f}, n={r.n}")
        
        self.num_warmup = len(all_results)
        self.warmup_end_time = datetime.now().isoformat()
        return self.num_warmup

    def search(
        self,
        min_cpds_per_core: int = 30,
        max_products_to_evaluate: int = 1000,
        stop: int = 1000,
        results_filename="results.csv",
        resume_state: Optional[Dict[str, Any]] = None,
        checkpoint_interval: int = 0,
        save_reagent_stats_over_iterations: bool = False,
        reagent_stats_interval: int = 100,
    ):
        """
        Run the search with roulette wheel selection.
        Adapted to use Fragmenstein batching instead of Pool().

        Args:
            min_cpds_per_core: the minimum number of compounds collected for scoring per core per iteration
            max_products_to_evaluate: maximum number of products to evaluate (stopping point)
            stop: number of resamples on a roll
            results_filename: filename to save results
            resume_state: optional dict with "uniq" (dict of combo keys) and "count" (int) to resume from checkpoint
            checkpoint_interval: save checkpoint every N iterations (0 = disabled)
            save_reagent_stats_over_iterations: if True, append mean/std snapshot to reagent_stats pkl.gz
            reagent_stats_interval: append reagent stats every N iterations when save_reagent_stats_over_iterations

        Returns:
            a list of (score, SMILES, Name) tuples (new results only when resumed; merge with existing on caller)
        """
        self.search_start_time = datetime.now().isoformat()
        if resume_state is not None:
            uniq = dict(resume_state["uniq"])
            count = int(resume_state["count"])
            out_list = []
            self.logger.info(f"Resuming search from checkpoint: count={count}, uniq={len(uniq)}")
        else:
            uniq = {}
            count = 0
            out_list = []
        n_resample = 0
        rng = np.random.default_rng(self.seed) if self.seed is not None else np.random.default_rng()
        nsearch = max_products_to_evaluate - (self.num_warmup or 0)
        
        # Log search phase parameters
        self.logger.info(f"Starting search phase:")
        self.logger.info(f"  max_products_to_evaluate: {max_products_to_evaluate}")
        self.logger.info(f"  num_prods: {self.num_prods}")
        self.logger.info(f"  num_warmup: {self.num_warmup}")
        self.logger.info(f"  nsearch (target compounds): {nsearch}")
        self.logger.info(f"  min_cpds_per_core: {min_cpds_per_core}")
        self.logger.info(f"  stop (resample threshold): {stop}")
        self.logger.info(f"  Sampling method: {self.sampling_method}")
        
        # Check if search should run
        if nsearch <= 0:
            self.logger.warning(
                f"Search phase skipped: nsearch={nsearch} (max_products_to_evaluate - num_warmup = "
                f"{max_products_to_evaluate} - {self.num_warmup} = {nsearch}). "
                f"All compounds may have been evaluated during warmup, or max_products_to_evaluate is too small."
            )
            return out_list

        n_component = len(self.reagent_lists)
        idx_c = 0
        pairs_u = []
        unique_reagents_seen = [set() for _ in range(n_component)]
        target_cycles = max(1, int(np.ceil(nsearch / max(1, 100))))
        previous_gamma = np.inf

        # set the minimum number of compounds required for scoring in a batch mode
        min_cpds_per_batch = self.processes * min_cpds_per_core
        # adjust temperature when sampling efficiency falls below the threshold (10% of batch size)
        num_per_cycle = 100
        se_threshold_alpha = min_cpds_per_batch * 0.1

        # Track if we've written the header for this file (when resuming, CSV may already have header;
        # when running fresh, warmup has already written rows so the file always exists here).
        _results_path_for_check = (
            os.path.join(self.output_dir, results_filename)
            if (self.output_dir and results_filename)
            else None
        )
        search_header_written = bool(
            _results_path_for_check
            and self.save_incremental_csv
            and os.path.isfile(_results_path_for_check)
        )

        with tqdm(
            total=nsearch,
            initial=len(uniq),
            bar_format="{l_bar}{bar}| {elapsed}<{remaining}, {rate_fmt}{postfix}",
            disable=self.hide_progress,
        ) as pbar:
            while len(uniq) < nsearch:
                batch_timing: Dict[str, str] = {
                    "acquisition_start": datetime.now().isoformat(),
                }
                matrix = []
                pairs = []

                if self.sampling_method == "cooling_rws":
                    self.current_gamma = compute_cooling_gamma(
                        cycle_idx=count,
                        total_cycles=target_cycles,
                        schedule=self.cooling_schedule,
                        gamma_0=self.gamma_0,
                        gamma_min=self.gamma_min,
                        gamma_decay=self.gamma_decay,
                    )
                    if self.current_gamma > previous_gamma + 1e-12:
                        raise AssertionError("cooling_rws gamma_t must be monotonic non-increasing")
                    previous_gamma = self.current_gamma
                else:
                    self.current_gamma = np.nan

                batch_timing["inference_start"] = datetime.now().isoformat()
                for ii, rg in enumerate(self.reagent_lists):
                    if self.sampling_method == "random":
                        # Uniform random selection: equal probability per reagent
                        probabilities = np.ones(len(rg)) / len(rg)
                        sele = np.random.choice(len(rg), num_per_cycle, p=probabilities)
                        unique_reagents_seen[ii].update(np.unique(sele).tolist())
                        matrix.append(sele)
                        continue
                    # sample scores (roulette wheel selection)
                    stds = np.array([r.posterior_std for r in rg])
                    mu = np.array([r.posterior_mean for r in rg])
                    # Handle NaN values (but preserve std=0 for identical scores)
                    stds = np.where(np.isnan(stds), 0.0, stds)
                    mu = np.where(np.isnan(mu), 0.0, mu)
                    
                    # Check if all reagents have std=0 (all scores identical)
                    all_std_zero = np.all(stds < 1e-10)
                    
                    if all_std_zero:
                        # All reagents have identical scores (std=0), use uniform selection
                        # No need to sample or apply thermal cycling
                        probabilities = np.ones(len(rg)) / len(rg)
                    else:
                        # Sample from normal distributions
                        rg_score = rng.normal(size=len(rg)) * stds + mu
                        # apply thermal cycling
                        rg_mean = np.mean(rg_score)
                        rg_std = np.std(rg_score)
                        
                        # Handle case where sampled scores are identical (std=0 after sampling)
                        if rg_std < 1e-10:
                            # All sampled scores are the same, use uniform probabilities
                            probabilities = np.ones(len(rg)) / len(rg)
                        else:
                            centered_scores = rg_score - rg_mean
                            if self.sampling_method == "cooling_rws":
                                probabilities = compute_roulette_probabilities(
                                    rg_score,
                                    gamma_t=self.current_gamma,
                                )
                            else:
                                if ii == idx_c:
                                    # heat up
                                    rg_score = np.exp(centered_scores / rg_std / self.alpha)
                                else:
                                    # cool down
                                    rg_score = np.exp(centered_scores / rg_std / self.beta)
                                # roulette wheel selection
                                prob_sum = np.sum(rg_score)
                                if prob_sum == 0 or np.isnan(prob_sum) or not np.isfinite(prob_sum):
                                    # Fallback to uniform probabilities if all probabilities are invalid
                                    self.logger.warning(f"Invalid probabilities in search phase, using uniform selection for reagent set {ii}")
                                    probabilities = np.ones(len(rg)) / len(rg)
                                else:
                                    probabilities = rg_score / prob_sum
                                    # Ensure probabilities are valid (no NaN, sum to 1)
                                    probabilities = np.nan_to_num(probabilities, nan=0.0, posinf=0.0, neginf=0.0)
                                    if np.sum(probabilities) > 0:
                                        probabilities = probabilities / np.sum(probabilities)  # Renormalize
                                    else:
                                        probabilities = np.ones(len(rg)) / len(rg)  # Uniform fallback
                    
                    sele = np.random.choice(len(rg), num_per_cycle, p=probabilities)
                    unique_reagents_seen[ii].update(np.unique(sele).tolist())
                    matrix.append(sele)
                if self.sampling_method != "cooling_rws":
                    idx_c = (idx_c + 1) % n_component
                pairs = np.array(matrix).transpose()
                batch_timing["inference_end"] = datetime.now().isoformat()

                n_uniq = 0
                for comb in pairs:
                    ss = "_".join(str(rr) for rr in comb)
                    if ss not in uniq:
                        pairs_u.append(comb.tolist())
                        uniq[ss] = None
                        n_resample = 0
                        n_uniq += 1
                    else:
                        n_resample += 1
                # stop criteria check
                if n_resample >= stop:
                    self.logger.info(f"Stop criteria reached with the number of resamples: {n_resample}")
                    break

                if len(uniq) < nsearch:
                    # adaptive Temp control
                    if self.sampling_method != "cooling_rws" and n_uniq < se_threshold_alpha:
                        old_alpha = self.alpha
                        self.alpha += 0.1  # Larger step for faster adaptation
                        self.logger.info(f"Temperature adjustment: alpha increased from {old_alpha:.4f} to {self.alpha:.4f} (n_uniq={n_uniq} < threshold={se_threshold_alpha})")
                        if n_uniq == 0:
                            old_beta = self.beta
                            self.beta += 0.05  # Larger step for faster adaptation
                            self.logger.info(f"Temperature adjustment: beta increased from {old_beta:.4f} to {self.beta:.4f} (n_uniq=0, no unique compounds found)")
                    # collect enough compounds to maximize multiprocessing efficiency
                    if len(pairs_u) < min_cpds_per_batch:
                        continue

                batch_timing["acquisition_end"] = datetime.now().isoformat()

                # Evaluate batch using Fragmenstein (NOT Pool - Fragmenstein handles parallelization)
                batch_timing["scoring_start"] = datetime.now().isoformat()
                results, pairs_expanded = self._evaluate_batch_with_fragmenstein(pairs_u)
                batch_timing["scoring_end"] = datetime.now().isoformat()

                # Update reagents (one single_update per product score)
                batch_timing["training_start"] = datetime.now().isoformat()
                for r, p in zip(results, pairs_expanded):
                    if np.isfinite(r[0]):
                        out_list.append(r)
                        for idx, rdx in enumerate(p):
                            self.reagent_lists[idx][rdx].single_update(r[0] * self.scaling)
                batch_timing["training_end"] = datetime.now().isoformat()

                self.batch_timings[f"batch{count + 1}"] = batch_timing
                
                # Always accumulate for combined .pkl.gz when we have full placements
                if self._last_batch_full_results is not None and not self._last_batch_full_results.empty:
                    out_df = self._last_batch_full_results.copy()
                    if 'path_to_mol' in out_df.columns:
                        out_df = out_df[out_df['path_to_mol'].notna()].copy()
                    if not out_df.empty:
                        out_df = out_df.copy()
                        out_df['iteration'] = count
                        out_df['is_warmup'] = False
                        out_df['timestamp'] = datetime.now().isoformat()
                        if len(pairs_expanded) == len(out_df):
                            out_df['combo_key'] = ["_".join(str(x) for x in p) for p in pairs_expanded]
                        out_for_pkl = self._collapse_interaction_columns(out_df.copy())
                        out_for_pkl = out_for_pkl.drop(columns=['path_to_mol'], errors='ignore')
                        self._accumulated_results_dfs.append(out_for_pkl)

                # Optionally write search results to CSV incrementally
                if results_filename and self.save_incremental_csv:
                    results_path = os.path.join(self.output_dir, results_filename) if self.output_dir else results_filename
                    write_header = not search_header_written
                    if self._last_batch_full_results is not None and not self._last_batch_full_results.empty:
                        out_df = self._last_batch_full_results.copy()
                        if 'path_to_mol' in out_df.columns:
                            out_df = out_df[out_df['path_to_mol'].notna()].copy()
                        if not out_df.empty:
                            out_df['iteration'] = count
                            out_df['is_warmup'] = False
                            out_df['timestamp'] = datetime.now().isoformat()
                            if len(pairs_expanded) == len(out_df):
                                out_df['combo_key'] = ["_".join(str(x) for x in p) for p in pairs_expanded]
                            out_df = self._collapse_interaction_columns(out_df)
                            out_df = self._drop_mol_columns_for_csv(out_df)
                            priority_cols = ['score', 'iteration', 'is_warmup', 'timestamp']
                            other_cols = [c for c in out_df.columns if c not in priority_cols]
                            out_df = out_df[priority_cols + other_cols]
                            out_df.to_csv(results_path, mode="a" if not write_header else "w", header=write_header, index=False, na_rep="nan")
                            search_header_written = True
                            self.logger.debug(f"Wrote {len(out_df)} rows to search results CSV")
                        else:
                            self.logger.warning(f"_last_batch_full_results filtered to empty (no valid path_to_mol), falling back to old format")
                    if not search_header_written and results:
                        if self._last_batch_full_results is None:
                            self.logger.warning(f"Using fallback format: _last_batch_full_results is None")
                        elif self._last_batch_full_results is not None and self._last_batch_full_results.empty:
                            self.logger.warning(f"Using fallback format: _last_batch_full_results is empty")
                        if len(results) > 0 and len(results[0]) > 3:
                            if len(results[0]) >= 7:
                                out_df = pd.DataFrame(results, columns=["score", "SMILES", "Name", "pose_path", "ddG", "RMSD", "n_interactions"])
                            else:
                                out_df = pd.DataFrame(results, columns=["score", "SMILES", "Name", "ddG", "RMSD", "n_interactions"])
                        else:
                            out_df = pd.DataFrame(results, columns=["score", "SMILES", "Name"])
                        out_df['iteration'] = count
                        out_df['is_warmup'] = False
                        out_df['timestamp'] = datetime.now().isoformat()
                        if len(pairs_expanded) == len(out_df):
                            out_df['combo_key'] = ["_".join(str(x) for x in p) for p in pairs_expanded]
                        out_df.to_csv(results_path, mode="a" if not write_header else "w", header=write_header, index=False, na_rep="nan")
                        search_header_written = True
                
                # Logging
                if count % 100 == 0 and out_list:
                    if self.scaling > 0:
                        top_result = max(out_list, key=lambda x: x[0] if np.isfinite(x[0]) else -np.inf)
                    else:
                        top_result = min(out_list, key=lambda x: x[0] if np.isfinite(x[0]) else np.inf)
                    top_score, top_smiles, top_name = top_result[:3]
                    self.logger.info(
                        f"Iteration: {count} best score: {top_score:.2f} smiles: {top_smiles} combi: {top_name}"
                    )
                
                # Log reagent distribution summary every 500 iterations
                if count % 500 == 0:
                    self.logger.info(f"=== Reagent Distributions at Iteration {count} ===")
                    for rg_idx, rg in enumerate(self.reagent_lists):
                        if len(rg) == 0:
                            continue
                        posterior_means = [r.posterior_mean for r in rg]
                        n_observations = [r.n for r in rg]
                        self.logger.info(
                            f"  Group {rg_idx}: posterior_mean range=[{min(posterior_means):.3f}, {max(posterior_means):.3f}], "
                            f"std={np.std(posterior_means):.4f}, obs/reagent=[{min(n_observations)}, {max(n_observations)}]"
                        )

                finite_scores_cycle = [r[0] for r in results if np.isfinite(r[0])]
                best_so_far = np.nan
                if out_list:
                    valid_scores_all = [r[0] for r in out_list if np.isfinite(r[0])]
                    if valid_scores_all:
                        best_so_far = max(valid_scores_all) if self.scaling > 0 else min(valid_scores_all)

                cycle_metrics_row = {
                    "cycle": int(count),
                    "gamma_t": float(self.current_gamma) if np.isfinite(self.current_gamma) else np.nan,
                    "candidate_molecules_proposed": int(len(pairs)),
                    "unique_new_molecules_accepted": int(n_uniq),
                    "fraction_new_over_attempted": float(n_uniq / len(pairs)) if len(pairs) > 0 else 0.0,
                    "best_score_so_far": float(best_so_far) if np.isfinite(best_so_far) else np.nan,
                    "mean_new_score": float(np.mean(finite_scores_cycle)) if finite_scores_cycle else np.nan,
                    "median_new_score": float(np.median(finite_scores_cycle)) if finite_scores_cycle else np.nan,
                    "cumulative_evaluations": int(len(out_list)),
                    "unique_reagents_sampled_per_component_so_far": json.dumps(
                        [len(s) for s in unique_reagents_seen]
                    ),
                }
                if self.output_dir:
                    self._append_cycle_metrics(self.output_dir, cycle_metrics_row)

                # Checkpoint and reagent stats (before incrementing count)
                if checkpoint_interval > 0 and count > 0 and count % checkpoint_interval == 0 and self.output_dir:
                    self.save_checkpoint(
                        self.output_dir, count, uniq, max_products_to_evaluate
                    )
                if save_reagent_stats_over_iterations and reagent_stats_interval > 0 and count % reagent_stats_interval == 0 and self.output_dir:
                    self._append_reagent_stats_over_iterations(self.output_dir, count)

                # Progress bar update
                incr = len(pairs_u)
                if pbar.n + incr > nsearch:
                    incr = nsearch - pbar.n
                pbar.update(incr)
                
                # Clear pairs_u
                pairs_u = []
                # iterations
                count += 1

            self.search_end_time = datetime.now().isoformat()
        return out_list

