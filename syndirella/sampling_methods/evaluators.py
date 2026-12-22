#!/usr/bin/env python3
"""
Evaluators for TS/RWS pipeline.

Each evaluator class IS a score function - it directly implements scoring via
an evaluate() method that returns a score to maximize/minimize.
"""

import logging
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Union, Dict, Any, Optional, List, Tuple
import numpy as np
import pandas as pd

try:
    import hippo
except ImportError:
    hippo = None
    logging.warning("HIPPO not available - UniqueInteractionsEvaluator will not work")

logger = logging.getLogger(__name__)


def compute_weighted_sum_ie_score(
    n_interactions,
    n_heavy_atoms,
    ddg,
    rmsd,
    *,
    w_interactions: float = 0.5,
    w_ddg: float = 0.3,
    w_rmsd: float = 0.2,
    max_interaction_efficiency: float = 0.5,
    ddg_good: float = -50.0,
    ddg_bad: float = 500.0,
    rmsd_good: float = 0.5,
    rmsd_bad: float = 5.0,
):
    """Delegate IE weighted-sum scoring to WeightedSumEvaluator internals."""
    return WeightedSumEvaluator._compute_interaction_efficiency_score(
        n_interactions=n_interactions,
        n_heavy_atoms=n_heavy_atoms,
        ddg=ddg,
        rmsd=rmsd,
        w_interactions=w_interactions,
        w_ddg=w_ddg,
        w_rmsd=w_rmsd,
        max_interaction_efficiency=max_interaction_efficiency,
        ddg_good=ddg_good,
        ddg_bad=ddg_bad,
        rmsd_good=rmsd_good,
        rmsd_bad=rmsd_bad,
    )


def compute_soft_threshold_ie_score(
    n_interactions,
    n_heavy_atoms,
    ddg,
    rmsd,
    *,
    ddg_threshold: float = 50.0,
    ddg_steepness: float = 0.02,
    ddg_floor: float = 0.0,
    rmsd_threshold: float = 2.5,
    rmsd_steepness: float = 2.0,
    rmsd_floor: float = 0.0,
):
    """Delegate IE soft-threshold scoring to SoftThresholdEvaluator internals."""
    return SoftThresholdEvaluator._compute_interaction_efficiency_score(
        n_interactions=n_interactions,
        n_heavy_atoms=n_heavy_atoms,
        ddg=ddg,
        rmsd=rmsd,
        ddg_threshold=ddg_threshold,
        ddg_steepness=ddg_steepness,
        ddg_floor=ddg_floor,
        rmsd_threshold=rmsd_threshold,
        rmsd_steepness=rmsd_steepness,
        rmsd_floor=rmsd_floor,
    )


class Evaluator(ABC):
    """Base abstract class for evaluators."""
    
    @abstractmethod
    def evaluate(self, *args, **kwargs) -> float:
        """
        Evaluate input and return a score.
        
        Args:
            *args: Evaluator-specific positional inputs.
            **kwargs: Evaluator-specific keyword inputs.
            
        Returns:
            Score as float (or np.nan if evaluation fails)
        """
        pass

    def evaluate_batch(self, items: List[Tuple[str, str, str]]) -> List[float]:
        """
        Score a batch of (r1_smiles, r2_smiles, series_id) triples.

        The default implementation loops over evaluate(), so every evaluator
        works unchanged and lookup-backed evaluators stay bit-identical to the
        unbatched path. Override this where scoring a batch is cheaper than
        scoring its members one at a time -- most importantly where scoring
        means placing molecules, which parallelises across cores.

        Args:
            items: (r1_smiles, r2_smiles, series_id) triples to score.

        Returns:
            One score per item, in the order given.
        """
        return [
            self.evaluate(pd.Series(), r1_smiles=r1, r2_smiles=r2, series_id=sid)
            for r1, r2, sid in items
        ]

    @property
    @abstractmethod
    def counter(self) -> int:
        """Return the number of evaluations performed."""
        pass


class DatabaseLookupEvaluator(Evaluator):
    """
    Lookup-only evaluator backed by a parquet table keyed on reactant SMILES.

    This evaluator is intended for fast replay experiments where score values
    already exist (for example GNINA CNN_VS), so no docking/pose computation
    is needed during sampling.
    """

    lookup_only = True

    _DEFAULT_RMSD_FALLBACKS = ["comRMSD", "RMSD", "rmsd"]

    def __init__(self, input_dict: Dict[str, Any]):
        self.num_evaluations = 0

        self.parquet_path = input_dict.get("parquet_path")
        if not self.parquet_path:
            raise ValueError("DatabaseLookupEvaluator requires evaluator_arg.parquet_path")

        _score_col = input_dict.get("score_column")
        _score_expr = input_dict.get("score_expr")
        if _score_col and _score_expr:
            raise ValueError(
                "DatabaseLookupEvaluator: specify either score_column or score_expr, not both."
            )
        if _score_expr:
            # Derive a sanitised column name from the expression (mirrors _resolve_score_col)
            _score_col = (
                _score_expr
                .replace(" ", "")
                .replace("*", "x")
                .replace("/", "_div_")
                .replace("+", "_plus_")
                .replace("-", "_minus_")
                .replace("(", "_")
                .replace(")", "_")
                .strip("_")
            )
        self.score_column = _score_col
        self.score_expr = _score_expr  # None if a plain column is used
        self.r1_column = input_dict.get("r1_column", "r1_smiles_key")
        self.r2_column = input_dict.get("r2_column", "r2_smiles_key")
        self.series_id_column = input_dict.get("series_id_column")
        if not self.series_id_column:
            raise ValueError(
                "DatabaseLookupEvaluator requires 'series_id_column' to be set in evaluator_arg "
                "so lookup keys are disambiguated per series."
            )
        self.rmsd_column = input_dict.get("rmsd_column", "minimizedRMSD")
        self.rmsd_column_fallbacks = input_dict.get(
            "rmsd_column_fallbacks", self._DEFAULT_RMSD_FALLBACKS
        )
        self.key_separator = input_dict.get("key_separator", "__")
        self.duplicate_policy = input_dict.get("duplicate_policy", "max_score")

        if self.duplicate_policy not in {"max_score", "first", "error"}:
            raise ValueError(
                "DatabaseLookupEvaluator duplicate_policy must be one of: "
                "max_score, first, error"
            )

        parquet_path = Path(self.parquet_path)
        if not parquet_path.exists():
            raise FileNotFoundError(f"Database lookup parquet not found: {parquet_path}")

        # When score_expr is set we read the raw constituent columns instead of the
        # (not-yet-existing) derived column, then compute it after loading.
        if self.score_expr:
            available_columns = self._get_parquet_columns(parquet_path)
            expr_cols = [c for c in available_columns if c in self.score_expr]
            columns_to_read = list({self.r1_column, self.r2_column, *expr_cols})
        else:
            columns_to_read = [self.r1_column, self.r2_column, self.score_column]
        available_columns = self._get_parquet_columns(parquet_path)
        resolved_rmsd_column = self._resolve_rmsd_column(available_columns)
        if resolved_rmsd_column and resolved_rmsd_column not in columns_to_read:
            columns_to_read.append(resolved_rmsd_column)
        if self.series_id_column and self.series_id_column not in columns_to_read:
            columns_to_read.append(self.series_id_column)

        try:
            lookup_df = pd.read_parquet(parquet_path, columns=columns_to_read)
        except Exception as exc:
            # Fallback for parquet engines where schema inspection is unavailable.
            if resolved_rmsd_column and resolved_rmsd_column != self.rmsd_column:
                raise
            base_cols = (
                [self.r1_column, self.r2_column, *expr_cols]
                if self.score_expr
                else [self.r1_column, self.r2_column, self.score_column]
            )
            if self.series_id_column and self.series_id_column not in base_cols:
                base_cols.append(self.series_id_column)
            lookup_df = pd.read_parquet(parquet_path, columns=base_cols)
            resolved_rmsd_column = self._resolve_rmsd_column(set(lookup_df.columns))
            if resolved_rmsd_column:
                logger.warning(
                    "Could not read requested RMSD column '%s' from %s (%s). "
                    "Proceeding without RMSD in lookup evaluator.",
                    self.rmsd_column,
                    parquet_path,
                    exc,
                )

        self.rmsd_column = resolved_rmsd_column

        # Compute derived score column from expression if needed
        if self.score_expr:
            for c in lookup_df.columns:
                if c in self.score_expr and not pd.api.types.is_float_dtype(lookup_df[c]):
                    lookup_df[c] = pd.to_numeric(lookup_df[c], errors="coerce")
            lookup_df[self.score_column] = lookup_df.eval(self.score_expr)
            logger.info(
                "Derived score column '%s' from expr: %s", self.score_column, self.score_expr
            )

        missing_cols = [
            col
            for col in [self.r1_column, self.r2_column, self.score_column]
            if col not in lookup_df.columns
        ]
        if self.series_id_column and self.series_id_column not in lookup_df.columns:
            missing_cols.append(self.series_id_column)
        if missing_cols:
            raise ValueError(
                f"Database lookup parquet is missing required columns: {missing_cols}"
            )

        lookup_df = lookup_df.copy()
        lookup_df[self.r1_column] = lookup_df[self.r1_column].astype("string").str.strip()
        lookup_df[self.r2_column] = lookup_df[self.r2_column].astype("string").str.strip()
        lookup_df[self.score_column] = pd.to_numeric(lookup_df[self.score_column], errors="coerce")
        if self.rmsd_column and self.rmsd_column in lookup_df.columns:
            lookup_df[self.rmsd_column] = pd.to_numeric(lookup_df[self.rmsd_column], errors="coerce")
        if self.series_id_column:
            lookup_df[self.series_id_column] = lookup_df[self.series_id_column].astype("string").str.strip()

        valid_key_mask = (
            lookup_df[self.r1_column].notna()
            & lookup_df[self.r2_column].notna()
            & (lookup_df[self.r1_column] != "")
            & (lookup_df[self.r2_column] != "")
        )
        if self.series_id_column:
            valid_key_mask = (
                valid_key_mask
                & lookup_df[self.series_id_column].notna()
                & (lookup_df[self.series_id_column] != "")
            )
        lookup_df = lookup_df.loc[valid_key_mask].copy()

        key_parts = [lookup_df[self.r1_column], lookup_df[self.r2_column]]
        if self.series_id_column:
            key_parts = [lookup_df[self.series_id_column]] + key_parts
        lookup_df["_lookup_key"] = key_parts[0].str.cat(key_parts[1:], sep=self.key_separator)

        duplicate_mask = lookup_df.duplicated("_lookup_key", keep=False)
        n_duplicate_rows = int(duplicate_mask.sum())
        if n_duplicate_rows:
            if self.duplicate_policy == "error":
                raise ValueError(
                    f"Found {n_duplicate_rows} duplicate lookup rows in {parquet_path}. "
                    "Set duplicate_policy to 'first' or 'max_score' to resolve."
                )
            if self.duplicate_policy == "first":
                lookup_df = lookup_df.drop_duplicates("_lookup_key", keep="first")
            else:
                lookup_df = lookup_df.sort_values(
                    by=["_lookup_key", self.score_column],
                    ascending=[True, False],
                    na_position="last",
                ).drop_duplicates("_lookup_key", keep="first")

        self._lookup: Dict[str, Dict[str, float]] = {}
        for row in lookup_df.itertuples(index=False):
            r1_value = getattr(row, self.r1_column)
            r2_value = getattr(row, self.r2_column)
            series_value = getattr(row, self.series_id_column) if self.series_id_column else None
            key = self._make_lookup_key(r1_value, r2_value, series_value)
            if key is None:
                continue
            score = getattr(row, self.score_column)
            rmsd = (
                getattr(row, self.rmsd_column)
                if self.rmsd_column and self.rmsd_column in lookup_df.columns
                else np.nan
            )
            self._lookup[key] = {
                "score": float(score) if pd.notna(score) else np.nan,
                "rmsd": float(rmsd) if pd.notna(rmsd) else np.nan,
            }

        logger.info(
            "Initialized DatabaseLookupEvaluator with %d unique keys from %s "
            "(score_column=%s, rmsd_column=%s, duplicate_policy=%s, series_id_column=%s)",
            len(self._lookup),
            parquet_path,
            self.score_column,
            self.rmsd_column,
            self.duplicate_policy,
            self.series_id_column,
        )

    def _get_parquet_columns(self, parquet_path: Path) -> Optional[set]:
        """Best-effort parquet schema read used for optional RMSD fallback selection."""
        try:
            import pyarrow.parquet as pq  # type: ignore

            return set(pq.ParquetFile(parquet_path).schema.names)
        except Exception:
            return None

    def _resolve_rmsd_column(self, available_columns: Optional[set]) -> Optional[str]:
        if self.rmsd_column is None:
            return None

        if available_columns is None:
            return self.rmsd_column

        if self.rmsd_column in available_columns:
            return self.rmsd_column

        for candidate in self.rmsd_column_fallbacks:
            if candidate in available_columns:
                logger.info(
                    "Requested RMSD column '%s' not found; using fallback '%s'.",
                    self.rmsd_column,
                    candidate,
                )
                return candidate

        logger.warning(
            "No RMSD column found in lookup parquet. Requested '%s' and fallbacks %s.",
            self.rmsd_column,
            self.rmsd_column_fallbacks,
        )
        return None

    @property
    def counter(self) -> int:
        return self.num_evaluations

    def _make_lookup_key(self, r1_smiles: Any, r2_smiles: Any, series_id: Any = None) -> Optional[str]:
        if r1_smiles is None or r2_smiles is None:
            return None
        if pd.isna(r1_smiles) or pd.isna(r2_smiles):
            return None
        r1_text = str(r1_smiles).strip()
        r2_text = str(r2_smiles).strip()
        if not r1_text or not r2_text:
            return None
        if self.series_id_column:
            if series_id is None or pd.isna(series_id):
                return None
            series_text = str(series_id).strip()
            if not series_text:
                return None
            return f"{series_text}{self.key_separator}{r1_text}{self.key_separator}{r2_text}"
        return f"{r1_text}{self.key_separator}{r2_text}"

    def lookup_by_reactants(self, r1_smiles: Any, r2_smiles: Any, series_id: Any = None) -> Dict[str, Any]:
        lookup_key = self._make_lookup_key(r1_smiles, r2_smiles, series_id)
        if lookup_key is None:
            return {
                "found": False,
                "lookup_key": None,
                "score": np.nan,
                "rmsd": np.nan,
            }

        matched = self._lookup.get(lookup_key)
        if matched is None:
            return {
                "found": False,
                "lookup_key": lookup_key,
                "score": np.nan,
                "rmsd": np.nan,
            }

        return {
            "found": True,
            "lookup_key": lookup_key,
            "score": matched.get("score", np.nan),
            "rmsd": matched.get("rmsd", np.nan),
        }

    def evaluate(self, input_data, **kwargs) -> float:
        self.num_evaluations += 1

        r1_smiles = kwargs.get("r1_smiles") or kwargs.get("r1_smiles_key")
        r2_smiles = kwargs.get("r2_smiles") or kwargs.get("r2_smiles_key")
        series_id = kwargs.get("series_id")

        if (r1_smiles is None or r2_smiles is None) and isinstance(input_data, dict):
            r1_smiles = input_data.get("r1_smiles") or input_data.get("r1_smiles_key")
            r2_smiles = input_data.get("r2_smiles") or input_data.get("r2_smiles_key")
        if series_id is None and isinstance(input_data, dict):
            series_id = input_data.get("series_id")

        result = self.lookup_by_reactants(r1_smiles, r2_smiles, series_id)
        score = result.get("score", np.nan)
        return float(score) if not pd.isna(score) else np.nan


# Alias to support concise class naming in configs.
DatabaseLookup = DatabaseLookupEvaluator


class UniqueInteractionsEvaluator(Evaluator):
    """
    Evaluator that counts unique protein-ligand interactions.
    
    Counts unique interactions based on concatenation of:
    chain_name + residue_name + residue_number + interaction_type
    """
    
    def __init__(self, input_dict: Dict[str, Any]):
        """
        Initialize the evaluator.
        
        Args:
            input_dict: Dictionary containing:
                - db_path: Path to HIPPO database (optional). If omitted, scoring uses only
                  pre-calculated n_interactions from Fragmenstein (e.g. when fragmenstein_use_interactions=True).
                - target_name: Name of the target (optional, defaults to extracting from db_path)
        """
        if hippo is None:
            raise ImportError("HIPPO library is required for UniqueInteractionsEvaluator")
        
        self.num_evaluations = 0
        if "db_path" in input_dict and input_dict["db_path"]:
            self.db_path = Path(input_dict["db_path"])
            if "target_name" in input_dict:
                self.target_name = input_dict["target_name"]
            else:
                db_name = self.db_path.stem
                if db_name.startswith("ts-"):
                    self.target_name = db_name[3:]
                else:
                    self.target_name = db_name
            logger.info(f"Initializing HIPPO animal: {self.target_name} at {self.db_path}")
            self.animal = hippo.HIPPO(self.target_name, self.db_path)
        else:
            self.db_path = None
            self.target_name = input_dict.get("target_name", "unknown")
            self.animal = None
            logger.info("No db_path in evaluator_arg; using Fragmenstein interaction counts only (n_interactions).")
        
        # Get reference pose from template name (same logic as add_syndirella_elabs)
        # Template name comes from input CSV (e.g., "A0926a_apo-desolv")
        template_name = input_dict.get("template_name")
        self._reference_pose = None
        if template_name and self.animal is not None:
            try:
                # Extract base name from template (same as HIPPO's add_syndirella_elabs)
                # Remove .pdb and _apo-desolv suffixes
                # Handle both string template names and Path objects
                if isinstance(template_name, str):
                    # If it's a string, treat it as a filename and extract base name
                    base_name = template_name.removesuffix(".pdb").removesuffix("_apo-desolv")
                    # Remove any directory path if present
                    if "/" in base_name or "\\" in base_name:
                        base_name = Path(base_name).stem
                else:
                    # If it's already a Path object
                    base_name = template_name.name.removesuffix(".pdb").removesuffix("_apo-desolv")
                # Look up pose by base name (same as HIPPO: self.poses[base_name])
                self._reference_pose = self.animal.poses[base_name]
                if self._reference_pose:
                    logger.info(f"Using reference pose from template '{template_name}': {self._reference_pose.alias or self._reference_pose.name} (ID: {self._reference_pose.id})")
                else:
                    logger.warning(f"Could not find reference pose for template '{template_name}' (base_name: '{base_name}'). Interactions may not be calculated for .mol files.")
            except Exception as e:
                logger.warning(f"Could not find reference pose from template '{template_name}': {e}. Interactions may not be calculated for .mol files.")
        elif template_name and self.animal is None:
            logger.debug("template_name provided but db_path not set; reference pose not used.")
        elif not template_name:
            logger.warning("No template_name provided in evaluator_arg. Reference pose will not be set. Interactions may not be calculated for .mol files.")
        
        # Cache for pose lookups to avoid re-registering
        # Limit cache size to prevent memory issues (LRU-style: keep most recent 1000)
        self._pose_cache = {}
        self._max_cache_size = 1000  # Limit cache to prevent memory growth
    
    @property
    def counter(self) -> int:
        """Return the number of evaluations performed."""
        return self.num_evaluations
    
    def evaluate(self, pose_path_or_pose: Union[str, Path, Any], smiles: Optional[str] = None, iteration: Optional[int] = None, ddG: Optional[float] = None, rmsd: Optional[float] = None, n_interactions: Optional[float] = None, LE: Optional[float] = None, n_heavy_atoms: Optional[int] = None) -> float:
        """
        Evaluate a pose and return the count of unique interactions.
        
        Args:
            pose_path_or_pose: Path to pose file (PDB/mol) or HIPPO Pose object (ignored if n_interactions provided)
            smiles: SMILES string for the compound (required for registering new poses, ignored if n_interactions provided)
            iteration: Iteration number to include in alias (for uniqueness, ignored if n_interactions provided)
            ddG: Delta delta G value (unused, for interface compatibility with CombinedScoreEvaluator)
            rmsd: RMSD value (unused, for interface compatibility with CombinedScoreEvaluator)
            n_interactions: Optional pre-calculated interaction count (from Fragmenstein). If provided, returns this directly without accessing HIPPO.
            LE: Ligand efficiency (unused, for interface compatibility)
            n_heavy_atoms: Number of heavy atoms (unused, for interface compatibility)
            
        Returns:
            Count of unique interactions (chain + residue + interaction_type)
            Returns np.nan if evaluation fails
        """
        self.num_evaluations += 1
        
        # If n_interactions is provided, return it directly (from Fragmenstein)
        if n_interactions is not None and not np.isnan(n_interactions):
            if self.num_evaluations <= 3:
                logger.info(f"[use_fragmenstein_interactions] UniqueInteractionsEvaluator: Using provided n_interactions={n_interactions} (skipping HIPPO)")
            return float(n_interactions)
        
        # Without db_path we can only use n_interactions; cannot score from pose files
        if self.animal is None:
            return np.nan
        
        try:
            # Handle different input types
            if isinstance(pose_path_or_pose, (str, Path)):
                pose_path = Path(pose_path_or_pose)
                
                # Check if path is valid (not NaN or None)
                if pose_path is None or (isinstance(pose_path, float) and np.isnan(pose_path)):
                    logger.warning(f"Invalid pose path (NaN or None): {pose_path_or_pose}")
                    return np.nan
                
                # Convert to string first if it's a float (shouldn't happen, but handle it)
                if isinstance(pose_path_or_pose, (int, float)):
                    logger.warning(f"Pose path is numeric instead of string: {pose_path_or_pose}")
                    return np.nan
                
                if not pose_path.exists():
                    logger.warning(f"Pose file not found: {pose_path} (resolved: {pose_path.resolve() if pose_path.is_absolute() else 'relative path'})")
                    return np.nan
                
                # Check if file is readable
                if not os.access(pose_path, os.R_OK):
                    logger.warning(f"Pose file is not readable: {pose_path}")
                    return np.nan
                
                # Check cache first
                cache_key = str(pose_path.resolve())
                if cache_key in self._pose_cache:
                    pose = self._pose_cache[cache_key]
                else:
                    # Check if pose already exists in database before registering
                    pose = self._get_or_register_pose(pose_path, smiles=smiles, iteration=iteration)
                    if pose is None:
                        logger.debug(f"Failed to get or register pose: {pose_path}")
                        return np.nan
                    # Limit cache size to prevent memory growth
                    if len(self._pose_cache) >= self._max_cache_size:
                        # Remove oldest entries (simple: remove first 10% of cache)
                        keys_to_remove = list(self._pose_cache.keys())[:self._max_cache_size // 10]
                        for key in keys_to_remove:
                            del self._pose_cache[key]
                    self._pose_cache[cache_key] = pose
            else:
                # Assume it's already a HIPPO Pose object
                pose = pose_path_or_pose
            
            # Get interactions for this pose
            # If pose has no fingerprint, calculate interactions first
            if not pose.has_fingerprint:
                logger.debug(f"Pose {pose.alias if hasattr(pose, 'alias') else pose.id} has no fingerprint. Calculating interactions...")
                # Retry logic for transient database errors
                max_attempts = 2
                for attempt in range(max_attempts):
                    try:
                        pose.calculate_interactions(commit=True)
                        break  # Success, exit retry loop
                    except Exception as e:
                        error_msg = str(e).lower()
                        # Only retry on specific database errors
                        is_retryable = (
                            "no such table" in error_msg or
                            "temp_interaction" in error_msg or
                            "cannot unpack" in error_msg
                        )
                        
                        if is_retryable and attempt < max_attempts - 1:
                            # Retry with small delay
                            delay = 0.1  # 0.1s delay
                            logger.debug(f"Retrying calculate_interactions (attempt {attempt + 1}/{max_attempts}) after {delay}s delay: {e}")
                            time.sleep(delay)
                        else:
                            # Not retryable or last attempt
                            logger.warning(f"Could not calculate interactions for pose {pose.alias if hasattr(pose, 'alias') else pose.id}: {e}")
                            return 0.0
            
            # Access interactions - this can fail if database is in inconsistent state
            try:
                interactions = pose.interactions
            except (ValueError, TypeError, AttributeError) as e:
                # Handle "cannot unpack non-iterable NoneType object" and similar errors
                error_msg = str(e)
                if "cannot unpack" in error_msg.lower() or "no such table" in error_msg.lower():
                    logger.warning(f"Database error accessing interactions for pose {pose.alias if hasattr(pose, 'alias') else pose.id}: {e}")
                    logger.debug("This may be due to concurrent database access or incomplete interaction calculation")
                    return 0.0
                else:
                    raise  # Re-raise if it's a different error
            except Exception as e:
                # Catch any other database-related errors (e.g., sqlite3.OperationalError)
                error_msg = str(e)
                if "no such table" in error_msg.lower() or "temp_interaction" in error_msg.lower():
                    logger.warning(f"Database table error accessing interactions for pose {pose.alias if hasattr(pose, 'alias') else pose.id}: {e}")
                    logger.debug("This may be due to concurrent database access or incomplete interaction calculation")
                    return 0.0
                else:
                    raise  # Re-raise if it's a different error
            
            # Check if pose has any interactions
            if len(interactions) == 0:
                logger.warning(f"Pose {pose.alias if hasattr(pose, 'alias') else pose.id} has no interactions")
                return 0.0
            
            # Build unique interaction identifiers
            unique_interactions = set()
            
            # Iterate over interactions
            # InteractionSet is iterable and returns Interaction objects
            for interaction in interactions:
                try:
                    # Get interaction properties
                    interaction_type = interaction.type
                    chain_name = interaction.feature.chain_name
                    residue_name = interaction.feature.residue_name
                    residue_number = interaction.feature.residue_number
                    
                    # Create unique identifier
                    interaction_id_str = f"{chain_name}_{residue_name}_{residue_number}_{interaction_type}"
                    unique_interactions.add(interaction_id_str)
                except Exception as e:
                    logger.warning(f"Error processing interaction {interaction.id}: {e}")
                    continue
            
            # Return count of unique interactions
            count = len(unique_interactions)
            logger.debug(f"Found {count} unique interactions for pose")
            return float(count)
            
        except Exception as e:
            logger.warning(f"Error evaluating pose: {e}")
            return np.nan
    
    def _get_or_register_pose(self, pose_path: Path, smiles: Optional[str] = None, iteration: Optional[int] = None) -> Optional[Any]:
        """
        Get existing pose from database or register new one.
        Checks for existing pose by alias before registering to avoid duplicates.
        
        Args:
            pose_path: Path to pose file (PDB or mol)
            smiles: SMILES string for the compound (required)
            iteration: Iteration number to include in alias (for uniqueness)
            
        Returns:
            HIPPO Pose object or None if registration fails
        """
        if self.animal is None:
            return None
        # First, try to find existing pose by alias (with run ID)
        base_alias = pose_path.stem
        if iteration is not None:
            alias_base = base_alias.replace("_copy", "") + f"-iter{iteration}"
        else:
            alias_base = base_alias
        
        # Generate run ID if not exists
        if not hasattr(self, '_run_id'):
            import hashlib
            import time
            db_hash = hashlib.md5((str(self.db_path) if self.db_path else "no_db").encode()).hexdigest()[:8]
            timestamp = int(time.time()) % 100000  # Last 5 digits of timestamp
            self._run_id = f"r{db_hash}{timestamp}"
            logger.info(f"Generated run ID for pose aliases: {self._run_id}")
            logger.info(f"  All poses from this run will have alias format: name-iterX-{self._run_id}")
            logger.info(f"  Use this run ID to filter poses: --run_id {self._run_id}")
        
        alias = f"{alias_base}-{self._run_id}"
        
        try:
            # Check if pose with this alias already exists
            existing_pose = self.animal.poses.get(alias)
            if existing_pose is not None:
                logger.debug(f"Found existing pose with alias '{alias}' in database, reusing it")
                return existing_pose
        except (KeyError, AttributeError):
            # Pose doesn't exist, will register new one
            pass
        
        # Pose doesn't exist, register it
        return self._register_pose(pose_path, smiles=smiles, iteration=iteration)
    
    def _register_pose(self, pose_path: Path, smiles: Optional[str] = None, iteration: Optional[int] = None) -> Optional[Any]:
        """
        Register a pose in the HIPPO database.
        
        Args:
            pose_path: Path to pose file (PDB or mol)
            smiles: SMILES string for the compound (required)
            iteration: Iteration number to include in alias (for uniqueness)
            
        Returns:
            HIPPO Pose object or None if registration fails
        """
        try:
            if smiles is None:
                logger.warning(f"SMILES required for registering pose {pose_path}. Cannot register pose.")
                return None
            
            # Extract alias from filename and add iteration number for uniqueness
            # Also add a run identifier to avoid conflicts across multiple test runs
            # Use a hash of the database path + timestamp to create unique run ID
            import hashlib
            import time
            base_alias = pose_path.stem
            if iteration is not None:
                # Add iteration number to make alias unique
                # Remove any existing "_copy" suffix that might have been added
                alias_base = base_alias.replace("_copy", "") + f"-iter{iteration}"
            else:
                alias_base = base_alias
            
            # Add run identifier to avoid conflicts across multiple test runs
            # Use first 8 chars of db path hash as run ID (consistent within same run)
            if not hasattr(self, '_run_id'):
                db_hash = hashlib.md5((str(self.db_path) if self.db_path else "no_db").encode()).hexdigest()[:8]
                timestamp = int(time.time()) % 100000  # Last 5 digits of timestamp
                self._run_id = f"r{db_hash}{timestamp}"
                logger.info(f"Generated run ID for pose aliases: {self._run_id}")
                logger.info(f"  All poses from this run will have alias format: name-iterX-{self._run_id}")
                logger.info(f"  Use this run ID to filter poses: --run_id {self._run_id}")
            
            alias = f"{alias_base}-{self._run_id}"
            
            # Get target - use target_name if available, otherwise get first target
            # Use animal.targets property (not db.get_targets())
            targets = self.animal.targets
            if not targets:
                logger.warning(f"No targets found in database")
                return None
            
            # Find target by name or use first one
            target = None
            for t in targets:
                if hasattr(t, 'name') and t.name == self.target_name:
                    target = t
                    break
                elif str(t) == self.target_name:
                    target = t
                    break
            
            if target is None:
                target = targets[0]  # Use first target if name doesn't match
                logger.debug(f"Target name '{self.target_name}' not found, using first target")
            
            target_name = target.name if hasattr(target, 'name') else str(target)
            
            # Get or register compound first
            # Try to get existing compound by SMILES
            compound = None
            try:
                # Query for existing compound with this SMILES
                compounds = self.animal.db.query_substructure(smiles, none="quiet")
                if compounds:
                    # Use first matching compound
                    compound = compounds[0]
                    logger.debug(f"Found existing compound for SMILES: {smiles}")
            except Exception as e:
                logger.debug(f"Could not query for existing compound: {e}")
            
            # If compound doesn't exist, register it
            if compound is None:
                try:
                    compound = self.animal.register_compound(
                        smiles=smiles,
                        commit=True
                    )
                    logger.debug(f"Registered new compound for SMILES: {smiles}")
                except Exception as e:
                    logger.warning(f"Failed to register compound for SMILES {smiles}: {e}")
                    return None
            
            # Register new pose with compound
            # For .mol files, we need a reference pose (with protein structure) to calculate interactions
            reference_pose_id = None
            if pose_path.suffix == '.mol' and self._reference_pose:
                reference_pose_id = self._reference_pose.id
                logger.debug(f"Using reference pose ID {reference_pose_id} for .mol file {pose_path.name}")
            
            pose = self.animal.register_pose(
                target=target_name,
                compound=compound,
                path=str(pose_path.resolve()),
                alias=alias,
                reference=reference_pose_id,  # Pass reference for .mol files
                commit=True
            )
            
            logger.debug(f"Registered pose {alias} in HIPPO database")
            
            # Reload pose to ensure interactions are calculated
            # HIPPO may need to process the pose file to calculate interactions
            try:
                # Try to reload the pose from the database to get interactions
                # This ensures interactions are calculated if they weren't during registration
                pose_id = pose.id if hasattr(pose, 'id') else None
                if pose_id:
                    # Reload pose to get fresh interactions
                    reloaded_pose = self.animal.db.get_pose(pose_id)
                    if reloaded_pose:
                        pose = reloaded_pose
                        logger.debug(f"Reloaded pose {alias} to get interactions")
            except Exception as e:
                logger.debug(f"Could not reload pose {alias}: {e}. Using original pose.")
            
            return pose
            
        except Exception as e:
            logger.warning(f"Failed to register pose {pose_path}: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return None
    
    def clean_old_poses(self, 
                        max_poses_to_keep: Optional[int] = None,
                        keep_recent_runs: int = 1,
                        run_id_pattern: Optional[str] = None,
                        dry_run: bool = False) -> int:
        """
        Clean old poses from the database to prevent it from growing too large.
        
        Args:
            max_poses_to_keep: Maximum total number of poses to keep. If None, only removes old runs.
            keep_recent_runs: Number of recent runs (by run ID) to keep. Default 1 (keep only current run).
            run_id_pattern: Optional pattern to match run IDs (e.g., "r1a2b3c4"). If None, uses current run ID.
            dry_run: If True, only report what would be deleted without actually deleting.
            
        Returns:
            Number of poses deleted (or would be deleted if dry_run=True)
        """
        if self.animal is None:
            logger.info("No database configured; skipping pose cleanup")
            return 0
        try:
            all_poses = list(self.animal.poses)
            total_poses = len(all_poses)
            
            if total_poses == 0:
                logger.info("No poses in database to clean")
                return 0
            
            logger.info(f"Database has {total_poses} poses. Starting cleanup...")
            
            # Filter to only TS-generated poses (those with -iter in alias)
            # This excludes fragment/hit poses which should never be deleted
            ts_poses = []
            fragment_poses = []
            
            for pose in all_poses:
                alias = pose.alias if hasattr(pose, 'alias') else str(pose.id)
                # Only consider poses with -iter in alias (TS-generated poses)
                if '-iter' in alias:
                    ts_poses.append(pose)
                else:
                    fragment_poses.append(pose)
            
            logger.info(f"Found {len(ts_poses)} TS-generated poses and {len(fragment_poses)} fragment/hit poses (will preserve fragments)")
            
            if len(ts_poses) == 0:
                logger.info("No TS-generated poses to clean")
                return 0
            
            # Strategy 1: Remove poses from old runs (keep only recent runs)
            poses_to_delete = []
            
            if keep_recent_runs >= 1:
                # Extract run IDs from TS poses only
                run_ids = set()
                pose_run_map = {}  # Map run_id -> list of poses
                
                for pose in ts_poses:
                    alias = pose.alias if hasattr(pose, 'alias') else str(pose.id)
                    # Extract run ID from alias (format: name-iterX-r{run_id})
                    if '-r' in alias:
                        parts = alias.rsplit('-r', 1)
                        if len(parts) == 2:
                            run_id = 'r' + parts[1]
                            run_ids.add(run_id)
                            if run_id not in pose_run_map:
                                pose_run_map[run_id] = []
                            pose_run_map[run_id].append(pose)
                
                if len(run_ids) > keep_recent_runs:
                    # Sort run IDs (assuming they contain timestamp)
                    sorted_run_ids = sorted(run_ids, reverse=True)  # Most recent first
                    run_ids_to_keep = set(sorted_run_ids[:keep_recent_runs])
                    
                    # Mark poses from old runs for deletion
                    for run_id, poses in pose_run_map.items():
                        if run_id not in run_ids_to_keep:
                            poses_to_delete.extend(poses)
                            logger.debug(f"Marked {len(poses)} poses from run {run_id} for deletion")
            
            # Strategy 2: If still too many poses, remove oldest TS poses
            # Note: max_poses_to_keep applies to ALL poses (TS + fragments)
            # So we need to account for fragment poses when calculating how many TS poses to keep
            if max_poses_to_keep is not None:
                num_fragments = len(fragment_poses)
                ts_poses_to_keep = max(0, max_poses_to_keep - num_fragments)
                
                # Get TS poses not already marked for deletion (deduplicate by ID)
                poses_to_delete_ids = {p.id for p in poses_to_delete if hasattr(p, 'id')}
                remaining_ts_poses = [p for p in ts_poses if not (hasattr(p, 'id') and p.id in poses_to_delete_ids)]
                
                if len(remaining_ts_poses) + len(poses_to_delete) > ts_poses_to_keep:
                    # Need to remove more TS poses - sort by ID (assuming lower IDs are older)
                    remaining_ts_poses.sort(key=lambda p: p.id if hasattr(p, 'id') else 0)
                    excess_count = (len(remaining_ts_poses) + len(poses_to_delete)) - ts_poses_to_keep
                    poses_to_delete.extend(remaining_ts_poses[:excess_count])
            
            # Remove duplicates by ID (Pose objects are not hashable, so can't use set())
            seen_ids = set()
            unique_poses_to_delete = []
            for pose in poses_to_delete:
                pose_id = pose.id if hasattr(pose, 'id') else None
                if pose_id is not None and pose_id not in seen_ids:
                    seen_ids.add(pose_id)
                    unique_poses_to_delete.append(pose)
                elif pose_id is None:
                    # Keep poses without IDs (shouldn't happen, but be safe)
                    unique_poses_to_delete.append(pose)
            poses_to_delete = unique_poses_to_delete
            num_to_delete = len(poses_to_delete)
            
            if num_to_delete == 0:
                logger.info("No poses need to be deleted")
                return 0
            
            if dry_run:
                logger.info(f"DRY RUN: Would delete {num_to_delete} poses (keeping {total_poses - num_to_delete})")
                # Log some examples
                for i, pose in enumerate(poses_to_delete[:5]):
                    alias = pose.alias if hasattr(pose, 'alias') else f"ID:{pose.id}"
                    logger.info(f"  Would delete: {alias}")
                if num_to_delete > 5:
                    logger.info(f"  ... and {num_to_delete - 5} more")
                return num_to_delete
            
            # Actually delete poses
            # Collect pose IDs to delete
            pose_ids_to_delete = []
            for pose in poses_to_delete:
                try:
                    pose_id = pose.id if hasattr(pose, 'id') else None
                    if pose_id is not None:
                        pose_ids_to_delete.append(pose_id)
                except Exception as e:
                    alias = pose.alias if hasattr(pose, 'alias') else "unknown"
                    logger.warning(f"Could not get ID for pose {alias}: {e}")
                    continue
            
            if not pose_ids_to_delete:
                logger.warning("No valid pose IDs to delete")
                return 0
            
            # Delete poses using HIPPO's delete_where method
            # Format IDs as SQL IN clause: (1, 2, 3, ...)
            str_ids = f"({','.join(map(str, pose_ids_to_delete))})"
            
            try:
                # Delete related data first (interactions, tags, inspirations, etc.)
                # This matches HIPPO's pset.delete() method pattern
                self.animal.db.delete_where(
                    table="interaction", 
                    key=f"interaction_pose IN {str_ids}", 
                    commit=False
                )
                self.animal.db.delete_where(
                    table="tag", 
                    key=f"tag_pose IN {str_ids}", 
                    commit=False
                )
                self.animal.db.delete_where(
                    table="inspiration", 
                    key=f"inspiration_original IN {str_ids}", 
                    commit=False
                )
                self.animal.db.delete_where(
                    table="inspiration", 
                    key=f"inspiration_derivative IN {str_ids}", 
                    commit=False
                )
                self.animal.db.delete_where(
                    table="subsite_tag", 
                    key=f"subsite_tag_pose IN {str_ids}", 
                    commit=False
                )
                
                # Update references to NULL
                self.animal.db.execute(
                    f"UPDATE pose SET pose_reference = NULL WHERE pose_id IN {str_ids}"
                )
                
                # Finally delete the poses themselves
                self.animal.db.delete_where(
                    table="pose", 
                    key=f"pose_id IN {str_ids}", 
                    commit=True
                )
                
                deleted_count = len(pose_ids_to_delete)
                
            except Exception as e:
                logger.error(f"Error deleting poses: {e}")
                import traceback
                logger.debug(traceback.format_exc())
                return 0
            
            logger.info(f"Deleted {deleted_count} poses from database (kept {total_poses - deleted_count})")
            return deleted_count
            
        except Exception as e:
            logger.error(f"Error during pose cleanup: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return 0


class CombinedScoreEvaluator(Evaluator):
    """
    Evaluator that combines unique interactions, ddG, and RMSD into a single score.
    
    Multiple penalty modes available via 'penalty_mode' parameter:
    
    1. 'sigmoid' (recommended): Smooth transition using sigmoid function
       - ddG_multiplier = 1 / (1 + exp(alpha * (ddG - ddG_threshold)))
       - Gives 0.5 at threshold, smooth decay above
       
    2. 'exponential': Exponential decay from threshold
       - ddG_multiplier = exp(-alpha * max(0, ddG - ddG_threshold))
       - Quick decay above threshold
       
    3. 'linear': Linear penalty subtracted from interactions
       - score = n_interactions - ddG_penalty - rmsd_penalty
       - More interpretable
       
    4. 'hard': Binary pass/fail at threshold
       - multiplier = 1.0 if below threshold, else 0.0
    """
    
    def __init__(self, input_dict: Dict[str, Any]):
        """
        Initialize the evaluator.
        
        Args:
            input_dict: Dictionary containing:
                - db_path: Path to HIPPO database (optional; see UniqueInteractionsEvaluator)
                - target_name: Name of the target (optional)
                - template_name: Template name for reference pose
                
                Penalty mode (choose one):
                - penalty_mode: 'sigmoid', 'exponential', 'linear', or 'hard' (default: 'sigmoid')
                
                ddG parameters:
                - ddG_threshold: ddG value at which penalty starts (default: 0)
                                 For sigmoid: center of transition
                                 For hard: strict cutoff
                - ddG_penalty_alpha: Penalty steepness (default: 0.05)
                                     For sigmoid: controls transition sharpness
                                     For exponential: decay rate
                                     For linear: penalty per kcal/mol
                
                RMSD parameters:  
                - rmsd_threshold: RMSD cutoff (default: 2.0)
                - rmsd_penalty_beta: Penalty steepness (default: 1.0)
                
                Score combination:
                - score_mode: 'multiplicative' or 'additive' (default: 'multiplicative')
                              multiplicative: score = interactions * ddG_mult * rmsd_mult
                              additive: score = interactions - ddG_penalty - rmsd_penalty
        """
        if hippo is None:
            raise ImportError("HIPPO library is required for CombinedScoreEvaluator")
        
        self.num_evaluations = 0
        
        # Penalty mode
        self.penalty_mode = input_dict.get('penalty_mode', 'sigmoid')
        self.score_mode = input_dict.get('score_mode', 'multiplicative')
        
        # ddG parameters
        self.ddG_threshold = input_dict.get('ddG_threshold', 0.0)
        self.ddG_penalty_alpha = input_dict.get('ddG_penalty_alpha', 0.05)  # Smaller default for sigmoid
        
        # RMSD parameters
        self.rmsd_threshold = input_dict.get('rmsd_threshold', 2.0)
        self.rmsd_penalty_beta = input_dict.get('rmsd_penalty_beta', 1.0)
        
        # Legacy support
        if input_dict.get('use_hard_penalty', False):
            self.penalty_mode = 'hard'
        
        logger.info(f"CombinedScoreEvaluator configuration:")
        logger.info(f"  penalty_mode: {self.penalty_mode}")
        logger.info(f"  score_mode: {self.score_mode}")
        logger.info(f"  ddG_threshold: {self.ddG_threshold}")
        logger.info(f"  ddG_penalty_alpha: {self.ddG_penalty_alpha}")
        logger.info(f"  rmsd_threshold: {self.rmsd_threshold}")
        logger.info(f"  rmsd_penalty_beta: {self.rmsd_penalty_beta}")
        
        # Log example penalty values for the chosen mode
        self._log_penalty_examples()
        
        # Initialize the underlying UniqueInteractionsEvaluator for interaction counting
        self._interactions_evaluator = UniqueInteractionsEvaluator(input_dict)
    
    def _log_penalty_examples(self):
        """Log example penalty values to help users understand the effect."""
        test_ddG_values = [-50, 0, 50, 100, 200, 500]
        test_rmsd_values = [1.0, 2.0, 3.0, 4.0, 5.0]
        
        logger.info(f"  Example ddG penalties (mode={self.penalty_mode}, threshold={self.ddG_threshold}):")
        for ddG in test_ddG_values:
            mult = self._calculate_ddG_multiplier(ddG)
            logger.info(f"    ddG={ddG:>6}: multiplier={mult:.4f}")
        
        logger.info(f"  Example RMSD penalties (threshold={self.rmsd_threshold}):")
        for rmsd in test_rmsd_values:
            mult = self._calculate_rmsd_multiplier(rmsd)
            logger.info(f"    RMSD={rmsd:.1f}: multiplier={mult:.4f}")
    
    @property
    def counter(self) -> int:
        """Return the number of evaluations performed."""
        return self.num_evaluations
    
    @property
    def animal(self):
        """Proxy to underlying evaluator's HIPPO animal for pose cleanup."""
        return self._interactions_evaluator.animal
    
    def _calculate_ddG_multiplier(self, ddG: float) -> float:
        """
        Calculate the ddG penalty multiplier based on penalty_mode.
        
        Args:
            ddG: Delta delta G value (positive = unfavorable)
            
        Returns:
            Multiplier in range [0, 1] (or penalty value for additive mode)
        """
        if np.isnan(ddG):
            if self.score_mode == 'additive':
                return 1000.0  # Large penalty for missing value
            return 0.0  # Missing ddG is penalized
        
        if self.penalty_mode == 'hard':
            # Binary: 1 if below threshold, 0 otherwise
            return 1.0 if ddG <= self.ddG_threshold else 0.0
        
        elif self.penalty_mode == 'sigmoid':
            # Sigmoid: smooth transition centered at threshold
            # 1 / (1 + exp(alpha * (ddG - threshold)))
            # At threshold: 0.5, below: approaches 1, above: approaches 0
            exponent = self.ddG_penalty_alpha * (ddG - self.ddG_threshold)
            # Clip to avoid overflow
            exponent = np.clip(exponent, -50, 50)
            return 1.0 / (1.0 + np.exp(exponent))
        
        elif self.penalty_mode == 'exponential':
            # Exponential decay from threshold
            if ddG <= self.ddG_threshold:
                return 1.0
            excess = ddG - self.ddG_threshold
            return np.exp(-self.ddG_penalty_alpha * excess)
        
        elif self.penalty_mode == 'linear':
            # Linear penalty for additive mode
            if ddG <= self.ddG_threshold:
                return 0.0  # No penalty
            excess = ddG - self.ddG_threshold
            return self.ddG_penalty_alpha * excess
        
        else:
            logger.warning(f"Unknown penalty_mode: {self.penalty_mode}, using sigmoid")
            exponent = self.ddG_penalty_alpha * (ddG - self.ddG_threshold)
            exponent = np.clip(exponent, -50, 50)
            return 1.0 / (1.0 + np.exp(exponent))
    
    def _calculate_rmsd_multiplier(self, rmsd: float) -> float:
        """
        Calculate the RMSD penalty multiplier based on penalty_mode.
        
        Args:
            rmsd: RMSD value
            
        Returns:
            Multiplier in range [0, 1] (or penalty value for additive mode)
        """
        if np.isnan(rmsd):
            if self.score_mode == 'additive':
                return 100.0  # Large penalty for missing value
            return 0.0  # Missing RMSD is penalized
        
        if self.penalty_mode == 'hard':
            # Binary: 1 if below threshold, 0 otherwise
            return 1.0 if rmsd <= self.rmsd_threshold else 0.0
        
        elif self.penalty_mode == 'sigmoid':
            # Sigmoid: smooth transition centered at threshold
            exponent = self.rmsd_penalty_beta * (rmsd - self.rmsd_threshold)
            exponent = np.clip(exponent, -50, 50)
            return 1.0 / (1.0 + np.exp(exponent))
        
        elif self.penalty_mode == 'exponential':
            # Exponential decay from threshold
            if rmsd <= self.rmsd_threshold:
                return 1.0
            excess = rmsd - self.rmsd_threshold
            return np.exp(-self.rmsd_penalty_beta * excess)
        
        elif self.penalty_mode == 'linear':
            # Linear penalty for additive mode
            if rmsd <= self.rmsd_threshold:
                return 0.0  # No penalty
            excess = rmsd - self.rmsd_threshold
            return self.rmsd_penalty_beta * excess
        
        else:
            # Default to sigmoid
            exponent = self.rmsd_penalty_beta * (rmsd - self.rmsd_threshold)
            exponent = np.clip(exponent, -50, 50)
            return 1.0 / (1.0 + np.exp(exponent))
    
    def evaluate(self, 
                 pose_path_or_pose: Union[str, Path, Any], 
                 smiles: Optional[str] = None, 
                 iteration: Optional[int] = None,
                 ddG: Optional[float] = None,
                 rmsd: Optional[float] = None,
                 n_interactions: Optional[float] = None,
                 LE: Optional[float] = None,
                 n_heavy_atoms: Optional[int] = None) -> float:
        """
        Evaluate a pose and return combined score.
        
        For multiplicative mode:
            score = n_unique_interactions * ddG_multiplier * rmsd_multiplier
            
        For additive mode:
            score = n_unique_interactions - ddG_penalty - rmsd_penalty
        
        Args:
            pose_path_or_pose: Path to pose file (PDB/mol) or HIPPO Pose object
            smiles: SMILES string for the compound
            iteration: Iteration number
            ddG: Delta delta G value (from Fragmenstein placement)
            rmsd: RMSD value (from Fragmenstein placement)
            n_interactions: Pre-calculated interaction count (from Fragmenstein)
            LE: Ligand efficiency (unused, for interface compatibility)
            n_heavy_atoms: Number of heavy atoms (unused, for interface compatibility)
            
        Returns:
            Combined score (higher is better)
            Returns np.nan if evaluation fails
        """
        self.num_evaluations += 1
        
        try:
            # Get unique interactions count
            n_interactions = self._interactions_evaluator.evaluate(
                pose_path_or_pose, 
                smiles=smiles, 
                iteration=iteration,
                n_interactions=n_interactions,
                LE=LE,
                n_heavy_atoms=n_heavy_atoms
            )
            
            if np.isnan(n_interactions):
                logger.debug(f"Could not evaluate interactions for pose")
                return np.nan
            
            # Calculate penalty values/multipliers
            ddG_value = self._calculate_ddG_multiplier(ddG if ddG is not None else np.nan)
            rmsd_value = self._calculate_rmsd_multiplier(rmsd if rmsd is not None else np.nan)
            
            # Combined score based on mode
            if self.score_mode == 'additive':
                # Additive: interactions minus penalties
                score = n_interactions - ddG_value - rmsd_value
                logger.debug(
                    f"Combined score: {score:.4f} = "
                    f"{n_interactions} interactions - "
                    f"{ddG_value:.4f} (ddG penalty, ddG={ddG if ddG is not None else 'N/A'}) - "
                    f"{rmsd_value:.4f} (RMSD penalty, RMSD={rmsd if rmsd is not None else 'N/A'})"
                )
            else:
                # Multiplicative: interactions times multipliers
                score = n_interactions * ddG_value * rmsd_value
                logger.debug(
                    f"Combined score: {score:.4f} = "
                    f"{n_interactions} interactions × "
                    f"{ddG_value:.4f} (ddG={ddG if ddG is not None else 'N/A'}) × "
                    f"{rmsd_value:.4f} (RMSD={rmsd if rmsd is not None else 'N/A'})"
                )
            
            return float(score)
            
        except Exception as e:
            logger.warning(f"Error evaluating pose: {e}")
            return np.nan
    
    def clean_old_poses(self, 
                        max_poses_to_keep: Optional[int] = None,
                        keep_recent_runs: int = 1,
                        run_id_pattern: Optional[str] = None,
                        dry_run: bool = False) -> int:
        """Proxy to underlying evaluator's clean_old_poses method."""
        return self._interactions_evaluator.clean_old_poses(
            max_poses_to_keep=max_poses_to_keep,
            keep_recent_runs=keep_recent_runs,
            run_id_pattern=run_id_pattern,
            dry_run=dry_run
        )


class WeightedSumEvaluator(Evaluator):
    """
    Evaluator that combines normalized interactions, ddG, and RMSD as a weighted sum.
    
    Score = w_int × norm_interactions + w_ddG × norm_ddG + w_rmsd × norm_rmsd
    
    Each component is normalized to [0, 1]:
    - norm_interactions: interactions / max_interactions (capped)
    - norm_ddG: 1.0 for very negative ddG, 0.0 for very high ddG (linear interpolation)
    - norm_rmsd: 1.0 for low RMSD, 0.0 for high RMSD (linear interpolation)
    
    Supports three interaction modes via 'interaction_mode' parameter:
    - "raw_interactions" (default): Use n_interactions directly
    - "ligand_efficiency": Use LE (= -ΔΔG / N_HA) from Fragmenstein
    - "interaction_efficiency": Use n_interactions / n_heavy_atoms
    
    This approach:
    - Keeps interactions as the primary driver (highest weight)
    - Allows ddG and RMSD to contribute proportionally
    - Easy to interpret and tune via weights
    """
    
    def __init__(self, input_dict: Dict[str, Any]):
        """
        Initialize the evaluator.
        
        Args:
            input_dict: Dictionary containing:
                - db_path: Path to HIPPO database (optional; see UniqueInteractionsEvaluator)
                - target_name: Name of the target (optional)
                - template_name: Template name for reference pose
                
                Interaction mode:
                - interaction_mode: "raw_interactions", "ligand_efficiency", or "interaction_efficiency"
                                   (default: "raw_interactions")
                
                Weights (should sum to 1.0 for interpretability):
                - w_interactions: Weight for interactions (default: 0.7)
                - w_ddG: Weight for ddG (default: 0.2)
                - w_rmsd: Weight for RMSD (default: 0.1)
                
                Normalization bounds for interactions:
                - max_interactions: Expected max interactions for normalization (default: 20)
                
                Normalization bounds for ligand efficiency (LE = -ΔΔG / N_HA):
                - LE_good: LE value that gives 1.0 (default: 2.0, ~90th percentile)
                - LE_bad: LE value that gives 0.0 (default: -10.0)
                Note: LE can be negative (81% of values are negative in typical data)
                
                Normalization bounds for interaction efficiency:
                - max_interaction_efficiency: Expected max for normalization (default: 0.5)
                
                Normalization bounds for ddG:
                - ddG_good: ddG value that gives 1.0 (default: -50)
                - ddG_bad: ddG value that gives 0.0 (default: 500)
                
                Normalization bounds for RMSD:
                - rmsd_good: RMSD value that gives 1.0 (default: 0.5)
                - rmsd_bad: RMSD value that gives 0.0 (default: 5.0)
        """
        if hippo is None:
            raise ImportError("HIPPO library is required for WeightedSumEvaluator")
        
        self.num_evaluations = 0
        self._last_n_interactions = None  # Store last n_interactions for CSV output
        
        # Interaction mode
        self.interaction_mode = input_dict.get('interaction_mode', 'raw_interactions')
        valid_modes = ['raw_interactions', 'ligand_efficiency', 'interaction_efficiency']
        if self.interaction_mode not in valid_modes:
            raise ValueError(f"interaction_mode must be one of {valid_modes}, got '{self.interaction_mode}'")
        
        # Weights
        self.w_interactions = input_dict.get('w_interactions', 0.7)
        self.w_ddG = input_dict.get('w_ddG', 0.2)
        self.w_rmsd = input_dict.get('w_rmsd', 0.1)
        
        # Normalization bounds for raw interactions
        self.max_interactions = input_dict.get('max_interactions', 20.0)
        
        # Normalization bounds for ligand efficiency (LE = -ΔΔG / N_HA)
        # LE can be negative! Use threshold-based normalization like ddG
        self.LE_good = input_dict.get('LE_good', 2.0)  # ~90th percentile
        self.LE_bad = input_dict.get('LE_bad', -10.0)
        
        # Normalization bounds for interaction efficiency
        self.max_interaction_efficiency = input_dict.get('max_interaction_efficiency', 0.5)
        
        # Normalization bounds for ddG
        self.ddG_good = input_dict.get('ddG_good', -50.0)
        self.ddG_bad = input_dict.get('ddG_bad', 500.0)
        
        # Normalization bounds for RMSD
        self.rmsd_good = input_dict.get('rmsd_good', 1.0)
        self.rmsd_bad = input_dict.get('rmsd_bad', 10.0)
        
        logger.info(f"WeightedSumEvaluator configuration:")
        logger.info(f"  Interaction mode: {self.interaction_mode}")
        logger.info(f"  Weights: interactions={self.w_interactions}, ddG={self.w_ddG}, RMSD={self.w_rmsd}")
        if self.interaction_mode == 'raw_interactions':
            logger.info(f"  Interactions normalization: max={self.max_interactions}")
        elif self.interaction_mode == 'ligand_efficiency':
            logger.info(f"  LE normalization: good={self.LE_good}, bad={self.LE_bad}")
        elif self.interaction_mode == 'interaction_efficiency':
            logger.info(f"  Interaction efficiency normalization: max={self.max_interaction_efficiency}")
        logger.info(f"  ddG normalization: good={self.ddG_good}, bad={self.ddG_bad}")
        logger.info(f"  RMSD normalization: good={self.rmsd_good}, bad={self.rmsd_bad}")
        
        # Log example normalized values
        self._log_normalization_examples()
        
        # Initialize the underlying UniqueInteractionsEvaluator
        self._interactions_evaluator = UniqueInteractionsEvaluator(input_dict)
    
    def _log_normalization_examples(self):
        """Log example normalized values to help users understand the effect."""
        logger.info(f"  Example normalized values:")
        
        if self.interaction_mode == 'raw_interactions':
            test_interactions = [5, 10, 15, 20, 25]
            logger.info(f"    Interactions -> normalized:")
            for n in test_interactions:
                norm = self._normalize_interactions(n)
                logger.info(f"      {n} -> {norm:.3f}")
        elif self.interaction_mode == 'ligand_efficiency':
            test_LE = [-20, -10, -5, 0, 1, 2, 5]
            logger.info(f"    LE -> normalized:")
            for le in test_LE:
                norm = self._normalize_LE(le)
                logger.info(f"      {le} -> {norm:.3f}")
        elif self.interaction_mode == 'interaction_efficiency':
            test_ie = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
            logger.info(f"    Interaction efficiency -> normalized:")
            for ie in test_ie:
                norm = self._normalize_interaction_efficiency(ie)
                logger.info(f"      {ie:.2f} -> {norm:.3f}")
        
        test_ddG = [-100, -50, 0, 100, 300, 500]
        logger.info(f"    ddG -> normalized:")
        for ddG in test_ddG:
            norm = self._normalize_ddG(ddG)
            logger.info(f"      {ddG} -> {norm:.3f}")
        
        test_rmsd = [0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0]
        logger.info(f"    RMSD -> normalized:")
        for rmsd in test_rmsd:
            norm = self._normalize_rmsd(rmsd)
            logger.info(f"      {rmsd} -> {norm:.3f}")
    
    @property
    def counter(self) -> int:
        """Return the number of evaluations performed."""
        return self.num_evaluations
    
    @property
    def animal(self):
        """Proxy to underlying evaluator's HIPPO animal for pose cleanup."""
        return self._interactions_evaluator.animal
    
    def _normalize_interactions(self, n_interactions: float) -> float:
        """Normalize interaction count to [0, 1]."""
        if np.isnan(n_interactions):
            return 0.0
        # Cap at max_interactions, then normalize
        return min(n_interactions / self.max_interactions, 1.0)
    
    def _normalize_LE(self, LE: float) -> float:
        """
        Normalize ligand efficiency (LE = -ΔΔG / N_HA) to [0, 1].
        
        LE can be negative (81% of values are negative in typical data).
        Uses threshold-based linear interpolation like ddG:
        - LE >= LE_good -> 1.0
        - LE <= LE_bad -> 0.0
        - Linear interpolation in between
        """
        if LE is None or np.isnan(LE):
            return 0.0  # Missing LE gets worst score
        
        if LE >= self.LE_good:
            return 1.0
        if LE <= self.LE_bad:
            return 0.0
        
        # Linear interpolation
        return (LE - self.LE_bad) / (self.LE_good - self.LE_bad)
    
    def _normalize_interaction_efficiency(self, interaction_efficiency: float) -> float:
        """
        Normalize interaction efficiency (n_interactions / n_heavy_atoms) to [0, 1].
        
        Interaction efficiency is always positive.
        Uses simple division with cap at max_interaction_efficiency.
        """
        if interaction_efficiency is None or np.isnan(interaction_efficiency):
            return 0.0
        # Cap at max, then normalize
        return min(interaction_efficiency / self.max_interaction_efficiency, 1.0)
    
    def _normalize_ddG(self, ddG: float) -> float:
        """
        Normalize ddG to [0, 1] where:
        - ddG <= ddG_good -> 1.0
        - ddG >= ddG_bad -> 0.0
        - Linear interpolation in between
        """
        if np.isnan(ddG):
            return 0.0  # Missing ddG gets worst score
        
        if ddG <= self.ddG_good:
            return 1.0
        if ddG >= self.ddG_bad:
            return 0.0
        
        # Linear interpolation
        return (self.ddG_bad - ddG) / (self.ddG_bad - self.ddG_good)
    
    def _normalize_rmsd(self, rmsd: float) -> float:
        """
        Normalize RMSD to [0, 1] where:
        - rmsd <= rmsd_good -> 1.0
        - rmsd >= rmsd_bad -> 0.0
        - Linear interpolation in between
        """
        if np.isnan(rmsd):
            return 0.0  # Missing RMSD gets worst score
        
        if rmsd <= self.rmsd_good:
            return 1.0
        if rmsd >= self.rmsd_bad:
            return 0.0
        
        # Linear interpolation
        return (self.rmsd_bad - rmsd) / (self.rmsd_bad - self.rmsd_good)

    @staticmethod
    def _compute_interaction_efficiency_score(
        n_interactions,
        n_heavy_atoms,
        ddg,
        rmsd,
        *,
        w_interactions: float,
        w_ddg: float,
        w_rmsd: float,
        max_interaction_efficiency: float,
        ddg_good: float,
        ddg_bad: float,
        rmsd_good: float,
        rmsd_bad: float,
    ):
        n_interactions = np.asarray(n_interactions, dtype=float)
        n_heavy_atoms = np.asarray(n_heavy_atoms, dtype=float)
        ddg = np.asarray(ddg, dtype=float)
        rmsd = np.asarray(rmsd, dtype=float)

        with np.errstate(divide="ignore", invalid="ignore"):
            interaction_efficiency = n_interactions / n_heavy_atoms

        norm_i = np.clip(interaction_efficiency / max_interaction_efficiency, 0.0, 1.0)
        norm_d = np.clip((ddg_bad - ddg) / (ddg_bad - ddg_good), 0.0, 1.0)
        norm_r = np.clip((rmsd_bad - rmsd) / (rmsd_bad - rmsd_good), 0.0, 1.0)
        return w_interactions * norm_i + w_ddg * norm_d + w_rmsd * norm_r
    
    def evaluate(self, 
                 pose_path_or_pose: Union[str, Path, Any], 
                 smiles: Optional[str] = None, 
                 iteration: Optional[int] = None,
                 ddG: Optional[float] = None,
                 rmsd: Optional[float] = None,
                 n_interactions: Optional[float] = None,
                 LE: Optional[float] = None,
                 n_heavy_atoms: Optional[int] = None) -> float:
        """
        Evaluate a pose and return weighted sum score.
        
        score = w_int × norm_interactions + w_ddG × norm_ddG + w_rmsd × norm_rmsd
        
        The interaction term depends on interaction_mode:
        - "raw_interactions": norm_interactions = n_interactions / max_interactions
        - "ligand_efficiency": norm_LE using threshold-based interpolation
        - "interaction_efficiency": norm_ie = (n_interactions / n_heavy_atoms) / max_ie
        
        Args:
            pose_path_or_pose: Path to pose file (PDB/mol) or HIPPO Pose object
            smiles: SMILES string for the compound
            iteration: Iteration number
            ddG: Delta delta G value (from Fragmenstein placement)
            rmsd: RMSD value (from Fragmenstein placement)
            n_interactions: Pre-calculated interaction count (from Fragmenstein)
            LE: Ligand efficiency = -ΔΔG / N_HA (from Fragmenstein)
            n_heavy_atoms: Number of heavy atoms (from Fragmenstein)
            
        Returns:
            Weighted sum score in range [0, 1] (higher is better)
            Returns np.nan if evaluation fails
        """
        self.num_evaluations += 1
        
        try:
            # Get unique interactions count (may still be needed for interaction_efficiency mode)
            n_interactions = self._interactions_evaluator.evaluate(
                pose_path_or_pose, 
                smiles=smiles, 
                iteration=iteration,
                n_interactions=n_interactions,
                LE=LE,
                n_heavy_atoms=n_heavy_atoms
            )
            
            # Store for CSV output (avoids double evaluation)
            self._last_n_interactions = n_interactions
            
            # Calculate the interaction component based on mode
            if self.interaction_mode == 'raw_interactions':
                if np.isnan(n_interactions):
                    logger.debug(f"Could not evaluate interactions for pose")
                    return np.nan
                norm_int_component = self._normalize_interactions(n_interactions)
                int_description = f"int={n_interactions}"
                
            elif self.interaction_mode == 'ligand_efficiency':
                if LE is None or np.isnan(LE):
                    logger.debug(f"LE not available for pose (interaction_mode=ligand_efficiency)")
                    return np.nan
                norm_int_component = self._normalize_LE(LE)
                int_description = f"LE={LE:.4f}"
                
            elif self.interaction_mode == 'interaction_efficiency':
                if np.isnan(n_interactions) or n_heavy_atoms is None or n_heavy_atoms <= 0:
                    logger.debug(f"Cannot calculate interaction efficiency: n_interactions={n_interactions}, n_heavy_atoms={n_heavy_atoms}")
                    return np.nan
                interaction_efficiency = n_interactions / n_heavy_atoms
                # Keep IE mode score path shared with module-level helper.
                score = self._compute_interaction_efficiency_score(
                    n_interactions=n_interactions,
                    n_heavy_atoms=n_heavy_atoms,
                    ddg=ddG if ddG is not None else np.nan,
                    rmsd=rmsd if rmsd is not None else np.nan,
                    w_interactions=self.w_interactions,
                    w_ddg=self.w_ddG,
                    w_rmsd=self.w_rmsd,
                    max_interaction_efficiency=self.max_interaction_efficiency,
                    ddg_good=self.ddG_good,
                    ddg_bad=self.ddG_bad,
                    rmsd_good=self.rmsd_good,
                    rmsd_bad=self.rmsd_bad,
                )
                int_description = f"IE={interaction_efficiency:.4f} (int={n_interactions}/HA={n_heavy_atoms})"

            if self.interaction_mode != 'interaction_efficiency':
                # Normalize ddG and RMSD
                norm_ddG = self._normalize_ddG(ddG if ddG is not None else np.nan)
                norm_rmsd = self._normalize_rmsd(rmsd if rmsd is not None else np.nan)

                # Weighted sum
                score = (
                    self.w_interactions * norm_int_component +
                    self.w_ddG * norm_ddG +
                    self.w_rmsd * norm_rmsd
                )
            
            # Log first few evaluations at INFO level to help debug
            if self.num_evaluations <= 5:
                if self.interaction_mode == 'interaction_efficiency':
                    logger.info(
                        f"WeightedSum evaluation #{self.num_evaluations} [{self.interaction_mode}]: score={score:.4f} "
                        f"(shared helper; {int_description}, ddG={ddG if ddG is not None else 'N/A'}, RMSD={rmsd if rmsd is not None else 'N/A'})"
                    )
                else:
                    logger.info(
                        f"WeightedSum evaluation #{self.num_evaluations} [{self.interaction_mode}]: score={score:.4f} = "
                        f"{self.w_interactions}×{norm_int_component:.3f} ({int_description}) + "
                        f"{self.w_ddG}×{norm_ddG:.3f} (ddG={ddG if ddG is not None else 'N/A'}) + "
                        f"{self.w_rmsd}×{norm_rmsd:.3f} (RMSD={rmsd if rmsd is not None else 'N/A'})"
                    )
            else:
                if self.interaction_mode == 'interaction_efficiency':
                    logger.debug(
                        f"WeightedSum score [{self.interaction_mode}]: {score:.4f} "
                        f"(shared helper; {int_description}, ddG={ddG if ddG is not None else 'N/A'}, RMSD={rmsd if rmsd is not None else 'N/A'})"
                    )
                else:
                    logger.debug(
                        f"WeightedSum score [{self.interaction_mode}]: {score:.4f} = "
                        f"{self.w_interactions}×{norm_int_component:.3f} ({int_description}) + "
                        f"{self.w_ddG}×{norm_ddG:.3f} (ddG={ddG if ddG is not None else 'N/A'}) + "
                        f"{self.w_rmsd}×{norm_rmsd:.3f} (RMSD={rmsd if rmsd is not None else 'N/A'})"
                    )
            
            return float(score)
            
        except Exception as e:
            logger.warning(f"Error evaluating pose: {e}")
            return np.nan
    
    def clean_old_poses(self, 
                        max_poses_to_keep: Optional[int] = None,
                        keep_recent_runs: int = 1,
                        run_id_pattern: Optional[str] = None,
                        dry_run: bool = False) -> int:
        """Proxy to underlying evaluator's clean_old_poses method."""
        return self._interactions_evaluator.clean_old_poses(
            max_poses_to_keep=max_poses_to_keep,
            keep_recent_runs=keep_recent_runs,
            run_id_pattern=run_id_pattern,
            dry_run=dry_run
        )


class SoftThresholdEvaluator(Evaluator):
    """
    Evaluator that uses interactions as the primary score with soft threshold gates on ddG/RMSD.
    
    Design philosophy:
    - Interactions are the PRIMARY driver (not penalized, not normalized)
    - ddG and RMSD act as QUALITY GATES, not optimization targets
    - Full credit when ddG/RMSD are below thresholds
    - Gradual (sigmoid) penalty as values exceed thresholds
    
    Score = interaction_term × ddG_gate × rmsd_gate
    
    Supports three interaction modes via 'interaction_mode' parameter:
    - "raw_interactions" (default): Use n_interactions directly
    - "ligand_efficiency": Use LE (= -ΔΔG / N_HA) from Fragmenstein
      Note: LE can be negative, so scores can be negative too
    - "interaction_efficiency": Use n_interactions / n_heavy_atoms
    
    Where gates are:
    - 1.0 when value is well below threshold (full credit)
    - Smooth sigmoid transition around threshold
    - Approaches 0.0 for very bad values
    
    This prevents the optimizer from exploiting ddG outliers while still
    rewarding compounds that achieve good binding quality.
    """
    
    def __init__(self, input_dict: Dict[str, Any]):
        """
        Initialize the evaluator.
        
        Args:
            input_dict: Dictionary containing:
                - db_path: Path to HIPPO database (optional; see UniqueInteractionsEvaluator)
                - target_name: Name of the target (optional)
                - template_name: Template name for reference pose
                
                Interaction mode:
                - interaction_mode: "raw_interactions", "ligand_efficiency", or "interaction_efficiency"
                                   (default: "raw_interactions")
                
                ddG gate parameters:
                - ddG_threshold: Center of sigmoid transition (default: 100)
                                 Values below this get ~full credit
                - ddG_steepness: How sharp the transition is (default: 0.02)
                                 Smaller = more gradual, larger = sharper
                - ddG_floor: Minimum multiplier (default: 0.0)
                             Set > 0 to never fully zero out
                
                RMSD gate parameters:
                - rmsd_threshold: Center of sigmoid transition (default: 2.5)
                - rmsd_steepness: How sharp the transition is (default: 2.0)
                - rmsd_floor: Minimum multiplier (default: 0.0)
        """
        if hippo is None:
            raise ImportError("HIPPO library is required for SoftThresholdEvaluator")
        
        self.num_evaluations = 0
        self._last_n_interactions = None  # Store last n_interactions for CSV output
        
        # Interaction mode
        self.interaction_mode = input_dict.get('interaction_mode', 'raw_interactions')
        valid_modes = ['raw_interactions', 'ligand_efficiency', 'interaction_efficiency']
        if self.interaction_mode not in valid_modes:
            raise ValueError(f"interaction_mode must be one of {valid_modes}, got '{self.interaction_mode}'")
        
        # ddG gate parameters
        self.ddG_threshold = input_dict.get('ddG_threshold', 100.0)
        self.ddG_steepness = input_dict.get('ddG_steepness', 0.02)
        self.ddG_floor = input_dict.get('ddG_floor', 0.0)
        
        # RMSD gate parameters
        self.rmsd_threshold = input_dict.get('rmsd_threshold', 2.5)
        self.rmsd_steepness = input_dict.get('rmsd_steepness', 2.0)
        self.rmsd_floor = input_dict.get('rmsd_floor', 0.0)
        
        logger.info(f"SoftThresholdEvaluator configuration:")
        logger.info(f"  Interaction mode: {self.interaction_mode}")
        if self.interaction_mode == 'ligand_efficiency':
            logger.info(f"    Note: LE can be negative, so scores can be negative (higher is still better)")
        elif self.interaction_mode == 'interaction_efficiency':
            logger.info(f"    Using n_interactions / n_heavy_atoms")
        logger.info(f"  ddG gate: threshold={self.ddG_threshold}, steepness={self.ddG_steepness}, floor={self.ddG_floor}")
        logger.info(f"  RMSD gate: threshold={self.rmsd_threshold}, steepness={self.rmsd_steepness}, floor={self.rmsd_floor}")
        
        # Log example gate values
        self._log_gate_examples()
        
        # Initialize the underlying UniqueInteractionsEvaluator
        self._interactions_evaluator = UniqueInteractionsEvaluator(input_dict)
    
    def _log_gate_examples(self):
        """Log example gate values to help users understand the effect."""
        logger.info(f"  Example gate values:")
        
        test_ddG = [-100, -50, 0, 50, 100, 200, 300, 500]
        logger.info(f"    ddG -> gate multiplier:")
        for ddG in test_ddG:
            gate = self._calculate_ddG_gate(ddG)
            logger.info(f"      {ddG:>6} -> {gate:.4f}")
        
        test_rmsd = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
        logger.info(f"    RMSD -> gate multiplier:")
        for rmsd in test_rmsd:
            gate = self._calculate_rmsd_gate(rmsd)
            logger.info(f"      {rmsd:.1f} -> {gate:.4f}")
    
    @property
    def counter(self) -> int:
        """Return the number of evaluations performed."""
        return self.num_evaluations
    
    @property
    def animal(self):
        """Proxy to underlying evaluator's HIPPO animal for pose cleanup."""
        return self._interactions_evaluator.animal
    
    def _calculate_ddG_gate(self, ddG: float) -> float:
        """
        Calculate the ddG gate multiplier using a sigmoid function.
        
        The sigmoid is designed so that:
        - Values well below threshold get ~1.0 (full credit)
        - Values at threshold get ~0.5
        - Values well above threshold approach floor (near 0)
        
        Args:
            ddG: Delta delta G value
            
        Returns:
            Gate multiplier in range [floor, 1.0]
        """
        if np.isnan(ddG):
            return self.ddG_floor  # Missing ddG gets worst multiplier
        
        # Sigmoid: 1 / (1 + exp(steepness * (ddG - threshold)))
        exponent = self.ddG_steepness * (ddG - self.ddG_threshold)
        # Clip to avoid overflow
        exponent = np.clip(exponent, -50, 50)
        sigmoid = 1.0 / (1.0 + np.exp(exponent))
        
        # Scale to [floor, 1.0]
        return self.ddG_floor + (1.0 - self.ddG_floor) * sigmoid
    
    def _calculate_rmsd_gate(self, rmsd: float) -> float:
        """
        Calculate the RMSD gate multiplier using a sigmoid function.
        
        Args:
            rmsd: RMSD value
            
        Returns:
            Gate multiplier in range [floor, 1.0]
        """
        if np.isnan(rmsd):
            return self.rmsd_floor  # Missing RMSD gets worst multiplier
        
        # Sigmoid: 1 / (1 + exp(steepness * (rmsd - threshold)))
        exponent = self.rmsd_steepness * (rmsd - self.rmsd_threshold)
        # Clip to avoid overflow
        exponent = np.clip(exponent, -50, 50)
        sigmoid = 1.0 / (1.0 + np.exp(exponent))
        
        # Scale to [floor, 1.0]
        return self.rmsd_floor + (1.0 - self.rmsd_floor) * sigmoid

    @staticmethod
    def _compute_interaction_efficiency_score(
        n_interactions,
        n_heavy_atoms,
        ddg,
        rmsd,
        *,
        ddg_threshold: float,
        ddg_steepness: float,
        ddg_floor: float,
        rmsd_threshold: float,
        rmsd_steepness: float,
        rmsd_floor: float,
    ):
        n_interactions = np.asarray(n_interactions, dtype=float)
        n_heavy_atoms = np.asarray(n_heavy_atoms, dtype=float)
        ddg = np.asarray(ddg, dtype=float)
        rmsd = np.asarray(rmsd, dtype=float)

        with np.errstate(divide="ignore", invalid="ignore"):
            interaction_efficiency = n_interactions / n_heavy_atoms

        ddg_exp = np.clip(ddg_steepness * (ddg - ddg_threshold), -50, 50)
        rmsd_exp = np.clip(rmsd_steepness * (rmsd - rmsd_threshold), -50, 50)
        ddg_sigmoid = 1.0 / (1.0 + np.exp(ddg_exp))
        rmsd_sigmoid = 1.0 / (1.0 + np.exp(rmsd_exp))

        ddg_gate = ddg_floor + (1.0 - ddg_floor) * ddg_sigmoid
        rmsd_gate = rmsd_floor + (1.0 - rmsd_floor) * rmsd_sigmoid
        return interaction_efficiency * ddg_gate * rmsd_gate
    
    def evaluate(self, 
                 pose_path_or_pose: Union[str, Path, Any], 
                 smiles: Optional[str] = None, 
                 iteration: Optional[int] = None,
                 ddG: Optional[float] = None,
                 rmsd: Optional[float] = None,
                 n_interactions: Optional[float] = None,
                 LE: Optional[float] = None,
                 n_heavy_atoms: Optional[int] = None) -> float:
        """
        Evaluate a pose with soft threshold gating.
        
        score = interaction_term × ddG_gate × rmsd_gate
        
        The interaction_term depends on interaction_mode:
        - "raw_interactions": n_interactions
        - "ligand_efficiency": LE (can be negative, so score can be negative)
        - "interaction_efficiency": n_interactions / n_heavy_atoms
        
        Args:
            pose_path_or_pose: Path to pose file (PDB/mol) or HIPPO Pose object
            smiles: SMILES string for the compound
            iteration: Iteration number
            ddG: Delta delta G value (from Fragmenstein placement)
            rmsd: RMSD value (from Fragmenstein placement)
            n_interactions: Pre-calculated interaction count (from Fragmenstein)
            LE: Ligand efficiency = -ΔΔG / N_HA (from Fragmenstein)
            n_heavy_atoms: Number of heavy atoms (from Fragmenstein)
            
        Returns:
            Gated interaction score (higher is better)
            Returns np.nan if evaluation fails
        """
        self.num_evaluations += 1
        
        try:
            # Get unique interactions count (may still be needed for interaction_efficiency mode)
            n_interactions = self._interactions_evaluator.evaluate(
                pose_path_or_pose, 
                smiles=smiles, 
                iteration=iteration,
                n_interactions=n_interactions,
                LE=LE,
                n_heavy_atoms=n_heavy_atoms
            )
            
            # Store for CSV output (avoids double evaluation)
            self._last_n_interactions = n_interactions
            
            # Calculate the interaction term based on mode
            if self.interaction_mode == 'raw_interactions':
                if np.isnan(n_interactions):
                    logger.debug(f"Could not evaluate interactions for pose")
                    return np.nan
                interaction_term = n_interactions
                int_description = f"{n_interactions} interactions"
                
            elif self.interaction_mode == 'ligand_efficiency':
                if LE is None or np.isnan(LE):
                    logger.debug(f"LE not available for pose (interaction_mode=ligand_efficiency)")
                    return np.nan
                interaction_term = LE
                int_description = f"LE={LE:.4f}"
                
            elif self.interaction_mode == 'interaction_efficiency':
                if np.isnan(n_interactions) or n_heavy_atoms is None or n_heavy_atoms <= 0:
                    logger.debug(f"Cannot calculate interaction efficiency: n_interactions={n_interactions}, n_heavy_atoms={n_heavy_atoms}")
                    return np.nan
                interaction_term = n_interactions / n_heavy_atoms
                int_description = f"IE={interaction_term:.4f} (int={n_interactions}/HA={n_heavy_atoms})"

            if self.interaction_mode == 'interaction_efficiency':
                # Keep IE mode score path shared with module-level helper.
                score = self._compute_interaction_efficiency_score(
                    n_interactions=n_interactions,
                    n_heavy_atoms=n_heavy_atoms,
                    ddg=ddG if ddG is not None else np.nan,
                    rmsd=rmsd if rmsd is not None else np.nan,
                    ddg_threshold=self.ddG_threshold,
                    ddg_steepness=self.ddG_steepness,
                    ddg_floor=self.ddG_floor,
                    rmsd_threshold=self.rmsd_threshold,
                    rmsd_steepness=self.rmsd_steepness,
                    rmsd_floor=self.rmsd_floor,
                )
            else:
                # Calculate gate multipliers
                ddG_gate = self._calculate_ddG_gate(ddG if ddG is not None else np.nan)
                rmsd_gate = self._calculate_rmsd_gate(rmsd if rmsd is not None else np.nan)

                # Gated score
                score = interaction_term * ddG_gate * rmsd_gate
            
            # Log first few evaluations at INFO level to help debug
            if self.num_evaluations <= 5:
                if self.interaction_mode == 'interaction_efficiency':
                    logger.info(
                        f"SoftThreshold evaluation #{self.num_evaluations} [{self.interaction_mode}]: score={score:.4f} "
                        f"(shared helper; {int_description}, ddG={ddG if ddG is not None else 'N/A'}, RMSD={rmsd if rmsd is not None else 'N/A'})"
                    )
                else:
                    logger.info(
                        f"SoftThreshold evaluation #{self.num_evaluations} [{self.interaction_mode}]: score={score:.4f} = "
                        f"{int_description} × "
                        f"{ddG_gate:.4f} (ddG={ddG if ddG is not None else 'N/A'}) × "
                        f"{rmsd_gate:.4f} (RMSD={rmsd if rmsd is not None else 'N/A'})"
                    )
            else:
                if self.interaction_mode == 'interaction_efficiency':
                    logger.debug(
                        f"SoftThreshold score [{self.interaction_mode}]: {score:.4f} "
                        f"(shared helper; {int_description}, ddG={ddG if ddG is not None else 'N/A'}, RMSD={rmsd if rmsd is not None else 'N/A'})"
                    )
                else:
                    logger.debug(
                        f"SoftThreshold score [{self.interaction_mode}]: {score:.4f} = "
                        f"{int_description} × "
                        f"{ddG_gate:.4f} (ddG={ddG if ddG is not None else 'N/A'}) × "
                        f"{rmsd_gate:.4f} (RMSD={rmsd if rmsd is not None else 'N/A'})"
                    )
            
            return float(score)
            
        except Exception as e:
            logger.warning(f"Error evaluating pose: {e}")
            return np.nan
    
    def clean_old_poses(self, 
                        max_poses_to_keep: Optional[int] = None,
                        keep_recent_runs: int = 1,
                        run_id_pattern: Optional[str] = None,
                        dry_run: bool = False) -> int:
        """Proxy to underlying evaluator's clean_old_poses method."""
        return self._interactions_evaluator.clean_old_poses(
            max_poses_to_keep=max_poses_to_keep,
            keep_recent_runs=keep_recent_runs,
            run_id_pattern=run_id_pattern,
            dry_run=dry_run
        )


class PlacementEvaluator(Evaluator):
    """
    Scores reactant combinations by actually placing their products.

    Every other evaluator here consumes scores that already exist, which is why
    surrogate AL could only ever replay a precomputed table -- the one artefact
    the method exists to avoid needing. This evaluator closes that gap: given a
    scaffold, a template and a hits SDF it enumerates each reactant
    combination's products, places them with Fragmenstein, and scores the poses.

    It is a wrapper, not a scorer. Pose scoring is delegated to an inner
    evaluator named by `pose_evaluator_class_name`, because the pose-scoring
    evaluators take `evaluate(pose_path, smiles=..., ddG=..., rmsd=..., ...)`
    while the surrogate loop asks for a score per (r1, r2, series_id).

    Scoring happens in evaluate_batch: a batch of products is placed in one
    parallel Fragmenstein call. Scoring one product at a time works but forfeits
    the parallelism that makes the method affordable, so prefer the batch path.
    """

    lookup_only = False

    def __init__(self, input_dict: Dict[str, Any]):
        self.num_evaluations = 0
        self._batch_counter = 0
        self._fitter = None

        required = ("template_path", "hits_path", "scaffold", "reaction_smarts", "output_dir")
        missing = [k for k in required if not input_dict.get(k)]
        if missing:
            raise ValueError(
                f"PlacementEvaluator requires {', '.join(missing)}. It places molecules, "
                "so it needs a scaffold, a protein template and the hits to place against."
            )

        self.template_path = input_dict["template_path"]
        self.hits_path = input_dict["hits_path"]
        self.hits_names = list(input_dict.get("hits_names") or [])
        self.scaffold = input_dict["scaffold"]
        self.reaction_smarts = input_dict["reaction_smarts"]
        self.reaction_name = input_dict.get("reaction_name", "")
        self.output_dir = input_dict["output_dir"]
        self.route_uuid = input_dict.get("route_uuid", "")
        self.atom_diff_min = int(input_dict.get("atom_diff_min", 0))
        self.atom_diff_max = int(input_dict.get("atom_diff_max", 10))
        self.base_reactant_mols = input_dict.get("base_reactant_mols") or {}
        self.scaffold_placements = input_dict.get("scaffold_placements")

        self.n_cores = input_dict.get("n_cores")
        self.placement_chunk_size = input_dict.get("placement_chunk_size")
        self.evaluation_batch_size = int(input_dict.get("evaluation_batch_size", 200))
        self.expand_isomers = bool(input_dict.get("fragmenstein_expand_isomers", False))
        self.use_fragmenstein_interactions = bool(
            input_dict.get("fragmenstein_use_interactions", False)
        )
        self.use_pyrosetta = bool(input_dict.get("fragmenstein_use_pyrosetta", False))

        # How a pair's several products collapse to one score. "max" suits an
        # acquisition target the surrogate maximises; use "min" for a raw ddG.
        self.aggregate = input_dict.get("aggregate", "max")

        self.pose_evaluator = self._build_pose_evaluator(input_dict)

    def _build_pose_evaluator(self, input_dict: Dict[str, Any]):
        """Instantiate the inner evaluator that scores a placed pose."""
        class_name = input_dict.get("pose_evaluator_class_name")
        if not class_name:
            raise ValueError(
                "PlacementEvaluator requires pose_evaluator_class_name -- the evaluator "
                "that turns a placed pose into a score, for example CombinedScoreEvaluator."
            )
        if class_name == type(self).__name__:
            raise ValueError("pose_evaluator_class_name cannot be PlacementEvaluator itself.")
        evaluator_class = globals().get(class_name)
        if evaluator_class is None:
            raise ValueError(
                f"Unknown pose_evaluator_class_name {class_name!r}. It must name a class in "
                "syndirella.sampling_methods.evaluators."
            )
        return evaluator_class(input_dict.get("pose_evaluator_arg", {}))

    @property
    def fitter(self):
        """The SlipperFitter, built on first use and reused across batches."""
        if self._fitter is None:
            from syndirella.slipper.SlipperFitter import SlipperFitter

            fitter = SlipperFitter(
                template_path=self.template_path,
                hits_path=self.hits_path,
                hits_names=self.hits_names,
                output_dir=self.output_dir,
                route_uuid=self.route_uuid,
                scaffold_placements=self.scaffold_placements,
                skip_pose_filtering=True,  # sampling scores every pose; it does not filter
                expand_isomers=self.expand_isomers,
                use_fragmenstein_interactions=self.use_fragmenstein_interactions,
                use_pyrosetta=self.use_pyrosetta,
            )
            fitter.atom_diff_min = self.atom_diff_min
            fitter.atom_diff_max = self.atom_diff_max
            fitter.batch_num = 10000  # place every product in the batch
            if self.n_cores is not None:
                fitter.n_cores = self.n_cores
            if self.placement_chunk_size is not None:
                # Reuses SlipperFitter's chunked path, which already handles lab
                # re-initialisation, forced GC and per-chunk temp cleanup.
                fitter.placement_chunk_size = self.placement_chunk_size
            self._fitter = fitter
        return self._fitter

    def evaluate_batch(self, items: List[Tuple[str, str, str]]) -> List[float]:
        """Place and score a batch of (r1_smiles, r2_smiles, series_id) triples."""
        from syndirella.sampling_methods.placement import place_and_score_pairs

        if not items:
            return []

        tag = f"sampling-batch-{self._batch_counter}"
        self._batch_counter += 1

        results = place_and_score_pairs(
            [(r1, r2) for r1, r2, _ in items],
            reaction_smarts=self.reaction_smarts,
            scaffold=self.scaffold,
            output_dir=self.output_dir,
            route_uuid=self.route_uuid,
            atom_diff_min=self.atom_diff_min,
            atom_diff_max=self.atom_diff_max,
            reaction_name=self.reaction_name,
            base_reactant_mols=self.base_reactant_mols,
            fitter=self.fitter,
            pose_evaluator=self.pose_evaluator,
            evaluation_batch_size=self.evaluation_batch_size,
            aggregate=self.aggregate,
            tag=tag,
        )

        self.num_evaluations += len(items)
        # Pairs missing from the result failed to enumerate, place or score. NaN
        # says "no observation", which the surrogate loop already handles; zero
        # would be a claim that the compound scored badly.
        return [results.get(idx, float("nan")) for idx in range(len(items))]

    def evaluate(self, input_data=None, r1_smiles: str = None, r2_smiles: str = None,
                 series_id: str = None, **kwargs) -> float:
        """
        Score a single reactant combination.

        Present for interface compatibility. Placement parallelises across a
        batch, so a loop over this is far slower than one evaluate_batch call.
        """
        if r1_smiles is None or r2_smiles is None:
            raise ValueError("PlacementEvaluator.evaluate needs r1_smiles and r2_smiles.")
        return self.evaluate_batch([(r1_smiles, r2_smiles, series_id)])[0]

    @property
    def counter(self) -> int:
        return self.num_evaluations


class SucosEvaluator(Evaluator):
    """
    Score a placed pose by SuCOS against the hits: the paper's objective, minus
    the CNN_VS term.

    This is the default pose evaluator for a from-scratch run, because it needs
    nothing but RDKit -- no HIPPO database, no GNINA, no interaction
    fingerprinting. The manuscript's score is

        sucos_x_cnnvs = fragments_sucos_joint * CNN_VS

    so SuCOS alone is the fragment-overlap half of it, on the same [0, 1] scale.
    For the full product score, install GNINA and use SucosCnnVsEvaluator.

    By default the reference is the *joint* mol -- all hits combined into one
    composite -- which rewards a product that spans the fragments rather than
    one that sits on any single hit. That is what the paper used. Set
    `reference="mean"` to average SuCOS across the hits individually instead.
    """

    def __init__(self, input_dict: Dict[str, Any]):
        from syndirella.sampling_methods import sucos as sucos_mod

        self.num_evaluations = 0
        self._sucos = sucos_mod

        hits_path = input_dict.get("hits_path")
        if not hits_path:
            raise ValueError(
                "SucosEvaluator requires hits_path: SuCOS is scored against the "
                "fragment hits, so it needs the SDF they live in."
            )
        self.hits_path = hits_path
        self.hits_names = list(input_dict.get("hits_names") or [])
        self.reference_mode = str(input_dict.get("reference", "joint")).lower()
        if self.reference_mode not in ("joint", "mean"):
            raise ValueError(
                f"SucosEvaluator reference must be 'joint' or 'mean', got {self.reference_mode!r}."
            )

        self._hit_mols = self._sucos.load_hits(hits_path, self.hits_names or None)
        logger.info(
            "SucosEvaluator scoring against %d hit(s) from %s (reference=%s).",
            len(self._hit_mols), os.path.basename(str(hits_path)), self.reference_mode,
        )

        if self.reference_mode == "joint":
            joint = self._sucos.build_joint_mol(self._hit_mols)
            if joint is None:
                raise ValueError(
                    "Could not build a composite reference mol from the hits; "
                    "try reference='mean'."
                )
            self._references = [joint]
        else:
            self._references = list(self._hit_mols)

        # Reference features are the same for every product in a run, and
        # recomputing them per pose dominates the cost otherwise.
        self._reference_feats = [
            self._sucos.get_mol_feats(ref) for ref in self._references
        ]

    @property
    def counter(self) -> int:
        """Return the number of evaluations performed."""
        return self.num_evaluations

    def evaluate(self, pose_path_or_pose, smiles: Optional[str] = None, **kwargs) -> float:
        """
        SuCOS of one placed pose, in [0, 1], or NaN if the pose cannot be read.

        Extra keyword arguments (ddG, rmsd, LE, n_interactions, ...) are
        accepted and ignored: SuCOS reads the geometry alone, which is what lets
        it run without a database or a scoring model.
        """
        self.num_evaluations += 1

        mol = self._sucos.load_pose(pose_path_or_pose)
        if mol is None:
            logger.debug("SucosEvaluator could not read pose: %s", pose_path_or_pose)
            return float("nan")

        scores = []
        for ref, ref_feats in zip(self._references, self._reference_feats):
            try:
                sucos_score, _, _ = self._sucos.get_sucos_score(
                    ref, mol, _ref_feats=ref_feats
                )
            except Exception as exc:
                logger.debug("SuCOS failed on %s: %s", pose_path_or_pose, exc)
                continue
            scores.append(sucos_score)

        if not scores:
            return float("nan")
        return float(np.mean(scores))


class SucosCnnVsEvaluator(SucosEvaluator):
    """
    The manuscript's score: SuCOS against the hits times GNINA's CNN_VS.

        sucos_x_cnnvs = fragments_sucos_joint * CNN_VS

    **GNINA is a separate install and is not a dependency of Syndirella.**
    Constructing this evaluator fails with installation instructions when GNINA
    cannot be found, rather than quietly scoring something else -- the CNN_VS
    term is half the objective, and a run that silently dropped it would not be
    the paper's method.

    Poses are rescored a batch at a time via `prepare_batch`, because GNINA's
    model load dominates the per-pose cost. A pose that was not in a prepared
    batch is rescored on its own, which works but is slow.

    Unlike `SucosEvaluator`, this evaluator accepts only a **path** to a pose.
    GNINA reads poses from disk, so an in-memory molecule cannot carry the
    CNN_VS half of the score; `evaluate` raises rather than returning SuCOS
    alone or NaN for every pose.
    """

    def __init__(self, input_dict: Dict[str, Any]):
        super().__init__(input_dict)
        from syndirella.sampling_methods import gnina as gnina_mod

        self._gnina = gnina_mod

        receptor_path = input_dict.get("receptor_path") or input_dict.get("template_path")
        if not receptor_path:
            raise ValueError(
                "SucosCnnVsEvaluator requires template_path (or receptor_path): "
                "GNINA rescores a pose against the protein."
            )
        self.receptor_path = receptor_path

        self.gnina_path = gnina_mod.find_gnina(input_dict.get("gnina_path"))
        if self.gnina_path is None:
            raise FileNotFoundError(gnina_mod.INSTALL_MESSAGE)

        self.cnn = str(input_dict.get("cnn", "fast"))
        self.cnn_scoring = str(input_dict.get("cnn_scoring", "rescore"))
        self.gnina_seed = int(input_dict.get("gnina_seed", 42))
        self.gnina_cpu_cores = int(input_dict.get("gnina_cpu_cores", 1))
        self.gnina_no_gpu = bool(input_dict.get("gnina_no_gpu", False))
        self.gnina_timeout = input_dict.get("gnina_timeout")

        self._cnn_vs_cache: Dict[str, float] = {}

        logger.info(
            "SucosCnnVsEvaluator will rescore poses with GNINA at %s (--cnn %s), "
            "scoring SuCOS x CNN_VS -- the manuscript's objective.",
            self.gnina_path, self.cnn,
        )

    def prepare_batch(self, pose_paths) -> None:
        """Rescore a whole batch of poses with one GNINA call, filling the cache."""
        pending = [
            str(p) for p in pose_paths
            if p is not None and str(p) not in self._cnn_vs_cache
        ]
        if not pending:
            return
        try:
            self._cnn_vs_cache.update(
                self._gnina.score_cnn_vs(
                    pending,
                    self.receptor_path,
                    gnina_path=self.gnina_path,
                    cnn=self.cnn,
                    cnn_scoring=self.cnn_scoring,
                    seed=self.gnina_seed,
                    cpu_cores=self.gnina_cpu_cores,
                    no_gpu=self.gnina_no_gpu,
                    timeout=self.gnina_timeout,
                )
            )
        except Exception as exc:
            logger.warning("GNINA rescoring failed for a batch of %d poses: %s", len(pending), exc)

    def evaluate(self, pose_path_or_pose, smiles: Optional[str] = None, **kwargs) -> float:
        """
        SuCOS x CNN_VS for one pose, or NaN if either term is unavailable.

        NaN rather than a SuCOS-only score: dropping the CNN_VS term for some
        poses and not others would mix two objectives in one run, and the
        samplers treat NaN as "no evidence" rather than "bad compound".
        """
        if not isinstance(pose_path_or_pose, (str, os.PathLike)):
            raise TypeError(
                "SucosCnnVsEvaluator scores a pose file, not an in-memory molecule "
                f"(got {type(pose_path_or_pose).__name__}). GNINA reads poses from "
                "disk: str() of a molecule is a repr holding a memory address, which "
                "GNINA cannot read and which is not even stable as a cache key, so "
                "every pose would score NaN while the run still exited 0. "
                "SucosEvaluator accepts a molecule or a path; this subclass needs a "
                "path. Write the pose out first, or score with SucosEvaluator."
            )

        sucos_score = super().evaluate(pose_path_or_pose, smiles=smiles, **kwargs)
        if np.isnan(sucos_score):
            return float("nan")

        key = str(pose_path_or_pose)
        if key not in self._cnn_vs_cache:
            self.prepare_batch([key])
        cnn_vs = self._cnn_vs_cache.get(key)
        if cnn_vs is None:
            logger.debug("No CNN_VS for pose %s; scoring it as NaN.", key)
            return float("nan")

        return float(sucos_score * cnn_vs)


# Evaluators whose scoring depends on which series a product belongs to. A
# paired run (training_mode across_series or multitask) scores several series
# through one evaluator object, so these need per-series construction or they
# would score every series against the first one's scaffold.
SERIES_SPECIFIC_EVALUATORS = ("PlacementEvaluator",)


class PerSeriesEvaluator:
    """
    Route scoring to one evaluator per series.

    PlacementEvaluator holds a scaffold, a reaction and a protein template, and
    its evaluate_batch used to drop the series_id it was handed. That is fine
    for an independent run, where each series gets its own evaluator, but a
    paired run scores every series through a single object: series B's reagent
    pairs would have been placed against series A's scaffold under A's reaction.
    Nothing would have raised -- the pairs would simply have failed to form a
    product and come back NaN, or worse, formed the wrong one.

    Built by load_evaluator when evaluator_arg carries `series_overrides`.
    """

    def __init__(self, evaluators_by_series: Dict[str, Any]):
        if not evaluators_by_series:
            raise ValueError(
                "PerSeriesEvaluator needs at least one series' evaluator."
            )
        self._by_series: Dict[str, Any] = dict(evaluators_by_series)

    @property
    def counter(self) -> int:
        total = 0
        for ev in self._by_series.values():
            value = getattr(ev, "counter", None)
            if value is None:
                value = getattr(ev, "num_evaluations", 0)
            total += int(value or 0)
        return total

    @property
    def series_ids(self) -> List[str]:
        return sorted(self._by_series)

    def evaluator_for(self, series_id: Optional[str]):
        if series_id not in self._by_series:
            raise KeyError(
                f"No evaluator configured for series {series_id!r}. Configured: "
                f"{self.series_ids}. Every series in a paired run needs its own "
                f"entry under evaluator_arg.series_overrides, because the "
                f"scaffold, reaction and template differ between series."
            )
        return self._by_series[series_id]

    def evaluate(self, input_data=None, r1_smiles: str = None, r2_smiles: str = None,
                 series_id: str = None, **kwargs) -> float:
        return self.evaluator_for(series_id).evaluate(
            input_data, r1_smiles=r1_smiles, r2_smiles=r2_smiles,
            series_id=series_id, **kwargs
        )

    def evaluate_batch(self, items: List[Tuple[str, str, str]]) -> List[float]:
        """
        Score (r1_smiles, r2_smiles, series_id) triples, each by its own series'
        evaluator, returning scores in the order given.

        Grouping by series keeps the batching that makes placement affordable:
        one placement call per series, not one per product.
        """
        if not items:
            return []

        by_series: Dict[str, List[int]] = {}
        for idx, (_, _, sid) in enumerate(items):
            by_series.setdefault(sid, []).append(idx)

        scores: List[float] = [float("nan")] * len(items)
        for sid, indices in by_series.items():
            evaluator = self.evaluator_for(sid)
            group = [items[i] for i in indices]
            group_scores = evaluator.evaluate_batch(group)
            if len(group_scores) != len(group):
                raise ValueError(
                    f"Evaluator for series {sid!r} returned {len(group_scores)} "
                    f"scores for {len(group)} products."
                )
            for i, score in zip(indices, group_scores):
                scores[i] = score
        return scores
