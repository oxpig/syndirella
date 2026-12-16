#!/usr/bin/env python3
"""
RWS Runner module for standalone RWS sampling.

This module provides functions to run RWS sampling independently from the main pipeline,
using a RWS config file and minimal Library/Reaction mocks.
"""

import logging
import os
import shutil
import time
import uuid
import copy
import json
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any

import pandas as pd
from rdkit import Chem

import syndirella.utils.fairy as fairy
from syndirella.route.Library import Library
from syndirella.route.Reaction import Reaction
from syndirella.route.SMARTSHandler import SMARTSHandler
from syndirella.constants import DatabaseSearchTool, DEFAULT_DATABASE_SEARCH_TOOL

logger = logging.getLogger(__name__)


def _parse_int(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(str(value).strip())
    except Exception:
        return None


def _parse_cpus() -> Optional[int]:
    cpus_per_task = _parse_int(os.environ.get("SLURM_CPUS_PER_TASK"))
    if cpus_per_task is not None:
        return cpus_per_task

    cpus_node = os.environ.get("SLURM_JOB_CPUS_PER_NODE")
    if cpus_node:
        # Examples: "8", "8(x1)", "16,16"
        first = str(cpus_node).split(",", 1)[0]
        digits = "".join(ch for ch in first if ch.isdigit())
        return _parse_int(digits)
    return None


def _parse_gpus() -> Optional[int]:
    raw = (
        os.environ.get("SLURM_GPUS")
        or os.environ.get("SLURM_GPUS_ON_NODE")
        or os.environ.get("SLURM_JOB_GPUS")
    )
    if not raw:
        return 0

    raw_s = str(raw).strip()
    as_int = _parse_int(raw_s)
    if as_int is not None:
        return as_int

    if "," in raw_s:
        return len([x for x in raw_s.split(",") if x.strip()])

    # Example forms: "gpu:1", "gpu:a100:2", "gres:gpu:4"
    parts = [p for p in raw_s.split(":") if p]
    if parts:
        trailing = _parse_int(parts[-1])
        if trailing is not None:
            return trailing

    return 0


def _hardware_stats() -> Dict[str, Any]:
    mem = (
        os.environ.get("SLURM_MEM_PER_NODE")
        or os.environ.get("SLURM_MEM_PER_CPU")
    )
    return {
        "n_cpus": _parse_cpus(),
        "mem": mem,
        "n_gpus": _parse_gpus(),
    }


def _load_rws_timing_metadata(output_dir: str) -> Dict[str, Any]:
    timing_path = os.path.join(output_dir, "rws_timing_metadata.json")
    if not os.path.isfile(timing_path):
        return {}
    try:
        with open(timing_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.warning("Could not load timing metadata %s: %s", timing_path, e)
        return {}


def _ensure_timestamp_column(df: pd.DataFrame) -> pd.DataFrame:
    if "timestamp" in df.columns:
        return df
    out = df.copy()
    if out.empty:
        out["timestamp"] = pd.Series(dtype="object")
    else:
        out["timestamp"] = datetime.now().isoformat()
    return out


# Reuse functions from ts_runner.py
def create_minimal_reaction(reaction_smarts: str,
                            scaffold_smiles: str,
                            reaction_name: str = "RWS_Reaction",
                            route_uuid: str = None,
                            base_reactant_mols: Optional[Dict[int, Chem.Mol]] = None) -> Reaction:
    """
    Create a Reaction object for RWS standalone mode.
    Reuses the same function from ts_runner.py.
    """
    from syndirella.sampling_methods.ts_rws.ts_runner import create_minimal_reaction as ts_create_reaction
    return ts_create_reaction(
        reaction_smarts=reaction_smarts,
        scaffold_smiles=scaffold_smiles,
        reaction_name=reaction_name,
        route_uuid=route_uuid,
        base_reactant_mols=base_reactant_mols
    )


def create_minimal_library(reagent_lists: List[List[str]],
                           reaction_smarts: str,
                           scaffold_smiles: str,
                           output_dir: str,
                           route_uuid: str,
                           atom_diff_min: int = 0,
                           atom_diff_max: int = 10,
                           reaction_name: str = "RWS_Reaction",
                           base_reactant_mols: Optional[Dict[int, Chem.Mol]] = None) -> Library:
    """
    Create a minimal Library object populated with reagents for RWS standalone mode.
    Reuses the same function from ts_runner.py.
    """
    from syndirella.sampling_methods.ts_rws.ts_runner import create_minimal_library as ts_create_library
    return ts_create_library(
        reagent_lists=reagent_lists,
        reaction_smarts=reaction_smarts,
        scaffold_smiles=scaffold_smiles,
        output_dir=output_dir,
        route_uuid=route_uuid,
        atom_diff_min=atom_diff_min,
        atom_diff_max=atom_diff_max,
        reaction_name=reaction_name,
        base_reactant_mols=base_reactant_mols
    )


def filter_reagents_for_rws(reagent_dataframes: Dict[int, pd.DataFrame],
                            base_reactant_mols: Dict[int, Chem.Mol],
                            reaction_name: str,
                            atom_diff_min: int,
                            output_dir: str) -> List[List[str]]:
    """
    Filter reagents for RWS sampling.
    Reuses the same function from ts_runner.py (filter_reagents_for_ts).
    
    Args:
        reagent_dataframes: Dict mapping reactant index to DataFrame
        base_reactant_mols: Dict mapping reactant index to base molecule
        reaction_name: Name of reaction
        atom_diff_min: Minimum atom difference
        output_dir: Output directory
        
    Returns:
        List of filtered reagent lists, one per reactant position
    """
    from syndirella.sampling_methods.ts_rws.ts_runner import filter_reagents_for_ts
    return filter_reagents_for_ts(
        reagent_dataframes=reagent_dataframes,
        base_reactant_mols=base_reactant_mols,
        reaction_name=reaction_name,
        atom_diff_min=atom_diff_min,
        output_dir=output_dir
    )


def run_rws_standalone(scaffold_smiles: str,
                      hits_names: Optional[List[str]],
                      template_path: Optional[str],
                      hits_path: Optional[str],
                      output_dir: str,
                      rws_config: Dict[str, Any],
                      input_csv_row: pd.Series = None,
                      resume: bool = False) -> None:
    """
    Run standalone RWS sampling.

    Args:
        scaffold_smiles: Scaffold SMILES string
        hits_names: List of hit names
        template_path: Path to template PDB file
        hits_path: Path to hits SDF file
        output_dir: Output directory
        rws_config: RWS configuration dictionary
        input_csv_row: Optional input CSV row for extracting base reactants
        resume: If True, do not clear output_dir and resume from checkpoint if present
    """
    from syndirella.utils import check_inputs
    from syndirella.sampling_methods.ts_rws.rws_main import run_rws_pipeline, _load_reagents_from_files
    from syndirella.sampling_methods.ts_rws.rws_sampling import load_checkpoint
    
    logger.info("=" * 60)
    logger.info("Running Standalone RWS Sampling")
    logger.info("=" * 60)

    series_list = rws_config.get("series")
    if (
        isinstance(series_list, list)
        and len(series_list) > 0
        and not bool(rws_config.get("_isolated_series_execution", False))
    ):
        logger.info(
            "Series-list RWS config detected with %d series. Running fully isolated per-series searches.",
            len(series_list),
        )
        os.makedirs(output_dir, exist_ok=True)

        base_results_filename = str(rws_config.get("results_filename", "rws_results.csv"))
        save_incremental_csv = bool(rws_config.get("save_incremental_csv", True))
        merged_frames: List[pd.DataFrame] = []
        per_series_outputs: Dict[str, Dict[str, str]] = {}
        run_start_time = time.monotonic()
        run_start_dt = datetime.now().isoformat()

        for idx, series_cfg in enumerate(series_list, start=1):
            sid = str(series_cfg.get("series_id", f"series_{idx:02d}"))
            reaction_smarts = series_cfg.get("reaction_smarts")
            reagent_file_list = series_cfg.get("reagent_file_list")
            if not reaction_smarts:
                raise ValueError(f"Series {sid} missing reaction_smarts")
            if not isinstance(reagent_file_list, list) or len(reagent_file_list) == 0:
                raise ValueError(f"Series {sid} missing reagent_file_list")

            # Per-series scaffold_smiles overrides the top-level value (useful for
            # multi-scaffold lookup-only runs where each series has its own scaffold).
            series_scaffold_smiles = series_cfg.get("scaffold_smiles", scaffold_smiles)

            child_config = copy.deepcopy(rws_config)
            child_config["_isolated_series_execution"] = True
            child_config["series"] = [series_cfg]
            child_config["reaction_smarts"] = reaction_smarts
            child_config["reagent_file_list"] = reagent_file_list
            child_config["reaction_name"] = series_cfg.get(
                "reaction_name", child_config.get("reaction_name", "RWS_Reaction")
            )

            stem, ext = os.path.splitext(base_results_filename)
            child_results_filename = f"{stem}_{sid}{ext}"
            child_config["results_filename"] = child_results_filename
            child_config["append_timestamp_to_filenames"] = False

            series_output_dir = os.path.join(output_dir, sid)
            logger.info("Running isolated RWS series %s (%d/%d)", sid, idx, len(series_list))
            series_start_time = time.monotonic()
            run_rws_standalone(
                scaffold_smiles=series_scaffold_smiles,
                hits_names=hits_names,
                template_path=template_path,
                hits_path=hits_path,
                output_dir=series_output_dir,
                rws_config=child_config,
                input_csv_row=input_csv_row,
                resume=resume,
            )
            series_wall_time = round(time.monotonic() - series_start_time, 2)

            child_results_path = os.path.join(series_output_dir, child_results_filename)
            child_log_path = os.path.join(series_output_dir, str(child_config.get("log_filename", "rws_logs.txt")))
            per_series_outputs[sid] = {
                "output_dir": series_output_dir,
                "results_csv": child_results_path,
                "log_file": child_log_path,
                "wall_time_seconds": series_wall_time,
            }

            if save_incremental_csv and os.path.exists(child_results_path):
                child_df = pd.read_csv(child_results_path)
                child_df = _ensure_timestamp_column(child_df)
                if "series_id" not in child_df.columns:
                    child_df["series_id"] = sid
                child_df["isolated_series_run"] = True
                # Normalize to columns expected by make_top1k_progress_figure.py
                if "r1" not in child_df.columns:
                    src = next(
                        (c for c in ("r1_smiles_key", "r1_smiles") if c in child_df.columns), None
                    )
                    if src:
                        child_df["r1"] = child_df[src]
                if "r2" not in child_df.columns:
                    src = next(
                        (c for c in ("r2_smiles_key", "r2_smiles") if c in child_df.columns), None
                    )
                    if src:
                        child_df["r2"] = child_df[src]
                if "step" not in child_df.columns and "iteration" in child_df.columns:
                    child_df["step"] = child_df["iteration"]
                if "phase" not in child_df.columns and "is_warmup" in child_df.columns:
                    child_df["phase"] = child_df["is_warmup"].map(
                        {True: "warmup", False: "search", 1: "warmup", 0: "search"}
                    )
                merged_frames.append(child_df)

        if save_incremental_csv:
            merged_results_path = os.path.join(output_dir, base_results_filename)
            merged_df = pd.concat(merged_frames, ignore_index=True) if merged_frames else pd.DataFrame()
            merged_df = _ensure_timestamp_column(merged_df)
            merged_df.to_csv(merged_results_path, index=False)
            logger.info("Saved merged isolated RWS results to %s", merged_results_path)
        else:
            merged_results_path = ""

        summary_path = os.path.join(output_dir, "run_summary.json")
        total_wall_time = round(time.monotonic() - run_start_time, 2)
        _iso_rws_batch_size = rws_config.get('rws_batch_size', None)
        _iso_batching_config = rws_config.get('batching', None)
        summary = {
            "sampling_method": "rws",
            "isolated_series_execution": True,
            "n_series": len(series_list),
            "save_incremental_csv": save_incremental_csv,
            "merged_results_csv": merged_results_path,
            "start_time": run_start_dt,
            "end_time": datetime.now().isoformat(),
            "wall_time_seconds": total_wall_time,
            "rws_batch_size": _iso_rws_batch_size,
            "batching": _iso_batching_config,
            **_hardware_stats(),
            "per_series": per_series_outputs,
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        logger.info("Wrote isolated RWS summary to %s", summary_path)
        return
    
    # Single-series execution path
    _single_series_start_time = time.monotonic()
    _single_series_start_dt = datetime.now().isoformat()

    # Extract configuration
    reagent_file_list = rws_config.get('reagent_file_list', [])
    reaction_smarts = rws_config.get('reaction_smarts')
    reaction_name = rws_config.get('reaction_name', 'RWS_Reaction')
    
    # RWS-specific parameters
    num_warmup_trials = rws_config.get('num_warmup_trials', 5)
    max_products_to_evaluate = rws_config.get('max_products_to_evaluate', 10000)
    nprocesses = rws_config.get('nprocesses', 1)
    min_cpds_per_core = rws_config.get('min_cpds_per_core', 50)
    scaling = rws_config.get('scaling', 1)
    stop = rws_config.get('stop', 6000)
    max_warmup_pairs = rws_config.get('max_warmup_pairs', None)  # For quick tests
    rws_batch_size = rws_config.get('rws_batch_size', None)  # Explicit budget-batch molecules per search iteration
    rws_batching_config = rws_config.get('batching', None)  # Optional strict batching schema
    # Cross-check rws_batch_size against batching schema when both are present
    if rws_batch_size is not None and rws_batching_config is not None:
        effective = rws_batching_config.get('effective_batch_size_molecules')
        if effective is not None and rws_batch_size != effective:
            raise ValueError(
                f"Strict batching mismatch: rws_batch_size={rws_batch_size} != "
                f"batching.effective_batch_size_molecules={effective}. "
                "Fix the config so these values agree."
            )
        effective_max = rws_batching_config.get('effective_max_products_to_evaluate')
        if effective_max is not None and max_products_to_evaluate != effective_max:
            raise ValueError(
                f"Strict batching mismatch: max_products_to_evaluate={max_products_to_evaluate} != "
                f"batching.effective_max_products_to_evaluate={effective_max}. "
                "Fix the config so these values agree."
            )
    
    # Optional parameters
    atom_diff_min = rws_config.get('atom_diff_min', 0)
    atom_diff_max = rws_config.get('atom_diff_max', 10)
    cleanup_old_poses = rws_config.get('cleanup_old_poses', False)
    cleanup_rws_batch = rws_config.get('cleanup_rws_batch', True)  # RWS-only: remove rws_batch dir after run to save space
    save_incremental_csv = rws_config.get('save_incremental_csv', True)  # If False, only .pkl.gz is written (no warmup/main CSVs)
    max_poses_to_keep = rws_config.get('max_poses_to_keep', None)
    keep_recent_runs = rws_config.get('keep_recent_runs', 1)
    n_cores = rws_config.get('n_cores', None)
    evaluator_class_name = rws_config.get('evaluator_class_name')
    evaluator_arg = rws_config.get('evaluator_arg', {})
    
    # Fragmenstein options
    expand_isomers = rws_config.get('fragmenstein_expand_isomers', False)
    use_fragmenstein_interactions = rws_config.get('fragmenstein_use_interactions', False)
    
    if not reaction_smarts:
        raise ValueError("RWS config must contain 'reaction_smarts'")
    
    if not reagent_file_list:
        raise ValueError("RWS config must contain 'reagent_file_list'")
    
    # Create output directory so filter_reagents_for_ts can write filtered_reagents.csv
    os.makedirs(output_dir, exist_ok=True)
    
    # Extract base reactants from input CSV
    base_reactant_mols = {}
    if input_csv_row is not None:
        # Read base reactants from input CSV columns (matching TS pattern)
        if 'reactant_step1' in input_csv_row and pd.notna(input_csv_row['reactant_step1']):
            r1_smiles = str(input_csv_row['reactant_step1']).strip()
            if r1_smiles:
                r1_mol = Chem.MolFromSmiles(r1_smiles)
                if r1_mol is not None:
                    base_reactant_mols[1] = r1_mol
                    logger.info(f"Loaded base reactant for r1 from input CSV: {r1_smiles}")
        
        if 'reactant2_step1' in input_csv_row and pd.notna(input_csv_row['reactant2_step1']):
            r2_smiles = str(input_csv_row['reactant2_step1']).strip()
            if r2_smiles:
                r2_mol = Chem.MolFromSmiles(r2_smiles)
                if r2_mol is not None:
                    base_reactant_mols[2] = r2_mol
                    logger.info(f"Loaded base reactant for r2 from input CSV: {r2_smiles}")
    
    if len(base_reactant_mols) == 0:
        logger.warning("No base reactants found in input CSV. Will attempt to extract from reagent files.")
    
    # Load reagents from files
    logger.info(f"Loading reagents from {len(reagent_file_list)} file(s)")
    result = _load_reagents_from_files(reagent_file_list, reaction_name)
    if result is None:
        raise ValueError("Failed to load reagents from reagent_file_list")
    
    reagent_dataframes, loaded_base_reactant_mols = result
    
    # Use loaded base_reactant_mols if not provided from CSV
    if not base_reactant_mols:
        base_reactant_mols = loaded_base_reactant_mols
    
    logger.info(f"Loaded reagent DataFrames for reactant indices: {sorted(reagent_dataframes.keys())}")
    for idx in sorted(reagent_dataframes.keys()):
        logger.info(f"  Reactant set r{idx}: {len(reagent_dataframes[idx])} reagents")
    
    # For lookup-only evaluators, atom-diff filtering is meaningless and requires a
    # base_reactant_mol that is never available in this code path.  Skip it entirely
    # and use all reagents as-is.
    _is_lookup_only = evaluator_class_name in ('DatabaseLookupEvaluator', 'DatabaseLookup')

    if _is_lookup_only:
        logger.info("Lookup-only evaluator — skipping atom-diff filtering; using all reagents.")
        reagent_lists = []
        for idx in sorted(reagent_dataframes.keys()):
            df = reagent_dataframes[idx]
            smiles_col = f"r{idx}_smiles"
            if smiles_col not in df.columns:
                # Fallback: try any column whose name ends with '_smiles'
                candidates = [c for c in df.columns if c.endswith("_smiles")]
                smiles_col = candidates[0] if candidates else None
            if smiles_col:
                smiles_list = df[smiles_col].dropna().astype(str).str.strip().tolist()
                reagent_lists.append(smiles_list)
            else:
                logger.warning(f"No SMILES column found for reactant {idx}; using empty list.")
                reagent_lists.append([])
    else:
        # Filter reagents
        logger.info("=" * 60)
        logger.info("Filtering reagents for RWS sampling")
        logger.info("=" * 60)

        reagent_lists = filter_reagents_for_rws(
            reagent_dataframes=reagent_dataframes,
            base_reactant_mols=base_reactant_mols,
            reaction_name=reaction_name,
            atom_diff_min=atom_diff_min,
            output_dir=output_dir
        )
    
    logger.info(f"Using {len(reagent_lists)} filtered reactant sets for RWS sampling")
    for i, reagent_list in enumerate(reagent_lists):
        logger.info(f"  Reactant set {i+1}: {len(reagent_list)} reagents")
    
    # Save filtered reagents
    filtered_reagents_path = os.path.join(output_dir, 'filtered_reagents.csv')
    filtered_data = []
    for i, reagent_list in enumerate(reagent_lists):
        for reagent_smiles in reagent_list:
            filtered_data.append({
                'reactant_index': i + 1,
                'smiles': reagent_smiles
            })
    if filtered_data:
        pd.DataFrame(filtered_data).to_csv(filtered_reagents_path, index=False)
        logger.info(f"Saved {len(filtered_data)} filtered reagents to {filtered_reagents_path}")
    
    # Create minimal library and reaction objects
    route_uuid = str(uuid.uuid4())
    dummy_library = create_minimal_library(
        reagent_lists=reagent_lists,
        reaction_smarts=reaction_smarts,
        scaffold_smiles=scaffold_smiles,
        output_dir=output_dir,
        route_uuid=route_uuid,
        atom_diff_min=atom_diff_min,
        atom_diff_max=atom_diff_max,
        reaction_name=reaction_name,
        base_reactant_mols=base_reactant_mols
    )
    
    # Clear output directory unless resuming (resume flag or checkpoint present)
    should_resume = resume or (os.path.isdir(output_dir) and load_checkpoint(output_dir) is not None)
    if os.path.exists(output_dir):
        if should_resume:
            logger.info(f"Resuming: keeping output directory {output_dir} and any checkpoint")
        else:
            logger.info(f"Clearing existing output directory: {output_dir}")
            try:
                shutil.rmtree(output_dir)
                os.makedirs(output_dir, exist_ok=True)
                logger.info(f"Cleared {output_dir}")
            except Exception as e:
                logger.warning(f"Could not clear output directory: {e}")
    else:
        os.makedirs(output_dir, exist_ok=True)
    
    # Extract template name from input CSV for reference pose lookup
    template_name = None
    if input_csv_row is not None and 'template' in input_csv_row:
        template_name = input_csv_row['template']
        logger.info(f"Template name from input CSV: {template_name}")
    
    # Add template_name to evaluator_arg if evaluator is being used
    if evaluator_class_name and evaluator_arg is not None and template_name:
        evaluator_arg = evaluator_arg.copy()  # Don't modify original
        evaluator_arg['template_name'] = template_name
        logger.info(f"Added template_name '{template_name}' to evaluator_arg")
    
    logger.info("=" * 60)
    logger.info(f"Starting RWS pipeline with max_products_to_evaluate={max_products_to_evaluate}")
    logger.info("=" * 60)
    
    # Generate filenames (timestamped by default unless config disables it)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    append_timestamp_to_filenames = bool(rws_config.get('append_timestamp_to_filenames', True))
    base_results_filename = rws_config.get('results_filename', 'rws_results.csv')
    base_log_filename = rws_config.get('log_filename', 'rws_logs.txt')

    if append_timestamp_to_filenames:
        # Add timestamp if not already present
        if timestamp not in base_results_filename:
            name, ext = os.path.splitext(base_results_filename)
            results_filename = f"{name}_{timestamp}{ext}"
        else:
            results_filename = base_results_filename

        if timestamp not in base_log_filename:
            name, ext = os.path.splitext(base_log_filename)
            log_filename = f"{name}_{timestamp}{ext}"
        else:
            log_filename = base_log_filename

        logger.info(f"Using timestamped filenames: {results_filename}, {log_filename}")
    else:
        results_filename = base_results_filename
        log_filename = base_log_filename
        logger.info(f"Using stable filenames (no timestamp): {results_filename}, {log_filename}")
    
    # Set up file handler for main logger to write to log file with immediate flushing
    log_path = os.path.join(output_dir, log_filename)
    
    # Create a custom handler that flushes after each emit
    class FlushingFileHandler(logging.FileHandler):
        def emit(self, record):
            super().emit(record)
            self.flush()
    
    file_handler = FlushingFileHandler(log_path, mode='a', encoding='utf-8')
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    file_handler.setLevel(logging.INFO)
    
    # Add handler to sampling_methods.ts_rws logger to capture all RWS-related logs
    root_logger = logging.getLogger('syndirella.sampling_methods.ts_rws')
    root_logger.addHandler(file_handler)
    root_logger.setLevel(logging.INFO)
    
    logger.info(f"Logging to file: {log_path}")
    
    # Run RWS pipeline
    results_df, combined_df = run_rws_pipeline(
        library=dummy_library,
        reaction_smarts=reaction_smarts,
        scaffold=scaffold_smiles,
        template_path=template_path,
        hits_path=hits_path,
        hits_names=hits_names,
        output_dir=output_dir,
        route_uuid=route_uuid,
        atom_diff_min=atom_diff_min,
        atom_diff_max=atom_diff_max,
        num_warmup=num_warmup_trials,
        scaffold_placements=None,
        score_metric='∆G_bound',  # Not used if evaluator provided
        score_function='min',  # Not used if evaluator provided
        evaluator_class_name=evaluator_class_name,
        evaluator_arg=evaluator_arg,
        reagent_file_list=reagent_file_list,
        reaction_name=reaction_name,
        base_reactant_mols=base_reactant_mols,
        scaling=scaling,
        max_products_to_evaluate=max_products_to_evaluate,
        min_cpds_per_core=min_cpds_per_core,
        stop=stop,
        nprocesses=nprocesses,
        filtered_reagent_lists=reagent_lists,
        results_filename=results_filename,
        cleanup_old_poses=cleanup_old_poses,
        max_poses_to_keep=max_poses_to_keep,
        keep_recent_runs=keep_recent_runs,
        n_cores=n_cores,
        max_warmup_pairs=max_warmup_pairs,
        expand_isomers=expand_isomers,
        use_fragmenstein_interactions=use_fragmenstein_interactions,
        ts_config_dict=rws_config,  # Pass full config so it can be used for option extraction
        seed=rws_config.get('seed'),  # Optional; different seeds for reproducible replicates
        save_incremental_csv=save_incremental_csv,
        resume_from_checkpoint=output_dir if should_resume else None,
        rws_batch_size=rws_batch_size,
        rws_batching_config=rws_batching_config,
    )
    
    # Final save - CSV only when save_incremental_csv is True (otherwise only .pkl.gz is written)
    if save_incremental_csv:
        results_path = os.path.join(output_dir, results_filename)
        if os.path.exists(results_path):
            # File was already written incrementally by rws.search() with all Fragmenstein data
            try:
                existing_df = pd.read_csv(results_path)
                had_timestamp = "timestamp" in existing_df.columns
                existing_df = _ensure_timestamp_column(existing_df)
                if not existing_df.empty:
                    if not had_timestamp:
                        existing_df.to_csv(results_path, index=False)
                        logger.info("Added missing timestamp column to %s", results_path)
                    logger.info(f"Results CSV already exists with {len(existing_df)} rows and {len(existing_df.columns)} columns. Not overwriting.")
                    logger.info(f"File contains all Fragmenstein data from incremental writes during search phase.")
                else:
                    # File exists but is empty, use results_df if available
                    if not results_df.empty:
                        _ensure_timestamp_column(results_df).to_csv(results_path, index=False)
                        logger.info(f"Overwrote empty results file with {len(results_df)} results")
                    else:
                        _ensure_timestamp_column(existing_df).to_csv(results_path, index=False)
                        logger.warning("Results file exists but is empty, and no results to save")
            except Exception as e:
                logger.warning(f"Error reading existing results file: {e}. Will overwrite with results_df.")
                if not results_df.empty:
                    _ensure_timestamp_column(results_df).to_csv(results_path, index=False)
                    logger.info(f"Saved {len(results_df)} results to {results_path}")
        elif not results_df.empty:
            # File doesn't exist, save results_df
            _ensure_timestamp_column(results_df).to_csv(results_path, index=False)
            logger.info(f"Saved {len(results_df)} results to {results_path}")
        else:
            logger.warning("No results to save")
    else:
        logger.info("Skipping CSV output (save_incremental_csv=False); combined results in .pkl.gz only")

    # Save combined warmup + search results as single .pkl.gz (with minimized_mol column, no path_to_mol)
    if combined_df is not None and not combined_df.empty and output_dir:
        pkl_basename = os.path.splitext(results_filename)[0] + ".pkl.gz"
        pkl_path = os.path.join(output_dir, pkl_basename)
        try:
            pkl_df = combined_df.drop(columns=["path_to_mol"], errors="ignore")
            pkl_df.to_pickle(pkl_path, compression="gzip")
            logger.info(f"Saved combined results (warmup + search, with mol column) to {pkl_path} ({len(pkl_df)} rows)")
        except Exception as e:
            logger.warning(f"Could not save combined results to {pkl_path}: {e}")

    # Remove checkpoint after successful completion so next run starts fresh
    if output_dir:
        checkpoint_path = os.path.join(output_dir, 'rws_checkpoint.pkl.gz')
        if os.path.isfile(checkpoint_path):
            try:
                os.remove(checkpoint_path)
                logger.info("Removed checkpoint after successful completion")
            except Exception as e:
                logger.warning(f"Could not remove checkpoint {checkpoint_path}: {e}")

    # RWS-only: optionally remove rws_batch directory to save space (never run for TS or vanilla)
    if cleanup_rws_batch and output_dir:
        rws_batch_dir = os.path.join(output_dir, 'rws_batch')
        if os.path.isdir(rws_batch_dir):
            try:
                shutil.rmtree(rws_batch_dir)
                logger.info(f"Removed rws_batch directory to save space: {rws_batch_dir}")
            except Exception as e:
                logger.warning(f"Could not remove rws_batch directory {rws_batch_dir}: {e}")

    logger.info("=" * 60)
    logger.info("RWS SEARCH COMPLETE - All results saved. Job finished successfully.")
    logger.info("=" * 60)
    logger.info("RWS standalone execution completed")

    # Write single-series run_summary.json
    _single_series_wall_time = round(time.monotonic() - _single_series_start_time, 2)
    _summary_path = os.path.join(output_dir, "run_summary.json")
    _n_evaluated = 0
    if results_df is not None and not results_df.empty:
        _n_evaluated = int(len(results_df))
    elif combined_df is not None and not combined_df.empty:
        _n_evaluated = int(len(combined_df))
    _single_summary = {
        "sampling_method": "rws",
        "isolated_series_execution": False,
        "start_time": _single_series_start_dt,
        "end_time": datetime.now().isoformat(),
        "wall_time_seconds": _single_series_wall_time,
        "max_products_to_evaluate": max_products_to_evaluate,
        "rws_batch_size": rws_batch_size,
        "batching": rws_batching_config,
        "n_evaluated": _n_evaluated,
        "results_csv": os.path.join(output_dir, results_filename) if save_incremental_csv else None,
        **_hardware_stats(),
    }

    _timing_metadata = _load_rws_timing_metadata(output_dir)
    _single_summary["warmup_start"] = _timing_metadata.get("warmup_start")
    _single_summary["warmup_end"] = _timing_metadata.get("warmup_end")
    _single_summary["batch_timings"] = _timing_metadata.get("batch_timings", {})

    with open(_summary_path, "w", encoding="utf-8") as _f:
        json.dump(_single_summary, _f, indent=2)
    logger.info("Wrote run_summary.json to %s", _summary_path)

