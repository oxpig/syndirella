#!/usr/bin/env python3
"""
Roulette Wheel Selection (RWS) main module.
"""

import logging
import os
import pandas as pd
from typing import Dict, List, Optional, Tuple
import numpy as np
from datetime import datetime
from rdkit import Chem

import syndirella.utils.fairy as fairy
from syndirella.sampling_methods.ts_rws.rws_reagent import Reagent
from syndirella.sampling_methods.ts_rws.rws_sampling import RWSSampler, load_checkpoint
from syndirella.sampling_methods.ts_rws.rws_utils import create_reagents_from_list

logger = logging.getLogger(__name__)


class RWSSelector:
    """
    Roulette Wheel Selection selector for reagent selection.
    """
    
    def __init__(self,
                 reaction_smarts: Optional[str] = None,
                 **kwargs):
        """
        Initialize RWS selector.
        
        Args:
            reaction_smarts: Optional SMARTS string for reaction
            **kwargs: Additional configuration options
        """
        self.reaction_smarts = reaction_smarts
        self.config = kwargs
    
    def select(self,
               analogues: List[str],
               max_selections: int,
               reference_smiles: Optional[str] = None) -> List[str]:
        """
        Select reagents using Roulette Wheel Selection.
        
        Args:
            analogues: List of SMILES strings
            max_selections: Maximum number to select
            reference_smiles: Optional reference SMILES
            
        Returns:
            Selected SMILES list
        """
        if max_selections >= len(analogues):
            return analogues
        
        # Simplified RWS implementation
        # In a full implementation, this would use fitness scores for selection
        # For now, return a weighted random sample (uses global seed if set by pipeline)
        # Equal weights for all analogues (can be improved with actual fitness scores)
        weights = np.ones(len(analogues)) / len(analogues)
        selected_indices = np.random.choice(
            len(analogues),
            size=min(max_selections, len(analogues)),
            replace=False,
            p=weights
        )
        
        return [analogues[i] for i in sorted(selected_indices)]


def run_rws_pipeline(library,
                     reaction_smarts: str,
                     scaffold: str,
                     template_path: str,
                     hits_path: str,
                     hits_names: list,
                     output_dir: str,
                     route_uuid: str,
                     atom_diff_min: int,
                     atom_diff_max: int,
                     num_warmup: int = 2,
                     scaffold_placements: Optional[Dict] = None,
                     score_metric: str = '∆G_bound',
                     score_function: str = 'min',
                     evaluator_class_name: Optional[str] = None,
                     evaluator_arg: Optional[Dict] = None,
                     reagent_file_list: Optional[List[str]] = None,
                     reaction_name: str = "RWS_Reaction",
                     base_reactant_mols: Optional[Dict[int, Chem.Mol]] = None,
                     scaling: int = 1,
                     max_products_to_evaluate: int = 10000,
                     min_cpds_per_core: int = 50,
                     stop: int = 6000,
                     nprocesses: int = 1,
                     filtered_reagent_lists: Optional[List[List[str]]] = None,
                     results_filename: Optional[str] = None,
                     max_reagents_per_set: Optional[int] = None,
                     cleanup_old_poses: bool = False,
                     max_poses_to_keep: Optional[int] = None,
                    keep_recent_runs: int = 1,
                    n_cores: Optional[int] = None,
                    max_warmup_pairs: Optional[int] = None,
                    expand_isomers: bool = False,
                    use_fragmenstein_interactions: bool = False,
                    ts_config_dict: Optional[Dict] = None,
                    seed: Optional[int] = None,
                    save_incremental_csv: bool = True,
                    resume_from_checkpoint: Optional[str] = None,
                    rws_batch_size: Optional[int] = None,
                    rws_batching_config: Optional[Dict] = None,
                    series_id: Optional[str] = None) -> pd.DataFrame:
    """
    Run RWS pipeline for iterative reagent selection and product evaluation.
    
    This implementation:
    1. Loads evaluator from config if provided
    2. Iteratively selects reagents using Roulette Wheel Selection
    3. Generates products
    4. Places products with Fragmenstein
    5. Evaluates products using the evaluator
    6. Updates RWS weights based on results
    7. Returns results DataFrame
    
    Args:
        library: Library object
        reaction_smarts: Reaction SMARTS
        scaffold: Scaffold SMILES
        template_path: Template PDB path
        hits_path: Hits SDF path
        hits_names: List of hit names
        output_dir: Output directory
        route_uuid: Route UUID
        atom_diff_min: Min atom difference
        atom_diff_max: Max atom difference
        num_warmup: Warmup iterations (number of warmup trials)
        scaffold_placements: Scaffold placements dict
        score_metric: Score metric to use (legacy, not used if evaluator provided)
        score_function: Score function to apply (legacy, not used if evaluator provided)
        evaluator_class_name: Name of evaluator class to use
        evaluator_arg: Arguments for evaluator initialization
        reagent_file_list: List of reagent file paths
        reaction_name: Reaction name
        base_reactant_mols: Base reactant molecules
        scaling: Scaling factor for scores
        max_products_to_evaluate: Maximum number of products to evaluate (stopping point)
        min_cpds_per_core: Minimum compounds per core per iteration
        stop: Stop criteria (number of resamples before stopping)
        nprocesses: Controls batch size (min_cpds_per_batch = nprocesses * min_cpds_per_core), NOT used for parallelization
        filtered_reagent_lists: Pre-filtered reagent lists
        results_filename: Filename for results CSV
        max_reagents_per_set: Maximum reagents per set (for testing)
        cleanup_old_poses: Enable periodic pose cleanup
        max_poses_to_keep: Maximum number of poses to keep
        keep_recent_runs: Number of recent runs to keep
        n_cores: Number of cores for Fragmenstein parallelization (separate from nprocesses)
        series_id: Series identifier passed through to the evaluator's lookup, for
            evaluators configured with series_id_column (e.g. DatabaseLookupEvaluator)

    Returns:
        Results DataFrame
    """
    if seed is not None:
        np.random.seed(seed)
        logger.info(f"Set random seed to {seed}")
    logger.info(f"Running RWS pipeline with max_products_to_evaluate={max_products_to_evaluate}")

    # Evaluators configured with series_id_column require series_id at lookup time;
    # default it from evaluator_arg when not passed explicitly.
    if series_id is None and evaluator_arg:
        series_id = evaluator_arg.get("series_id")

    # Load evaluator if provided
    evaluator = None
    if evaluator_class_name and evaluator_arg:
        try:
            import importlib
            module = importlib.import_module("syndirella.sampling_methods.evaluators")
            evaluator_class = getattr(module, evaluator_class_name)
            evaluator = evaluator_class(evaluator_arg)
            logger.info(f"Loaded evaluator: {evaluator_class_name}")
        except Exception as e:
            logger.error(f"Failed to load evaluator {evaluator_class_name}: {e}")
            logger.error("RWS pipeline will not run without evaluator")
            raise RuntimeError(
                f"Failed to initialize evaluator {evaluator_class_name}"
            ) from e

    if evaluator is None:
        logger.warning("No evaluator provided. RWS pipeline requires an evaluator.")
        return pd.DataFrame(), None
    
    # Use filtered reagent lists if provided, otherwise load from files
    reagent_lists = None
    if filtered_reagent_lists is not None:
        logger.info("Using pre-filtered reagent lists for RWS sampling")
        reagent_lists = filtered_reagent_lists
    else:
        # Load reagents from reagent_file_list if provided
        reagent_dataframes = None
        loaded_base_reactant_mols = {}
        if reagent_file_list and len(reagent_file_list) > 0:
            logger.info(f"Loading reagents from {len(reagent_file_list)} reagent file(s)")
            result = _load_reagents_from_files(reagent_file_list, reaction_name)
            if result is None:
                logger.warning("Failed to load reagents from reagent_file_list")
                reagent_dataframes = None
            else:
                reagent_dataframes, loaded_base_reactant_mols = result
                if reagent_dataframes is None or len(reagent_dataframes) == 0:
                    logger.warning("Failed to load reagents from reagent_file_list")
                    reagent_dataframes = None
                    loaded_base_reactant_mols = {}
        
        # Convert DataFrames to lists
        if reagent_dataframes is not None:
            reagent_lists = []
            for idx in sorted(reagent_dataframes.keys()):
                df = reagent_dataframes[idx]
                smiles_col = f"r{idx}_smiles"
                if smiles_col in df.columns:
                    reagent_lists.append(df[smiles_col].dropna().unique().tolist())
                else:
                    reagent_lists.append([])
            # Use loaded base_reactant_mols if base_reactant_mols not provided
            if base_reactant_mols is None or len(base_reactant_mols) == 0:
                base_reactant_mols = loaded_base_reactant_mols
        
        if reagent_lists is None:
            logger.error("No reagents loaded. Cannot run RWS pipeline.")
            return pd.DataFrame(), None

    logger.info(f"Loaded {len(reagent_lists)} reactant sets for RWS sampling")
    for i, reagents in enumerate(reagent_lists):
        logger.info(f"  Reactant set {i+1}: {len(reagents)} reagents")
    
    if len(reagent_lists) == 0:
        logger.error("No reagents loaded. Cannot run RWS pipeline.")
        return pd.DataFrame(), None

    # Randomly sample reagents if max_reagents_per_set is specified (for testing)
    if max_reagents_per_set is not None and max_reagents_per_set > 0:
        logger.info(f"Test mode: Randomly sampling up to {max_reagents_per_set} reagents per reactant set")
        for i, reagents in enumerate(reagent_lists):
            if len(reagents) > max_reagents_per_set:
                original_count = len(reagents)
                sampled_reagents = np.random.choice(reagents, size=max_reagents_per_set, replace=False).tolist()
                reagent_lists[i] = sampled_reagents
                logger.info(f"  Reactant set {i+1}: Randomly sampled {max_reagents_per_set} reagents from {original_count} total")
    
    # Use provided base_reactant_mols or empty dict
    if base_reactant_mols is None:
        base_reactant_mols = {}
    
    # Track results
    all_results = []
    
    # Set up results file path for incremental saving
    if results_filename is None:
        results_filename = 'rws_results.csv'
    results_path = os.path.join(output_dir, results_filename)
    
    def save_results_incrementally():
        """Save current results to CSV file."""
        try:
            if all_results:
                results_df = pd.DataFrame(all_results)
                results_df.to_csv(results_path, index=False)
                logger.debug(f"Incrementally saved {len(results_df)} results to {results_path}")
            else:
                empty_df = pd.DataFrame()
                empty_df.to_csv(results_path, index=False)
                logger.debug(f"Incrementally saved empty results to {results_path}")
        except Exception as e:
            logger.warning(f"Failed to save results incrementally: {e}")
    
    # Create SlipperFitter once (reused across iterations).
    # For lookup-only evaluators (e.g. DatabaseLookupEvaluator) Fragmenstein is
    # never invoked, so skip construction entirely.
    _is_lookup_only_evaluator = evaluator is not None and getattr(evaluator, 'lookup_only', False)
    fitter = None

    sampling_method = "roulette"
    cooling_schedule = "exponential"
    gamma_0 = 1.0
    gamma_min = 0.1
    gamma_decay = 0.97
    checkpoint_interval = 0
    save_reagent_stats_over_iterations = False
    reagent_stats_interval = 100
    if ts_config_dict:
        sampling_cfg = ts_config_dict.get('sampling', {}) if isinstance(ts_config_dict.get('sampling', {}), dict) else {}
        expand_isomers = ts_config_dict.get('fragmenstein_expand_isomers', expand_isomers)
        use_fragmenstein_interactions = ts_config_dict.get('fragmenstein_use_interactions', use_fragmenstein_interactions)
        sampling_method = sampling_cfg.get('method', ts_config_dict.get('sampling_method', 'roulette'))
        cooling_schedule = sampling_cfg.get('cooling_schedule', ts_config_dict.get('cooling_schedule', cooling_schedule))
        gamma_0 = float(sampling_cfg.get('gamma_0', ts_config_dict.get('gamma_0', gamma_0)))
        gamma_min = float(sampling_cfg.get('gamma_min', ts_config_dict.get('gamma_min', gamma_min)))
        gamma_decay = float(sampling_cfg.get('gamma_decay', ts_config_dict.get('gamma_decay', gamma_decay)))
        save_incremental_csv = ts_config_dict.get('save_incremental_csv', save_incremental_csv)
        checkpoint_interval = int(ts_config_dict.get('checkpoint_interval', 0))
        save_reagent_stats_over_iterations = bool(ts_config_dict.get('save_reagent_stats_over_iterations', False))
        reagent_stats_interval = int(ts_config_dict.get('reagent_stats_interval', 100))

    if sampling_method in ('rws',):
        sampling_method = 'roulette'
    if sampling_method not in ('roulette', 'random', 'cooling_rws'):
        raise ValueError(
            f"Unknown RWS sampling_method '{sampling_method}'. "
            "Choose one of: roulette, random, cooling_rws."
        )
    if sampling_method == 'cooling_rws':
        logger.info(
            f"Using cooling_rws: schedule={cooling_schedule}, gamma_0={gamma_0}, "
            f"gamma_min={gamma_min}, gamma_decay={gamma_decay}"
        )

    if not _is_lookup_only_evaluator:
        from syndirella.slipper.SlipperFitter import SlipperFitter
        logger.info(f"[Fragmenstein config] expand_isomers={expand_isomers}, use_fragmenstein_interactions={use_fragmenstein_interactions}")
        fitter = SlipperFitter(
            template_path=template_path,
            hits_path=hits_path,
            hits_names=hits_names,
            output_dir=output_dir,
            id=library.id,
            route_uuid=route_uuid,
            scaffold_placements=scaffold_placements,
            skip_pose_filtering=True,  # Skip filtering for RWS
            expand_isomers=expand_isomers,
            use_fragmenstein_interactions=use_fragmenstein_interactions
        )
        fitter.atom_diff_min = atom_diff_min
        fitter.atom_diff_max = atom_diff_max
        fitter.batch_num = 10000  # Process all products
        fitter.keep_mol_in_merge = True  # Keep minimized_mol for RWS combined .pkl.gz
        # Set n_cores for Fragmenstein parallelization
        if n_cores is not None:
            fitter.n_cores = n_cores
    else:
        logger.info("Lookup-only evaluator detected — skipping SlipperFitter construction.")
    
    # Check that we have reagents available
    if len(reagent_lists) == 0 or any(len(rl) == 0 for rl in reagent_lists):
        logger.error("Empty reagent list(s) encountered. Cannot run RWS pipeline.")
        return pd.DataFrame(), None
    
    # Don't create separate sampler log - use main logger instead
    # The main logger is already set up in rws_runner.py and will capture all logs
    
    # Initialize RWSSampler
    rws = RWSSampler(
        processes=nprocesses,
        scaling=scaling,
        log_filename=None,  # Use main logger instead of separate file
        fitter=fitter,
        evaluator=evaluator,
        reaction_smarts=reaction_smarts,
        scaffold=scaffold,
        output_dir=output_dir,
        route_uuid=route_uuid,
        atom_diff_min=atom_diff_min,
        atom_diff_max=atom_diff_max,
        base_reactant_mols=base_reactant_mols,
        reaction_name=reaction_name,
        save_results_incrementally=save_results_incrementally,
        sampling_method=sampling_method,
        cooling_schedule=cooling_schedule,
        gamma_0=gamma_0,
        gamma_min=gamma_min,
        gamma_decay=gamma_decay,
        seed=seed,
        save_incremental_csv=save_incremental_csv,
        series_id=series_id
    )
    rws.set_hide_progress(False)  # Show progress by default
    
    # Read reagents into RWSSampler (convert SMILES lists to Reagent objects)
    rws.read_reagents_from_lists(reagent_lists)

    # Check for resume from checkpoint
    resumed = False
    resume_state = None
    checkpoint_dir = resume_from_checkpoint if resume_from_checkpoint else output_dir
    if checkpoint_dir:
        payload = load_checkpoint(checkpoint_dir)
        if payload is not None:
            reagent_state = payload["reagent_state"]
            if len(reagent_state) == len(rws.reagent_lists) and all(
                len(reagent_state[i]) == len(rws.reagent_lists[i]) for i in range(len(reagent_state))
            ):
                for pos_idx, state_list in enumerate(reagent_state):
                    for j, d in enumerate(state_list):
                        r = Reagent.from_dict(d, reagent_name=rws.reagent_lists[pos_idx][j].reagent_name)
                        rws.reagent_lists[pos_idx][j] = r
                rws.alpha = payload["alpha"]
                rws.beta = payload["beta"]
                rws.num_warmup = payload["num_warmup"]
                resume_state = {
                    "uniq": {k: None for k in payload["uniq_keys"]},
                    "count": payload["count"],
                }
                resumed = True
                logger.info(f"Resuming from checkpoint: count={payload['count']}, uniq={len(payload['uniq_keys'])}")
            else:
                logger.warning("Checkpoint reagent shape mismatch; ignoring checkpoint and running from scratch.")

    if not resumed:
        logger.info(f"Starting RWS: warmup + search")
    logger.info(f"  Warmup trials: {num_warmup}")
    logger.info(f"  Max products to evaluate: {max_products_to_evaluate}")
    logger.info(f"  Min compounds per batch: {nprocesses * min_cpds_per_core}")
    if rws_batch_size is not None:
        logger.info(f"  Explicit rws_batch_size (budget molecules per search iteration): {rws_batch_size}")
    if rws_batching_config is not None:
        logger.info(f"  Batching policy: {rws_batching_config.get('policy_name', 'unspecified')}")
    
    # Calculate expected warmup pairs and apply 50% cap if needed
    reagent_count_list = [len(x) for x in reagent_lists]
    rmax = max(reagent_count_list) if reagent_count_list else 0
    expected_warmup_pairs = rmax * num_warmup
    
    # Calculate max warmup pairs based on 50% product limit
    max_warmup_products = max_products_to_evaluate * 0.5
    estimated_products_per_pair = 1.5  # Conservative estimate
    calculated_max_warmup_pairs = int(max_warmup_products / estimated_products_per_pair)
    
    # Use provided max_warmup_pairs if set, otherwise use calculated cap
    if max_warmup_pairs is None:
        max_warmup_pairs = calculated_max_warmup_pairs
    
    logger.info(f"Warmup configuration:")
    logger.info(f"  Expected warmup pairs: {expected_warmup_pairs}")
    logger.info(f"  Max warmup pairs (50% limit): {max_warmup_pairs}")
    logger.info(f"  Estimated warmup products: ≤{max_warmup_pairs * estimated_products_per_pair:.0f}")
    
    # Run warmup phase (write warmup rows directly into the main results file)
    try:
        nw = rws.warm_up(num_warmup_trials=num_warmup, results_filename=results_filename, max_warmup_pairs=max_warmup_pairs)
        logger.info(f"Completed warmup: {nw} evaluations")
        # Save checkpoint after warmup so preemption during search can resume
        if output_dir and checkpoint_interval > 0:
            rws.save_checkpoint(output_dir, 0, {}, max_products_to_evaluate)
    except Exception as e:
        logger.error(f"Warmup phase failed: {e}")
        import traceback
        logger.debug(traceback.format_exc())
        return pd.DataFrame(), None

    # Run search phase
    try:
        out_list = rws.search(
            max_products_to_evaluate=max_products_to_evaluate,
            min_cpds_per_core=min_cpds_per_core,
            stop=stop,
            results_filename=results_filename,
            resume_state=resume_state,
            checkpoint_interval=checkpoint_interval,
            save_reagent_stats_over_iterations=save_reagent_stats_over_iterations,
            reagent_stats_interval=reagent_stats_interval,
        )

        # Convert results to DataFrame format (matching TS format)
        # Note: results from search() can be tuples of 3 or 7 elements:
        # - 3 elements: (score, SMILES, Name)
        # - 7 elements: (score, SMILES, Name, pose_path, ddG, RMSD, n_interactions)
        for result in out_list:
            # Handle both formats by unpacking first 3 elements
            score, product_smiles, product_name = result[:3]
            if np.isfinite(score):
                result_dict = {
                    'score': score,
                    'SMILES': product_smiles,
                    'Name': product_name,
                    'iteration': None,  # RWS doesn't track individual iterations
                    'is_warmup': False,
                    'timestamp': datetime.now().isoformat()
                }
                # Add extended fields if available (7-element tuple)
                if len(result) >= 7:
                    result_dict['pose_path'] = result[3]
                    result_dict['ddG'] = result[4]
                    result_dict['RMSD'] = result[5]
                    result_dict['n_interactions'] = result[6]
                all_results.append(result_dict)
        
        logger.info(f"Completed search: {len(out_list)} evaluations")
    except Exception as e:
        logger.error(f"Search phase failed: {e}")
        import traceback
        logger.debug(traceback.format_exc())

    # If resumed, merge existing results with new (out_list was only new results)
    merged_results_df = None
    merged_combined_df = None
    if resumed and output_dir:
        results_path = os.path.join(output_dir, results_filename) if results_filename else None
        pkl_basename = os.path.splitext(results_filename or "rws_results.csv")[0] + ".pkl.gz"
        pkl_path = os.path.join(output_dir, pkl_basename)
        if save_incremental_csv and results_path and os.path.isfile(results_path):
            try:
                existing_df = pd.read_csv(results_path)
                if not existing_df.empty:
                    new_results_df = pd.DataFrame(all_results) if all_results else pd.DataFrame()
                    merged_results_df = pd.concat([existing_df, new_results_df], ignore_index=True)
                    merged_results_df.to_csv(results_path, index=False)
                    logger.info(f"Merged existing results ({len(existing_df)} rows) + new ({len(new_results_df)} rows) -> {results_path}")
            except Exception as e:
                logger.warning(f"Could not merge existing results CSV: {e}")
        if os.path.isfile(pkl_path):
            try:
                existing_pkl = pd.read_pickle(pkl_path)
                new_combined = rws.get_combined_results_df()
                if new_combined is not None and not new_combined.empty:
                    merged_combined_df = pd.concat([existing_pkl, new_combined], ignore_index=True)
                else:
                    merged_combined_df = existing_pkl
                merged_combined_df.to_pickle(pkl_path, compression="gzip")
                logger.info(f"Merged existing pkl ({len(existing_pkl)} rows) + new -> {pkl_path}")
            except Exception as e:
                logger.warning(f"Could not merge existing pkl: {e}")

    # Clean up old poses if enabled
    if cleanup_old_poses and evaluator and hasattr(evaluator, 'clean_old_poses'):
        logger.info("Cleaning up old poses from database...")
        try:
            deleted_count = evaluator.clean_old_poses(
                max_poses_to_keep=max_poses_to_keep,
                keep_recent_runs=keep_recent_runs,
                dry_run=False
            )
            if deleted_count > 0:
                logger.info(f"Cleaned up {deleted_count} old poses from database")
        except Exception as e:
            logger.warning(f"Error during pose cleanup: {e}")
    
    # Create results DataFrame (use merged if we resumed and merged)
    if merged_results_df is not None:
        results_df = merged_results_df
    elif all_results:
        results_df = pd.DataFrame(all_results)
    else:
        results_df = pd.DataFrame()

    # Combined warmup + search DataFrame (with minimized_mol) for .pkl.gz
    if merged_combined_df is not None:
        combined_df = merged_combined_df
    else:
        combined_df = rws.get_combined_results_df()

    # Persist timing metadata for richer run_summary.json downstream.
    if output_dir:
        timing_payload = {
            "warmup_start": rws.warmup_start_time,
            "warmup_end": rws.warmup_end_time,
            "search_start": rws.search_start_time,
            "search_end": rws.search_end_time,
            "batch_timings": rws.batch_timings,
        }
        timing_path = os.path.join(output_dir, "rws_timing_metadata.json")
        try:
            with open(timing_path, "w", encoding="utf-8") as f:
                json.dump(timing_payload, f, indent=2)
            logger.info("Wrote RWS timing metadata to %s", timing_path)
        except Exception as e:
            logger.warning("Could not write RWS timing metadata %s: %s", timing_path, e)

    return results_df, combined_df


def _load_reagents_from_files(reagent_file_list: List[str], reaction_name: str) -> Optional[Tuple[Dict[int, pd.DataFrame], Dict[int, Chem.Mol]]]:
    """
    Load reagents from pickle files specified in reagent_file_list.
    Reuses the same function from ts_main.py.
    
    Args:
        reagent_file_list: List of paths to pickle files containing reagent DataFrames
        reaction_name: Name of reaction (e.g., 'Amidation') to find boolean columns
        
    Returns:
        Tuple of (reagent_dataframes, base_reactant_mols) or None if loading fails
    """
    # Import from ts_main to reuse the same logic
    from syndirella.sampling_methods.ts_rws.ts_main import _load_reagents_from_files as ts_load_reagents
    return ts_load_reagents(reagent_file_list, reaction_name)
