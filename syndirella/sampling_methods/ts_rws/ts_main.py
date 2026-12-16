#!/usr/bin/env python3
"""
Thompson Sampling (TS) main module.
"""
from __future__ import annotations

import logging
import os
import random
import pandas as pd
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING
if TYPE_CHECKING:
    from syndirella.slipper.SlipperFitter import SlipperFitter
import numpy as np
from datetime import datetime
from rdkit import Chem

import syndirella.utils.fairy as fairy
from syndirella.slipper.slipper_synthesizer.SlipperSynthesizer import SlipperSynthesizer

logger = logging.getLogger(__name__)


def run_ts_pipeline(library,
                    reaction_smarts: str,
                    scaffold: str,
                    template_path: str,
                    hits_path: str,
                    hits_names: list,
                    output_dir: str,
                    route_uuid: str,
                    atom_diff_min: int,
                    atom_diff_max: int,
                    num_iterations: int = 1000,
                    num_warmup: int = 5,
                    scaffold_placements: Optional[Dict] = None,
                    score_metric: str = '∆G_bound',
                    score_function: str = 'min',
                    evaluator_class_name: Optional[str] = None,
                    evaluator_arg: Optional[Dict] = None,
                    reagent_file_list: Optional[List[str]] = None,
                    reaction_name: str = "TS_Reaction",
                    base_reactant_mols: Optional[Dict[int, Chem.Mol]] = None,
                    ts_mode: str = "maximize",
                    filtered_reagent_lists: Optional[List[List[str]]] = None,
                    results_filename: Optional[str] = None,
                    max_reagents_per_set: Optional[int] = None,
                    cleanup_old_poses: bool = False,
                    max_poses_to_keep: Optional[int] = None,
                    keep_recent_runs: int = 1,
                    n_cores: Optional[int] = None,
                    evaluation_batch_size: int = 200,
                    expand_isomers: bool = False,
                    use_fragmenstein_interactions: bool = False,
                    ts_config_dict: Optional[Dict] = None) -> pd.DataFrame:
    """
    Run TS pipeline for iterative reagent selection and product evaluation.
    
    This implementation:
    1. Loads evaluator from config if provided
    2. Iteratively selects reagents using Thompson Sampling
    3. Generates products
    4. Places products with Fragmenstein
    5. Evaluates products using the evaluator
    6. Updates TS distributions based on results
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
        num_iterations: Number of iterations
        num_warmup: Warmup iterations
        scaffold_placements: Scaffold placements dict
        score_metric: Score metric to use (legacy, not used if evaluator provided)
        score_function: Score function to apply (legacy, not used if evaluator provided)
        evaluator_class_name: Name of evaluator class to use
        evaluator_arg: Arguments for evaluator initialization
        max_poses_to_keep: Maximum number of poses to keep in database (None = unlimited)
        keep_recent_runs: Number of recent runs to keep when cleaning poses
        n_cores: Number of cores for Fragmenstein parallelization
        evaluation_batch_size: Number of poses to evaluate per batch during warmup (default: 200).
                              Smaller batches use less memory but take longer.
        
    Returns:
        Results DataFrame
    """
    logger.info(f"Running TS pipeline with {num_iterations} iterations")
    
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
            logger.error("TS pipeline will not run without evaluator")
            return pd.DataFrame()
    
    if evaluator is None:
        logger.warning("No evaluator provided. TS pipeline requires an evaluator.")
        logger.warning("TS pipeline is a placeholder implementation")
        return pd.DataFrame()
    
    # Use filtered reagent lists if provided, otherwise load from files
    reagent_lists = None
    if filtered_reagent_lists is not None:
        logger.info("Using pre-filtered reagent lists for TS sampling")
        reagent_lists = filtered_reagent_lists
    else:
        # Load reagents from reagent_file_list if provided, otherwise from library
        reagent_dataframes = None
        loaded_base_reactant_mols = {}
        if reagent_file_list and len(reagent_file_list) > 0:
            logger.info(f"Loading reagents from {len(reagent_file_list)} reagent file(s)")
            result = _load_reagents_from_files(reagent_file_list, reaction_name)
            if result is None:
                logger.warning("Failed to load reagents from reagent_file_list, falling back to library")
                reagent_dataframes = None
            else:
                reagent_dataframes, loaded_base_reactant_mols = result
                if reagent_dataframes is None or len(reagent_dataframes) == 0:
                    logger.warning("Failed to load reagents from reagent_file_list, falling back to library")
                    reagent_dataframes = None
                    loaded_base_reactant_mols = {}
        
        # Convert DataFrames to lists for compatibility (if needed)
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
            logger.info("Loading reagents from library")
            # TODO: Extract reagents from library object
            # For now, this is a placeholder
            reagent_lists = []
            if base_reactant_mols is None:
                base_reactant_mols = {}
    
    logger.info(f"Loaded {len(reagent_lists)} reactant sets for TS sampling")
    for i, reagents in enumerate(reagent_lists):
        logger.info(f"  Reactant set {i+1}: {len(reagents)} reagents")
    
    if len(reagent_lists) == 0:
        logger.error("No reagents loaded. Cannot run TS pipeline.")
        return pd.DataFrame()
    
    # Randomly sample reagents if max_reagents_per_set is specified (for testing)
    if max_reagents_per_set is not None and max_reagents_per_set > 0:
        logger.info(f"Test mode: Randomly sampling up to {max_reagents_per_set} reagents per reactant set")
        for i, reagents in enumerate(reagent_lists):
            if len(reagents) > max_reagents_per_set:
                original_count = len(reagents)
                sampled_reagents = np.random.choice(reagents, size=max_reagents_per_set, replace=False).tolist()
                reagent_lists[i] = sampled_reagents
                logger.info(f"  Reactant set {i+1}: Randomly sampled {max_reagents_per_set} reagents from {original_count} total")
            else:
                logger.info(f"  Reactant set {i+1}: Using all {len(reagents)} reagents (≤ {max_reagents_per_set})")
    
    # Use provided base_reactant_mols or empty dict
    if base_reactant_mols is None:
        base_reactant_mols = {}
    
    # Initialize Thompson Sampling selector
    # For now, use a simple random selection approach
    # TODO: Implement proper Thompson Sampling with beta distributions
    # Note: Seed is set AFTER warmup to allow warmup to be truly random
    # This ensures diverse warmup combinations for better exploration
    
    # Track results across iterations
    all_results = []
    
    # Set up results file path for incremental saving
    if results_filename is None:
        results_filename = 'ts_results.csv'
    results_path = os.path.join(output_dir, results_filename)
    
    def save_results_incrementally():
        """Save current results to CSV file."""
        try:
            if all_results:
                results_df = pd.DataFrame(all_results)
                results_df.to_csv(results_path, index=False)
                logger.debug(f"Incrementally saved {len(results_df)} results to {results_path}")
            else:
                # Save empty DataFrame to create/update the file even if no results yet
                empty_df = pd.DataFrame()
                empty_df.to_csv(results_path, index=False)
                logger.debug(f"Incrementally saved empty results to {results_path}")
        except Exception as e:
            logger.warning(f"Failed to save results incrementally: {e}")
    
    # Create SlipperFitter once (reused across iterations)
    # Skip pose filtering (ddG, RMSD, intramolecular geometry) for TS mode
    # Extract Fragmenstein options from config if available, otherwise use function parameters
    if ts_config_dict:
        expand_isomers = ts_config_dict.get('fragmenstein_expand_isomers', expand_isomers)
        use_fragmenstein_interactions = ts_config_dict.get('fragmenstein_use_interactions', use_fragmenstein_interactions)
    
    logger.info(f"[Fragmenstein config] expand_isomers={expand_isomers}, use_fragmenstein_interactions={use_fragmenstein_interactions}")
    from syndirella.slipper.SlipperFitter import SlipperFitter
    fitter = SlipperFitter(
        template_path=template_path,
        hits_path=hits_path,
        hits_names=hits_names,
        output_dir=output_dir,
        id=library.id,
        route_uuid=route_uuid,
        scaffold_placements=scaffold_placements,
        skip_pose_filtering=True,  # Skip ddG, RMSD, and intramolecular geometry filtering for TS
        expand_isomers=expand_isomers,
        use_fragmenstein_interactions=use_fragmenstein_interactions
    )
    fitter.atom_diff_min = atom_diff_min
    fitter.atom_diff_max = atom_diff_max
    fitter.batch_num = 10000  # Process all products
    # Set n_cores for parallelization (default 8, can be overridden)
    if n_cores is not None:
        fitter.n_cores = n_cores
    
    # Check that we have reagents available
    if len(reagent_lists) == 0 or any(len(rl) == 0 for rl in reagent_lists):
        logger.error("Empty reagent list(s) encountered. Cannot run TS pipeline.")
        return pd.DataFrame()
    
    logger.info(f"Starting TS iterations: warmup + {num_iterations} main iterations")
    logger.info(f"Each iteration will evaluate 1 product (1 reagent from each position)")
    
    # Determine n (number of random molecules to score per reagent)
    # Use num_warmup from config as n_per_reagent (matches TS_2025's num_warmup_trials)
    # This is the number of times each reagent is sampled with random partners
    num_components = len(reagent_lists)
    n_per_reagent = num_warmup  # num_warmup from config = number of trials per reagent
    
    # Calculate total warmup iterations
    total_warmup_iterations = sum(len(reagent_lists[i]) * n_per_reagent for i in range(num_components))
    
    logger.info(f"Warmup configuration:")
    logger.info(f"  - Number of trials per reagent: {n_per_reagent}")
    logger.info(f"  - Number of components: {num_components}")
    for i, reagent_list in enumerate(reagent_lists):
        logger.info(f"  - Component {i+1}: {len(reagent_list)} reagents × {n_per_reagent} trials = {len(reagent_list) * n_per_reagent} iterations")
    logger.info(f"  - Total warmup iterations: {total_warmup_iterations}")
    logger.info(f"  - Main TS iterations: {num_iterations}")
    logger.info(f"  - Total iterations: {total_warmup_iterations + num_iterations}")
    
    # Track scores per reagent (keyed by position and SMILES)
    # Structure: reagent_scores[position_idx][smiles] = list of scores
    reagent_scores = {}
    for pos_idx in range(num_components):
        reagent_scores[pos_idx] = {}
        for smiles in reagent_lists[pos_idx]:
            reagent_scores[pos_idx][smiles] = []
    
    # Track all warmup scores for global statistics
    all_warmup_scores = []
    
    # Precalculate all warmup products upfront and place them in parallel
    logger.info("Precalculating all warmup product combinations...")
    warmup_results = _precalculate_warmup_products(
        reagent_lists=reagent_lists,
        n_per_reagent=n_per_reagent,
        reaction_smarts=reaction_smarts,
        scaffold=scaffold,
        output_dir=output_dir,
        route_uuid=route_uuid,
        atom_diff_min=atom_diff_min,
        atom_diff_max=atom_diff_max,
        fitter=fitter,
        evaluator=evaluator,
        base_reactant_mols=base_reactant_mols,
        reaction_name=reaction_name,
        save_results_incrementally=save_results_incrementally,
        evaluation_batch_size=evaluation_batch_size
    )
    
    # Process results and track scores
    warmup_iteration = 0
    for component_idx in range(num_components):
        num_reagents = len(reagent_lists[component_idx])
        for reagent_idx, reagent_smiles in enumerate(reagent_lists[component_idx]):
            for trial in range(n_per_reagent):
                # Get results for this warmup iteration
                if warmup_iteration < len(warmup_results):
                    iteration_results = warmup_results[warmup_iteration]
                    if iteration_results:
                        all_results.extend(iteration_results)
                        # Track scores for each reagent
                        for result in iteration_results:
                            score = result.get('score')
                            if score is not None and np.isfinite(score):
                                all_warmup_scores.append(score)
                                # Track score for the reagent at component_idx
                                reagent_scores[component_idx][reagent_smiles].append(score)
                                
                                # Progressive logging during warmup
                                if warmup_iteration % 10 == 0 or warmup_iteration < 5:
                                    logger.info(f"Warmup trial {warmup_iteration}: component {component_idx+1}, reagent {reagent_idx+1}/{num_reagents}, score={score:.4f}")
                warmup_iteration += 1
    
    # Calculate global statistics from all warmup scores
    if all_warmup_scores:
        prior_mean = np.mean(all_warmup_scores)
        prior_std = np.std(all_warmup_scores)
        # Set minimum std to avoid division by zero in Bayesian updates
        # Use a small fraction of the mean (or 0.1 if mean is 0) to ensure numerical stability
        min_std = max(0.1, abs(prior_mean) * 0.01) if prior_mean != 0 else 0.1
        if prior_std < min_std:
            logger.warning(f"Warmup std ({prior_std:.4f}) is too small, using minimum std ({min_std:.4f}) to avoid numerical issues")
            prior_std = min_std
        logger.info(
            f"Warmup statistics: "
            f"count={len(all_warmup_scores)}, "
            f"mean={prior_mean:.4f}, "
            f"std={prior_std:.4f}, "
            f"min={np.min(all_warmup_scores):.4f}, "
            f"max={np.max(all_warmup_scores):.4f}"
        )
        logger.info(f"Setting prior for all reagents: μ={prior_mean:.4f}, σ={prior_std:.4f}")
    else:
        logger.warning("No successful evaluations during warmup. Cannot initialize reagent beliefs.")
        prior_mean = 0.0
        prior_std = 1.0
    
    logger.info(f"Completed warmup: {warmup_iteration} warmup trials")
    
    # Initialize reagent distributions with global prior (matching TS_2025)
    # Structure: reagent_distributions[position_idx][smiles] = {'mean': float, 'std': float, 'known_var': float}
    reagent_distributions = {}
    known_var = prior_std**2  # Known variance (σ²) - same for all reagents
    
    for pos_idx in range(num_components):
        reagent_distributions[pos_idx] = {}
        for smiles in reagent_lists[pos_idx]:
            # Initialize all reagents with global prior (matching TS_2025's init_given_prior)
            reagent_distributions[pos_idx][smiles] = {
                'mean': prior_mean,
                'std': prior_std,
                'known_var': known_var
            }
    
    # Update each reagent's distribution with its warmup scores (Bayesian updates)
    # Matching TS_2025: replay warmup scores through add_score() -> Bayesian updates
    logger.info("Updating reagent distributions with warmup scores...")
    updated_count = 0
    for pos_idx in range(num_components):
        for smiles, scores in reagent_scores[pos_idx].items():
            if scores:  # Only update if reagent has scores
                dist = reagent_distributions[pos_idx][smiles]
                initial_mean = dist['mean']
                initial_std = dist['std']
                # Replay warmup scores through Bayesian updates (matching TS_2025's Reagent.init_given_prior)
                for score in scores:
                    current_var = dist['std']**2
                    denominator = current_var + dist['known_var']
                    # Avoid division by zero: if denominator is too small, use a minimum variance
                    if denominator < 1e-10:
                        # Both variances are essentially zero, keep current values but ensure std is not zero
                        dist['mean'] = score  # Use the observed score as the mean
                        dist['std'] = max(dist['std'], 0.1)  # Ensure minimum std
                    else:
                        # Bayesian update of mean (matching TS_2025's _update_mean)
                        dist['mean'] = (current_var * score + dist['known_var'] * dist['mean']) / denominator
                        # Bayesian update of std (matching TS_2025's _update_std)
                        new_var = (current_var * dist['known_var']) / denominator
                        dist['std'] = np.sqrt(max(new_var, 1e-10))  # Ensure minimum variance to avoid numerical issues
                
                # Log distribution updates for reagents with warmup scores
                if updated_count < 5:  # Log first 5 for visibility
                    logger.info(f"  r{pos_idx+1} reagent (warmup scores: {len(scores)}): "
                              f"μ={initial_mean:.4f}→{dist['mean']:.4f}, σ={initial_std:.4f}→{dist['std']:.4f}")
                updated_count += 1
    
    logger.info(f"Reagent distributions initialized and updated with warmup scores ({updated_count} reagents updated)")
    
    # Set up pick function based on mode (matching TS_2025)
    if ts_mode == "maximize":
        pick_function = np.nanargmax
    elif ts_mode == "minimize":
        pick_function = np.nanargmin
    else:
        raise ValueError(f"ts_mode must be 'maximize' or 'minimize', got '{ts_mode}'")
    
    # Set seed for reproducibility of main TS iterations (after warmup is complete)
    np.random.seed(42)  # For reproducibility of main iterations
    
    # Run main iterations with Thompson Sampling (matching TS_2025's search method)
    rng = np.random.default_rng()
    best_score_so_far = -np.inf if ts_mode == "maximize" else np.inf
    best_score_func = max if ts_mode == "maximize" else min
    
    for iteration in range(num_iterations):
        logger.info(f"TS iteration {iteration + 1}/{num_iterations}")
        
        # Select 1 reagent from each position using Thompson Sampling
        # Matching TS_2025: sample from each reagent's distribution, then pick best
        # Initialize with empty placeholders (matching TS_2025 line 225)
        selected_reagents_per_position = [[] for _ in range(len(reagent_lists))]
        selected_reagent_smiles = [None for _ in range(len(reagent_lists))]
        selected_samples = {}  # Track sampled values for logging
        
        # Randomize order of component selection (matching TS_2025 line 226)
        component_order = random.sample(range(len(reagent_lists)), len(reagent_lists))
        
        for cycle_id in component_order:
            reagent_list = reagent_lists[cycle_id]
            if len(reagent_list) == 0:
                logger.warning(f"Empty reagent list encountered in TS iteration {iteration + 1}")
                continue
            
            # Thompson Sampling: sample from each reagent's distribution (matching TS_2025 line 230-232)
            stds = np.array([reagent_distributions[cycle_id][smiles]['std'] for smiles in reagent_list])
            mu = np.array([reagent_distributions[cycle_id][smiles]['mean'] for smiles in reagent_list])
            
            # Handle NaN values: replace with safe defaults
            # Replace NaN stds with small value for sampling
            stds = np.where(np.isnan(stds), 0.1, stds)
            stds = np.where(stds < 1e-10, 0.1, stds)  # Ensure minimum std
            mu = np.where(np.isnan(mu), 0.0, mu)  # Replace NaN means with 0
            
            choice_row = rng.normal(size=len(reagent_list)) * stds + mu
            
            # Select reagent with best sample (matching TS_2025 line 235)
            # Handle case where all values might be NaN (shouldn't happen after above, but be safe)
            if np.all(np.isnan(choice_row)):
                logger.warning(f"All sampled values are NaN in iteration {iteration + 1}, selecting randomly")
                best_idx = np.random.randint(0, len(reagent_list))
            else:
                # Replace any remaining NaN values with the mean (deterministic selection)
                choice_row = np.where(np.isnan(choice_row), mu, choice_row)
                best_idx = pick_function(choice_row)
            
            selected_smiles = reagent_list[best_idx]
            selected_sample = choice_row[best_idx]
            selected_smiles = reagent_list[best_idx]
            selected_sample = choice_row[best_idx]
            
            # Store in correct position
            selected_reagents_per_position[cycle_id] = [selected_smiles]
            selected_reagent_smiles[cycle_id] = selected_smiles
            selected_samples[cycle_id] = {
                'smiles': selected_smiles,
                'sample': selected_sample,
                'mean': reagent_distributions[cycle_id][selected_smiles]['mean'],
                'std': reagent_distributions[cycle_id][selected_smiles]['std']
            }
        
        # Log selected reagents and their distributions (for first few iterations or every 10)
        if iteration < 3 or iteration % 10 == 0:
            logger.info(f"  Selected reagents:")
            for pos_idx in sorted(selected_samples.keys()):
                info = selected_samples[pos_idx]
                logger.info(f"    r{pos_idx+1}: sample={info['sample']:.4f}, μ={info['mean']:.4f}, σ={info['std']:.4f}")
        
        # Run iteration (evaluates 1 product)
        iteration_results = _run_ts_iteration(
            iteration=warmup_iteration + iteration,
            selected_reagents_per_position=selected_reagents_per_position,
            reaction_smarts=reaction_smarts,
            scaffold=scaffold,
            output_dir=output_dir,
            route_uuid=route_uuid,
            atom_diff_min=atom_diff_min,
            atom_diff_max=atom_diff_max,
            fitter=fitter,
            evaluator=evaluator,
            base_reactant_mols=base_reactant_mols,
            reaction_name=reaction_name,
            is_warmup=False
        )
        
        if iteration_results:
            all_results.extend(iteration_results)
            
            # Update reagent distributions with observed scores (Bayesian updates)
            for result in iteration_results:
                score = result.get('score')
                if score is not None and np.isfinite(score):
                    # Update best score
                    best_score_so_far = best_score_func(best_score_so_far, score)
                    
                    # Log score immediately
                    logger.info(f"  Score: {score:.4f} (best so far: {best_score_so_far:.4f})")
                    
                    # Update distribution for each reagent that was used in this product
                    for pos_idx, reagent_smiles in enumerate(selected_reagent_smiles):
                        if reagent_smiles is not None and reagent_smiles in reagent_distributions[pos_idx]:
                            dist = reagent_distributions[pos_idx][reagent_smiles]
                            old_mean = dist['mean']
                            old_std = dist['std']
                            current_var = dist['std']**2
                            
                            # Bayesian update of mean
                            dist['mean'] = (current_var * score + dist['known_var'] * dist['mean']) / (current_var + dist['known_var'])
                            
                            # Bayesian update of std
                            dist['std'] = np.sqrt((current_var * dist['known_var']) / (current_var + dist['known_var']))
                            
                            # Log distribution updates for first few iterations or every 10
                            if iteration < 3 or iteration % 10 == 0:
                                logger.info(f"    r{pos_idx+1} distribution updated: μ={old_mean:.4f}→{dist['mean']:.4f}, σ={old_std:.4f}→{dist['std']:.4f}")
        else:
            logger.warning(f"  No valid results from iteration {iteration + 1}")
        
        # Save results incrementally after each main iteration (even if no results)
        save_results_incrementally()
        
        # Periodic summary (matching TS_2025 line 241-243)
        if (iteration + 1) % 10 == 0 and len(all_results) > 0:
            valid_scores = [r.get('score') for r in all_results if r.get('score') is not None and np.isfinite(r.get('score'))]
            if valid_scores:
                top_score = best_score_func(valid_scores)
                logger.info(f"  Progress summary (iterations 1-{iteration + 1}): "
                          f"evaluated={len(all_results)}, "
                          f"valid_scores={len(valid_scores)}, "
                          f"best_score={top_score:.4f}")
    
    logger.info(f"Completed {len(all_results)} product evaluations")
    if evaluator and hasattr(evaluator, 'counter'):
        logger.info(f"Evaluator counter: {evaluator.counter}")
    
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
    
    # Create results DataFrame
    if all_results:
        results_df = pd.DataFrame(all_results)
    else:
        results_df = pd.DataFrame()
    
    return results_df


def _precalculate_warmup_products(reagent_lists: List[List[str]],
                                  n_per_reagent: int,
                                  reaction_smarts: str,
                                  scaffold: str,
                                  output_dir: str,
                                  route_uuid: str,
                                  atom_diff_min: int,
                                  atom_diff_max: int,
                                  fitter: SlipperFitter,
                                  evaluator,
                                  base_reactant_mols: Dict[int, Chem.Mol],
                                  reaction_name: str,
                                  save_results_incrementally,
                                  evaluation_batch_size: int = 200) -> List[List[Dict]]:
    """
    Precalculate all warmup product combinations upfront, then place and evaluate them in batches.
    
    Args:
        reagent_lists: List of reagent lists, one per reactant position
        n_per_reagent: Number of trials per reagent
        reaction_smarts: Reaction SMARTS string
        scaffold: Scaffold SMILES
        output_dir: Output directory
        route_uuid: Route UUID
        atom_diff_min: Minimum atom difference
        atom_diff_max: Maximum atom difference
        fitter: SlipperFitter instance (reused)
        evaluator: Evaluator instance
        base_reactant_mols: Base reactant molecules
        reaction_name: Reaction name
        save_results_incrementally: Function to save results incrementally
        evaluation_batch_size: Number of poses to evaluate per batch (default: 200). 
                               Smaller batches use less memory but take longer.
        
    Returns:
        List of lists of result dictionaries, one list per warmup iteration
    """
    from syndirella.sampling_methods.ts_rws.minimal_library import create_minimal_library
    import random
    
    # Use a separate random number generator for warmup to ensure truly random combinations
    # This avoids being affected by any global random seed set for reproducibility
    warmup_rng = np.random.default_rng()  # Uses system entropy, not global seed
    
    num_components = len(reagent_lists)
    all_warmup_combinations = []
    combination_to_iteration = {}  # Map combination to iteration number
    
    # Generate all warmup reagent combinations upfront
    warmup_iteration = 0
    for component_idx in range(num_components):
        num_reagents = len(reagent_lists[component_idx])
        for reagent_idx, reagent_smiles in enumerate(reagent_lists[component_idx]):
            for trial in range(n_per_reagent):
                # Select 1 reagent from the current component, random partners from others
                selected_reagents_per_position = []
                for pos_idx, reagent_list in enumerate(reagent_lists):
                    if pos_idx == component_idx:
                        # Use the specific reagent for this component
                        selected_reagents_per_position.append([reagent_smiles])
                    else:
                        # Random partner from other components (using warmup RNG for true randomness)
                        if len(reagent_list) == 0:
                            selected_reagents_per_position.append([])
                        else:
                            random_partner = warmup_rng.choice(reagent_list, size=1, replace=False).tolist()
                            selected_reagents_per_position.append(random_partner)
                
                all_warmup_combinations.append(selected_reagents_per_position)
                combination_to_iteration[len(all_warmup_combinations) - 1] = warmup_iteration
                warmup_iteration += 1
    
    logger.info(f"Generated {len(all_warmup_combinations)} warmup combinations. Generating products...")
    
    # Generate products for all combinations
    all_products_dfs = []
    combination_metadata = []  # Store metadata for each combination
    
    for combo_idx, selected_reagents_per_position in enumerate(all_warmup_combinations):
        try:
            # Create minimal library with selected reagents
            temp_library = create_minimal_library(
                reagent_lists=selected_reagents_per_position,
                reaction_smarts=reaction_smarts,
                scaffold_smiles=scaffold,
                output_dir=output_dir,
                route_uuid=route_uuid,
                atom_diff_min=atom_diff_min,
                atom_diff_max=atom_diff_max,
                reaction_name=reaction_name,
                base_reactant_mols=base_reactant_mols
            )
            
            # Generate products using SlipperSynthesizer
            synthesizer = SlipperSynthesizer(
                library=temp_library,
                output_dir=output_dir,
                skip_filtering=True
            )
            products_df = synthesizer.get_products()
            
            if not products_df.empty:
                # Add metadata to track which combination this came from
                products_df['_combo_idx'] = combo_idx
                products_df['_iteration'] = combination_to_iteration[combo_idx]
                # Store default reactant SMILES for this combination
                default_r1 = selected_reagents_per_position[0][0] if len(selected_reagents_per_position) > 0 and len(selected_reagents_per_position[0]) > 0 else ''
                default_r2 = selected_reagents_per_position[1][0] if len(selected_reagents_per_position) > 1 and len(selected_reagents_per_position[1]) > 0 else ''
                products_df['_default_r1'] = default_r1
                products_df['_default_r2'] = default_r2
                
                # Make names unique by appending combo_idx to avoid deduplication
                # This ensures each warmup combination gets its own product directory even if SMILES are identical
                if 'name' in products_df.columns:
                    products_df['name'] = products_df['name'].astype(str) + f'-warmup-{combo_idx}'
                else:
                    # If name doesn't exist, create it from SMILES + combo_idx
                    products_df['name'] = products_df['smiles'].astype(str).apply(
                        lambda x: f"{x[:50]}-warmup-{combo_idx}" if len(x) > 50 else f"{x}-warmup-{combo_idx}"
                    )
                
                all_products_dfs.append(products_df)
                combination_metadata.append({
                    'combo_idx': combo_idx,
                    'iteration': combination_to_iteration[combo_idx],
                    'default_r1': default_r1,
                    'default_r2': default_r2
                })
            
            # Clean up aggressively
            if 'temp_library' in locals():
                del temp_library
            if 'synthesizer' in locals():
                del synthesizer
            if 'products_df' in locals():
                del products_df
        except Exception as e:
            logger.warning(f"Error generating products for warmup combination {combo_idx}: {e}")
            continue
    
    if not all_products_dfs:
        logger.warning("No products generated for warmup")
        return [[] for _ in range(len(all_warmup_combinations))]
    
    # Combine all products into single DataFrame
    all_products = pd.concat(all_products_dfs, ignore_index=True)
    logger.info(f"Generated {len(all_products)} total products from {len(all_products_dfs)} combinations. Placing all products in parallel...")
    
    # Place all products at once using Fragmenstein (parallelized)
    warmup_output_dir = os.path.join(output_dir, 'warmup')
    fitter.output_dir = warmup_output_dir
    fitter.final_products = all_products
    fitter.final_products_pkl_path = None
    fitter.final_products_csv_path = None
    
    try:
        placements_df = fitter.fit_products()
    except Exception as e:
        logger.error(f"Error placing warmup products: {e}")
        return [[] for _ in range(len(all_warmup_combinations))]
    
    if placements_df.empty:
        logger.warning("No products placed during warmup")
        return [[] for _ in range(len(all_warmup_combinations))]
    
    logger.info(f"Placed {len(placements_df)} products. Evaluating in batches of {evaluation_batch_size}...")
    
    # Evaluate all products and group by iteration
    results_by_iteration = {iteration: [] for iteration in range(len(all_warmup_combinations))}
    
    # Process placements in batches to avoid OOM
    total_placements = len(placements_df)
    num_batches = (total_placements + evaluation_batch_size - 1) // evaluation_batch_size
    
    for batch_idx in range(num_batches):
        start_idx = batch_idx * evaluation_batch_size
        end_idx = min(start_idx + evaluation_batch_size, total_placements)
        batch_df = placements_df.iloc[start_idx:end_idx]
        
        logger.info(f"Evaluating batch {batch_idx + 1}/{num_batches} (poses {start_idx + 1}-{end_idx} of {total_placements})...")
        
        for idx, row in batch_df.iterrows():
            pose_path = row.get('path_to_mol')
            # Fix TypeError: check if pose_path is a valid string path before using os.path.exists
            if pose_path and isinstance(pose_path, str) and os.path.exists(pose_path):
                try:
                    combo_idx = row.get('_combo_idx')
                    iteration = row.get('_iteration', combination_to_iteration.get(combo_idx, 0))
                    product_smiles = row.get('smiles', '')
                    # Extract ddG and RMSD for combined scoring (used by CombinedScoreEvaluator)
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
                    
                    score = evaluator.evaluate(
                        pose_path, 
                        smiles=product_smiles, 
                        iteration=iteration,
                        ddG=ddG_value,
                        rmsd=rmsd_value,
                        LE=LE_value,
                        n_heavy_atoms=n_heavy_atoms_value
                    )
                    
                    if not np.isnan(score):
                        inchi_key = None
                        if product_smiles:
                            try:
                                inchi_key = fairy.generate_inchi_ID(product_smiles, isomeric=False)
                            except Exception as e:
                                logger.debug(f"Could not generate InChI key for {product_smiles}: {e}")
                        
                        default_r1 = row.get('_default_r1', '')
                        default_r2 = row.get('_default_r2', '')
                        r1_smiles = row.get('r1_smiles', default_r1)
                        r2_smiles = row.get('r2_smiles', default_r2)
                        
                        # Start with all columns from the row (includes all Fragmenstein data)
                        result = row.to_dict()
                        
                        # Convert non-serializable objects to strings (e.g., RDKit Mol objects)
                        for key, value in result.items():
                            if value is not None and not isinstance(value, (str, int, float, bool, list, dict)) and not pd.isna(value):
                                try:
                                    # Try to convert to string representation
                                    result[key] = str(value)
                                except Exception:
                                    # If conversion fails, set to empty string
                                    result[key] = ''
                        
                        # Add/override with our specific fields
                        result.update({
                            'iteration': int(iteration),
                            'is_warmup': True,
                            'product_name': row.get('name', ''),
                            'product_smiles': product_smiles,
                            'inchi_key': inchi_key,
                            'r1_smiles': r1_smiles,
                            'r2_smiles': r2_smiles,
                            'pose_path': pose_path,
                            'score': score,
                            'timestamp': datetime.now().isoformat()
                        })
                        
                        # Ensure standard column names (some may use different symbols)
                        # Keep both original and standard names for compatibility
                        if '∆∆G' in result and 'ddG' not in result:
                            result['ddG'] = result['∆∆G']
                        if '∆G_bound' in result and 'dG_bound' not in result:
                            result['dG_bound'] = result['∆G_bound']
                        if '∆G_unbound' in result and 'dG_unbound' not in result:
                            result['dG_unbound'] = result['∆G_unbound']
                        results_by_iteration[int(iteration)].append(result)
                except Exception as e:
                    logger.warning(f"Error evaluating pose {pose_path}: {e}")
                    continue
        
        # Clean up batch and force garbage collection to free memory
        del batch_df
        import gc
        gc.collect()
        
        logger.debug(f"Completed batch {batch_idx + 1}/{num_batches}, memory cleaned")
    
    # Convert to list of lists (one per iteration)
    num_combinations = len(all_warmup_combinations)
    warmup_results = [results_by_iteration[i] for i in range(num_combinations)]
    
    # Clean up large objects
    del all_products
    if 'placements_df' in locals():
        del placements_df
    del all_warmup_combinations
    del combination_metadata
    del results_by_iteration
    import gc
    gc.collect()
    
    # Save results incrementally
    try:
        save_results_incrementally()
    except Exception as e:
        logger.warning(f"Error saving warmup results: {e}")
    
    logger.info(f"Warmup complete: {sum(len(r) for r in warmup_results)} successful evaluations from {num_combinations} combinations")
    
    return warmup_results


def _run_ts_iteration(iteration: int,
                      selected_reagents_per_position: List[List[str]],
                      reaction_smarts: str,
                      scaffold: str,
                      output_dir: str,
                      route_uuid: str,
                      atom_diff_min: int,
                      atom_diff_max: int,
                      fitter: SlipperFitter,
                      evaluator,
                      base_reactant_mols: Dict[int, Chem.Mol],
                      reaction_name: str,
                      is_warmup: bool = False) -> List[Dict]:
    """
    Run a single TS iteration.
    
    Args:
        iteration: Iteration number
        selected_reagents_per_position: List of selected reagent lists, one per reactant position
        reaction_smarts: Reaction SMARTS string
        scaffold: Scaffold SMILES
        output_dir: Output directory
        route_uuid: Route UUID
        atom_diff_min: Minimum atom difference
        atom_diff_max: Maximum atom difference
        fitter: SlipperFitter instance (reused)
        evaluator: Evaluator instance
        is_warmup: Whether this is a warmup iteration
        
    Returns:
        List of result dictionaries
    """
    import gc
    # Import here to avoid circular import
    from syndirella.sampling_methods.ts_rws.minimal_library import create_minimal_library
    
    iteration_results = []
    
    try:
        # Create minimal library with selected reagents
        # base_reactant_mols will be extracted automatically from reagent_lists if not provided
        temp_library = create_minimal_library(
            reagent_lists=selected_reagents_per_position,
            reaction_smarts=reaction_smarts,
            scaffold_smiles=scaffold,
            output_dir=output_dir,
            route_uuid=route_uuid,
            atom_diff_min=atom_diff_min,
            atom_diff_max=atom_diff_max,
            reaction_name=reaction_name,
            base_reactant_mols=base_reactant_mols  # Pass through to use molecules from reagent files if available
        )
        
        # Generate products using SlipperSynthesizer
        # Skip filtering since reagents are already filtered before TS sampling
        synthesizer = SlipperSynthesizer(
            library=temp_library,
            output_dir=output_dir,
            skip_filtering=True
        )
        products_df = synthesizer.get_products()
        
        if products_df.empty:
            logger.warning(f"Iteration {iteration}: No products generated")
            return []
        
        # Place products using SlipperFitter (reuse instance)
        iteration_output_dir = os.path.join(output_dir, f'iteration_{iteration}')
        fitter.output_dir = iteration_output_dir
        fitter.final_products = products_df
        fitter.final_products_pkl_path = None
        fitter.final_products_csv_path = None
        
        placements_df = fitter.fit_products()
        
        if placements_df.empty:
            logger.warning(f"Iteration {iteration}: No products placed")
            return []
        
        # Extract reactant SMILES from selected_reagents_per_position as default
        # selected_reagents_per_position is a list of lists, one per reactant position
        default_r1_smiles = selected_reagents_per_position[0][0] if len(selected_reagents_per_position) > 0 and len(selected_reagents_per_position[0]) > 0 else ''
        default_r2_smiles = selected_reagents_per_position[1][0] if len(selected_reagents_per_position) > 1 and len(selected_reagents_per_position[1]) > 0 else ''
        
        # Evaluate products
        for idx, row in placements_df.iterrows():
            pose_path = row.get('path_to_mol')
            
            # Check if pose_path is valid
            if pose_path is None or (isinstance(pose_path, float) and np.isnan(pose_path)):
                logger.debug(f"Iteration {iteration}, product {row.get('name', 'unknown')}: pose_path is None or NaN")
                continue
            
            # Convert to string if needed and check if it's a valid path
            if not isinstance(pose_path, (str, os.PathLike)):
                logger.warning(f"Iteration {iteration}, product {row.get('name', 'unknown')}: pose_path has invalid type: {type(pose_path)}")
                continue
            
            pose_path = str(pose_path)
            
            if not os.path.exists(pose_path):
                logger.debug(f"Iteration {iteration}, product {row.get('name', 'unknown')}: pose file not found: {pose_path}")
                continue
            
            if not os.access(pose_path, os.R_OK):
                logger.warning(f"Iteration {iteration}, product {row.get('name', 'unknown')}: pose file not readable: {pose_path}")
                continue
            
            try:
                # Get product SMILES for compound registration
                product_smiles = row.get('smiles', '')
                if not product_smiles:
                    logger.debug(f"Iteration {iteration}, product {row.get('name', 'unknown')}: missing SMILES")
                
                # Extract ddG and RMSD for combined scoring (used by CombinedScoreEvaluator)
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
                    fitter is not None and 
                    hasattr(fitter, 'use_fragmenstein_interactions') and 
                    fitter.use_fragmenstein_interactions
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
                if len(iteration_results) < 3:
                    if use_fragmenstein_interactions:
                        logger.info(f"[use_fragmenstein_interactions] TS iteration {iteration}: Using Fragmenstein interactions")
                        if n_interactions_from_fragmenstein is not None:
                            logger.info(f"[use_fragmenstein_interactions]   n_interactions={n_interactions_from_fragmenstein} (from Fragmenstein)")
                        else:
                            logger.warning(f"[use_fragmenstein_interactions]   n_interactions not found in row, falling back to HIPPO")
                    else:
                        logger.debug(f"[use_fragmenstein_interactions] TS iteration {iteration}: Using HIPPO interactions (use_fragmenstein_interactions=False)")
                
                # Evaluate pose
                # If using Fragmenstein interactions, pass n_interactions directly and skip pose path
                if use_fragmenstein_interactions and n_interactions_from_fragmenstein is not None:
                    # Use Fragmenstein interactions - pass None for pose_path to skip HIPPO registration
                    if len(iteration_results) < 3:
                        logger.info(f"[use_fragmenstein_interactions] TS iteration {iteration}: Skipping HIPPO pose registration, using n_interactions={n_interactions_from_fragmenstein}")
                    score = evaluator.evaluate(
                        None,  # Skip pose path when using Fragmenstein interactions
                        smiles=product_smiles, 
                        iteration=iteration,
                        ddG=ddG_value,
                        rmsd=rmsd_value,
                        n_interactions=n_interactions_from_fragmenstein,
                        LE=LE_value,
                        n_heavy_atoms=n_heavy_atoms_value
                    )
                else:
                    # Use HIPPO interactions - normal flow
                    score = evaluator.evaluate(
                        pose_path, 
                        smiles=product_smiles, 
                        iteration=iteration,
                        ddG=ddG_value,
                        rmsd=rmsd_value,
                        LE=LE_value,
                        n_heavy_atoms=n_heavy_atoms_value
                    )
                if not np.isnan(score):
                    # Generate InChI key from product SMILES
                    inchi_key = None
                    if product_smiles:
                        try:
                            inchi_key = fairy.generate_inchi_ID(product_smiles, isomeric=False)
                        except Exception as e:
                            logger.debug(f"Iteration {iteration}: Could not generate InChI key for {product_smiles}: {e}")
                    
                    # Get reactant SMILES from row if available, otherwise use default from selected_reagents_per_position
                    r1_smiles = row.get('r1_smiles', default_r1_smiles)
                    r2_smiles = row.get('r2_smiles', default_r2_smiles)
                    
                    # Start with all columns from the row (includes all Fragmenstein data)
                    result = row.to_dict()
                    
                    # Convert non-serializable objects to strings (e.g., RDKit Mol objects)
                    for key, value in result.items():
                        if value is not None and not isinstance(value, (str, int, float, bool, list, dict)) and not pd.isna(value):
                            try:
                                # Try to convert to string representation
                                result[key] = str(value)
                            except Exception:
                                # If conversion fails, set to empty string
                                result[key] = ''
                    
                    # Add/override with our specific fields
                    result.update({
                        'iteration': iteration,
                        'is_warmup': is_warmup,
                        'product_name': row.get('name', ''),
                        'product_smiles': product_smiles,
                        'inchi_key': inchi_key,
                        'r1_smiles': r1_smiles,
                        'r2_smiles': r2_smiles,
                        'pose_path': pose_path,
                        'score': score,
                        'timestamp': datetime.now().isoformat()
                    })
                    
                    # Ensure standard column names (some may use different symbols)
                    # Keep both original and standard names for compatibility
                    if '∆∆G' in result and 'ddG' not in result:
                        result['ddG'] = result['∆∆G']
                    if '∆G_bound' in result and 'dG_bound' not in result:
                        result['dG_bound'] = result['∆G_bound']
                    if '∆G_unbound' in result and 'dG_unbound' not in result:
                        result['dG_unbound'] = result['∆G_unbound']
                    iteration_results.append(result)
                else:
                    logger.debug(f"Iteration {iteration}, product {row.get('name', 'unknown')}: evaluation returned NaN")
            except Exception as e:
                logger.warning(f"Iteration {iteration}, product {row.get('name', 'unknown')}: Error evaluating pose {pose_path}: {e}")
                import traceback
                logger.debug(traceback.format_exc())
                continue
        
        # Clean up temporary objects aggressively
        if 'temp_library' in locals():
            del temp_library
        if 'synthesizer' in locals():
            del synthesizer
        if 'products_df' in locals():
            del products_df
        if 'placements_df' in locals():
            del placements_df
        if 'iteration_results' in locals() and len(iteration_results) == 0:
            # Clear empty results list
            iteration_results.clear()
        
        # Periodic garbage collection (every iteration for TS mode to prevent OOM)
        gc.collect()
        
    except Exception as e:
        logger.error(f"Error in TS iteration {iteration}: {e}")
        import traceback
        logger.debug(traceback.format_exc())
    
    return iteration_results


def _load_reagents_from_files(reagent_file_list: List[str], reaction_name: str) -> Optional[Tuple[Dict[int, pd.DataFrame], Dict[int, Chem.Mol]]]:
    """
    Load reagents from pickle files specified in reagent_file_list.
    
        Supported reagent DataFrame schemas:
        - TS/RWS native: columns like 'r1_smiles', 'r2_smiles' and reaction booleans
            like 'r1_Amidation', 'r2_Amidation'.
        - Surrogate/candmatch style: generic columns like 'name' and 'smiles'.

        Reactant index is inferred from the filename (supports patterns like
        '_r1_', '_r1', '-r1', '_r2', etc.). The filename MUST contain the reactant
        index; a ValueError is raised if it cannot be determined.
    
    Args:
        reagent_file_list: List of paths to pickle files containing reagent DataFrames
        reaction_name: Name of reaction (e.g., 'Amidation') to find boolean columns
        
    Returns:
        Tuple of (reagent_dataframes, base_reactant_mols) where:
        - reagent_dataframes: Dict[int, pd.DataFrame] mapping reactant index to DataFrame
        - base_reactant_mols: Dict[int, Chem.Mol] mapping reactant index to base reactant molecule
        Returns None if loading fails
    """
    try:
        from rdkit import Chem
        from pathlib import Path
        import gzip
        import pickle
        import re

        def _strip_known_extensions(filename: str) -> str:
            lower = filename.lower()
            for suffix in (".pkl.gz", ".pickle.gz", ".pkl", ".pickle", ".gz"):
                if lower.endswith(suffix):
                    return filename[: -len(suffix)]
            return filename

        def _infer_reactant_index(file_path: str) -> int:
            filename = Path(file_path).name
            core = _strip_known_extensions(filename)
            match = re.search(r"(?:^|[_-])r(\d+)(?:$|[_-])", core)
            if match is not None:
                return int(match.group(1))
            raise ValueError(
                f"Could not infer reactant index (r1/r2/...) from filename '{file_path}'. "
                "Rename the file so it contains '_r1', '_r2', '-r1', '-r2', etc."
            )

        def _find_smiles_column(df: pd.DataFrame, reactant_index: int) -> Optional[str]:
            expected_col = f"r{reactant_index}_smiles"
            if expected_col in df.columns:
                return expected_col

            lower_to_original = {str(col).lower(): col for col in df.columns}
            if expected_col.lower() in lower_to_original:
                return str(lower_to_original[expected_col.lower()])
            if "smiles" in df.columns:
                return "smiles"
            if "smiles" in lower_to_original:
                return str(lower_to_original["smiles"])

            suffix_matches = [col for col in df.columns if str(col).lower().endswith("_smiles")]
            if len(suffix_matches) == 1:
                return str(suffix_matches[0])

            contains_matches = [col for col in df.columns if "smiles" in str(col).lower()]
            if len(contains_matches) == 1:
                return str(contains_matches[0])

            if len(contains_matches) > 1:
                logger.warning(
                    "Multiple SMILES-like columns found for r%d (%s); using first column: %s",
                    reactant_index,
                    [str(col) for col in contains_matches],
                    contains_matches[0],
                )
                return str(contains_matches[0])

            return None
        
        reagent_dataframes = {}  # Dict[int, pd.DataFrame] mapping reactant index to DataFrame
        base_reactant_mols = {}  # Dict[int, Chem.Mol] mapping index to base molecule
        
        for file_path in reagent_file_list:
            pkl_path = Path(file_path)
            if not pkl_path.exists():
                logger.warning(f"Reagent file not found: {file_path}")
                continue

            reactant_index = _infer_reactant_index(file_path)
            
            # Load pickle file (handles both .pkl and .pkl.gz)
            try:
                if file_path.endswith('.gz'):
                    with gzip.open(file_path, 'rb') as f:
                        df = pickle.load(f)
                else:
                    df = pd.read_pickle(file_path)
            except Exception as e:
                logger.error(f"Failed to load reagent file {file_path}: {e}")
                continue

            if not isinstance(df, pd.DataFrame):
                logger.warning(f"Reagent file {file_path} did not contain a pandas DataFrame")
                continue
            
            if df.empty:
                logger.warning(f"Reagent file {file_path} is empty")
                continue

            # Normalize to TS/RWS-expected schema while preserving original columns.
            smiles_col = _find_smiles_column(df, reactant_index)
            if smiles_col is None:
                logger.warning(
                    "No SMILES column found for r%d in %s; skipping file",
                    reactant_index,
                    file_path,
                )
                continue

            expected_smiles_col = f"r{reactant_index}_smiles"
            if smiles_col != expected_smiles_col:
                df = df.copy()
                df[expected_smiles_col] = df[smiles_col]

            own_reaction_col = f"r{reactant_index}_{reaction_name}"
            if own_reaction_col not in df.columns:
                if expected_smiles_col in df.columns:
                    logger.info(
                        "Column %s missing in %s; defaulting to TRUE for all rows",
                        own_reaction_col,
                        file_path,
                    )
                    df[own_reaction_col] = True
            
            # Store DataFrame for this reactant position
            if reactant_index in reagent_dataframes:
                # Concatenate if multiple files for same reactant position
                reagent_dataframes[reactant_index] = pd.concat([reagent_dataframes[reactant_index], df], ignore_index=True)
            else:
                reagent_dataframes[reactant_index] = df.copy()
            
            logger.info(f"Loaded DataFrame for r{reactant_index} from {file_path}: {len(df)} rows")
        
        # Remove duplicates from each DataFrame
        for reactant_index, df in reagent_dataframes.items():
            # Ensure missing cross-reactant selectivity columns default to False.
            for other_index in reagent_dataframes.keys():
                if other_index == reactant_index:
                    continue
                other_col = f"r{other_index}_{reaction_name}"
                if other_col not in df.columns:
                    df[other_col] = False

            initial_len = len(df)
            reagent_dataframes[reactant_index] = df.drop_duplicates().reset_index(drop=True)
            final_len = len(reagent_dataframes[reactant_index])
            if initial_len != final_len:
                logger.info(f"Removed {initial_len - final_len} duplicate rows from r{reactant_index} DataFrame")
        
        logger.info(f"Successfully loaded reagent DataFrames for reactant indices: {sorted(reagent_dataframes.keys())}")
        return reagent_dataframes, base_reactant_mols
        
    except ValueError:
        raise
    except Exception as e:
        logger.error(f"Error loading reagents from files: {e}")
        import traceback
        logger.debug(traceback.format_exc())
        return None
