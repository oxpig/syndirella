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
from syndirella.sampling_methods import placement
from syndirella.sampling_methods.budget import describe_cost, resolve_budget
from syndirella.sampling_methods.warmup import (
    DEFAULT_WARMUP_MATRIX_ROUNDS,
    estimate_warmup_cost,
    matrix_warmup_round,
    warmup_cost_detail,
)
from syndirella.sampling_methods.reagent_utils import (
    get_base_reactant_mols_from_library,
    get_reagent_lists_from_library,
)

logger = logging.getLogger(__name__)

# How many picks the acquisition loop may attempt per unit of budget before it
# gives up. The budget counts products scored, and a pick can score nothing
# (its product falls outside the atom-difference window), so attempts have to
# be allowed to exceed the budget -- but not without limit.
ACQUISITION_ATTEMPT_MULTIPLIER = 10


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
                    budget: Optional[float] = None,
                    warmup_matrix_rounds: Optional[int] = None,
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
        num_iterations: Budget for the acquisition loop, counted as products
            SCORED (not picks attempted), to match surrogate AL. Ignored when
            budget is given. A pick whose product falls outside the
            atom-difference window scores nothing and does not consume it; the
            loop attempts at most ACQUISITION_ATTEMPT_MULTIPLIER picks per unit
            of budget before giving up.
        budget: --budget, as a fraction of the product space or an absolute
            number of products. Overrides num_iterations once the reagent
            lists are known, since the space size is unknown before then.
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
    if budget is None:
        logger.info(f"Running TS pipeline with {num_iterations} iterations")
    else:
        # The real figure needs the product space, which is not loaded yet.
        logger.info(f"Running TS pipeline with a budget of {budget} (resolved below)")
    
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
            # A named evaluator that will not import or construct is a
            # configuration error: it fails identically on every retry, so
            # returning an empty frame means the run scores nothing and still
            # reports success.
            raise ValueError(
                f"Could not load the evaluator '{evaluator_class_name}' for Thompson "
                f"sampling: {e}. Check the name against the classes in "
                f"syndirella.sampling_methods.evaluators, and that its arguments are "
                f"the ones it expects."
            ) from e

    if evaluator is None:
        # Previously this logged "TS pipeline is a placeholder implementation"
        # and returned an empty frame. There is nothing placeholder about it --
        # the pipeline is real and simply cannot score without an evaluator, so
        # say that and stop.
        raise ValueError(
            "Thompson sampling needs a pose evaluator and none was given. "
            "Pass --sampling ts, which builds one, or name "
            "pose_evaluator_class_name in a --ts_config."
        )
    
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
            logger.info("Deriving reagents from the library's analogues")
            reagent_lists = get_reagent_lists_from_library(library)
            if reagent_lists is None:
                logger.error(
                    "Could not derive reagent lists from the library. Thompson "
                    "sampling needs either a library whose database search found "
                    "analogues for both reactants, or explicit --r1_file/--r2_file."
                )
                return pd.DataFrame()
            if base_reactant_mols is None:
                base_reactant_mols = get_base_reactant_mols_from_library(library)
    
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
    
    num_components = len(reagent_lists)

    # Warmup is matrix warmup, the rule surrogate AL uses: rounds * widest side.
    # It is sized by warmup_matrix_rounds, the same config key and the same
    # default (3), so `--sampling ts` and `--sampling surrogate-al` charge the
    # same warmup on the same space. `num_warmup` sized the old
    # trials-per-reagent rule and no longer sizes anything; the caller warns if
    # a config still sets it.
    rounds = int(warmup_matrix_rounds) if warmup_matrix_rounds else DEFAULT_WARMUP_MATRIX_ROUNDS
    total_warmup_iterations = estimate_warmup_cost(reagent_lists, rounds)

    # The size of the product space is only knowable here, so --budget is
    # resolved here. Before this fix num_iterations came from
    # ts_rws_num_iterations (default 1000) and --budget was read only by the
    # surrogate path, so `--sampling ts --budget 0.05` scored 1000 products
    # whatever the space held.
    n_total = 1
    for rl in reagent_lists:
        n_total *= len(rl)
    if budget is not None:
        num_iterations = resolve_budget(budget, n_total)
    logger.info(
        describe_cost(
            num_iterations,
            total_warmup_iterations,
            n_total,
            warmup_cost_detail(reagent_lists, rounds),
        )
    )
    if total_warmup_iterations > num_iterations:
        logger.warning(
            "Warmup (about %d evaluations) costs more than the acquisition budget "
            "(%d) on this reactant space. Lower --warmup_rounds, or raise "
            "--budget, if you would rather spend the placements on acquisition.",
            total_warmup_iterations, num_iterations,
        )
    logger.info(
        f"Starting TS iterations: warmup + {num_iterations} scored products "
        f"from acquisition"
    )
    logger.info(f"Each iteration evaluates 1 product (1 reagent from each position)")
    
    logger.info(f"Warmup configuration (matrix warmup, as in surrogate AL):")
    logger.info(f"  - Rounds: {rounds}")
    logger.info(f"  - Number of components: {num_components}")
    for i, reagent_list in enumerate(reagent_lists):
        logger.info(f"  - Component {i+1}: {len(reagent_list)} reagents")
    logger.info(f"  - Total warmup iterations: {total_warmup_iterations}")
    logger.info(f"  - Acquisition budget: {num_iterations} scored product(s)")
    # Not a total: the budget counts products scored, and a pick can score
    # nothing, so acquisition may attempt more picks than the budget. Promising
    # a single figure here would understate a run that has to work for its
    # budget, so state the floor and the ceiling.
    logger.info(
        f"  - Placements: at least {total_warmup_iterations + num_iterations}, "
        f"up to {total_warmup_iterations + num_iterations * ACQUISITION_ATTEMPT_MULTIPLIER} "
        f"if most acquisition picks score nothing"
    )
    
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
    warmup_results, warmup_pairs = _precalculate_warmup_products(
        reagent_lists=reagent_lists,
        warmup_matrix_rounds=rounds,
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
    
    # Process results and track scores. A matrix warmup iteration is a *pair*,
    # so its score is evidence about both reagents and is credited to each --
    # the same thing surrogate AL does when it trains both side models on one
    # observed score. The old loop walked components separately because each
    # iteration then varied one reagent against a random partner.
    warmup_iteration = 0
    for warmup_iteration, (r1_smi, r2_smi) in enumerate(warmup_pairs):
        if warmup_iteration >= len(warmup_results):
            break
        iteration_results = warmup_results[warmup_iteration]
        if not iteration_results:
            continue
        all_results.extend(iteration_results)
        for result in iteration_results:
            score = result.get('score')
            if score is not None and np.isfinite(score):
                all_warmup_scores.append(score)
                reagent_scores[0][r1_smi].append(score)
                if num_components > 1:
                    reagent_scores[1][r2_smi].append(score)
                if warmup_iteration % 10 == 0 or warmup_iteration < 5:
                    logger.info(
                        f"Warmup pair {warmup_iteration}/{len(warmup_pairs)}: "
                        f"score={score:.4f}"
                    )
    warmup_iteration = len(warmup_pairs)
    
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
    
    # The budget counts products that were actually SCORED, not picks attempted.
    # Surrogate AL already works this way (loop.py: while len(evaluated_products)
    # < max_products), and the paper compares the two methods at the same budget,
    # so they have to mean the same thing. A pick whose product falls outside the
    # atom-difference window scores nothing and must not consume budget.
    # max_attempts stops a largely unproductive space from looping forever.
    max_attempts = num_iterations * ACQUISITION_ATTEMPT_MULTIPLIER
    n_scored_acquisition = 0
    iteration = -1
    while n_scored_acquisition < num_iterations and iteration + 1 < max_attempts:
        iteration += 1
        logger.info(
            f"TS iteration {iteration + 1} "
            f"(scored {n_scored_acquisition}/{num_iterations})"
        )
        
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
                    # This product was scored, so it is what the budget counts.
                    n_scored_acquisition += 1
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
    
    placement.report_scored_fraction(
        n_scored_acquisition, iteration + 1,
        context="Acquisition picks", log=logger,
    )
    if n_scored_acquisition < num_iterations:
        logger.warning(
            "Acquisition stopped at %d scored product(s), short of the budget of "
            "%d, after %d picks (the attempt cap is %dx the budget). Sampling "
            "does not apply the atom-difference window, so the picks that scored "
            "nothing failed to form a product under the reaction SMARTS or failed "
            "to place. Check the reaction is right for these reagents, or lower "
            "--budget.",
            n_scored_acquisition, num_iterations, iteration + 1,
            ACQUISITION_ATTEMPT_MULTIPLIER,
        )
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
                                  warmup_matrix_rounds: int,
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
                                  evaluation_batch_size: int = 200
                                  ) -> Tuple[List[List[Dict]], List[Tuple[str, str]]]:
    """
    Precalculate all warmup product combinations upfront, then place and evaluate them in batches.
    
    Args:
        reagent_lists: List of reagent lists, one per reactant position
        warmup_matrix_rounds: Rounds of matrix warmup. Each round costs about
            max(n_r1, n_r2) evaluations -- the same rule surrogate AL uses.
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
        (results, pairs): result dictionaries per warmup iteration, and the
        (r1, r2) pair each iteration placed. The caller needs the pairs to
        credit a pair's score to both of its reagents.
    """
    # Warmup pairing goes through sampling_methods.warmup, which uses the stdlib
    # random module. ts_main still sets its seed *after* warmup (see below), so
    # warmup stays as unseeded as it was.
    
    num_components = len(reagent_lists)
    all_warmup_combinations = []
    combination_to_iteration = {}  # Map combination to iteration number

    # Matrix warmup, the same rule surrogate AL uses: shuffle both columns,
    # cycle the shorter up to the longer, zip. Costs rounds * max(n_r1, n_r2).
    #
    # This replaces "num_warmup trials for every reagent in every component",
    # which cost num_warmup * (n_r1 + n_r2). On a lopsided space the two
    # diverge badly: on the 35 x 2278 validation target the old rule charged
    # 11,565 warmup placements against an acquisition budget of 3,986, so most
    # of a run went on warmup -- and a --budget meant something different
    # depending on which sampler you asked for.
    #
    # Duplicate pairs across rounds are dropped: on a narrow side that repeats
    # every round, re-placing the same product teaches nothing.
    warmup_iteration = 0
    warmup_pairs: List[Tuple[str, str]] = []
    seen_pairs = set()
    for _round in range(int(warmup_matrix_rounds)):
        for r1_smi, r2_smi in matrix_warmup_round(*reagent_lists[:2]):
            if (r1_smi, r2_smi) in seen_pairs:
                continue
            seen_pairs.add((r1_smi, r2_smi))
            warmup_pairs.append((r1_smi, r2_smi))
            all_warmup_combinations.append([[r1_smi], [r2_smi]])
            combination_to_iteration[len(all_warmup_combinations) - 1] = warmup_iteration
            warmup_iteration += 1
    
    logger.info(f"Generated {len(all_warmup_combinations)} warmup combinations. Generating products...")

    # Carry the combination's identity through placement, so a pose can be
    # traced back to the reagents and the warmup iteration that produced it.
    extra_columns = []
    for combo_idx, positions in enumerate(all_warmup_combinations):
        default_r1 = positions[0][0] if len(positions) > 0 and len(positions[0]) > 0 else ''
        default_r2 = positions[1][0] if len(positions) > 1 and len(positions[1]) > 0 else ''
        extra_columns.append({
            '_iteration': combination_to_iteration[combo_idx],
            '_default_r1': default_r1,
            '_default_r2': default_r2,
        })

    all_products = placement.enumerate_products_for_pairs(
        all_warmup_combinations,
        reaction_smarts=reaction_smarts,
        scaffold=scaffold,
        output_dir=output_dir,
        route_uuid=route_uuid,
        atom_diff_min=atom_diff_min,
        atom_diff_max=atom_diff_max,
        reaction_name=reaction_name,
        base_reactant_mols=base_reactant_mols,
        tag='warmup',
        index_column='_combo_idx',
        extra_columns=extra_columns,
    )

    if all_products is None:
        logger.warning("No products generated for warmup")
        return [[] for _ in range(len(all_warmup_combinations))], warmup_pairs

    logger.info(f"Generated {len(all_products)} total products from "
                f"{all_products['_combo_idx'].nunique()} combinations. "
                f"Placing all products in parallel...")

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
        return [[] for _ in range(len(all_warmup_combinations))], warmup_pairs
    
    if placements_df.empty:
        logger.warning("No products placed during warmup")
        return [[] for _ in range(len(all_warmup_combinations))], warmup_pairs
    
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
            pose_path = placement.resolve_pose_path(row, warmup_output_dir)
            if pose_path is None:
                continue
            try:
                combo_idx = row.get('_combo_idx')
                iteration = int(row.get('_iteration', combination_to_iteration.get(combo_idx, 0)))

                score = placement.evaluate_pose(
                    row, evaluator, pose_path=pose_path, iteration=iteration
                )

                if score is None or np.isnan(score):
                    continue

                results_by_iteration[iteration].append(
                    placement.build_result_record(
                        row,
                        iteration=iteration,
                        score=score,
                        pose_path=pose_path,
                        is_warmup=True,
                        default_r1=row.get('_default_r1', ''),
                        default_r2=row.get('_default_r2', ''),
                    )
                )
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

    # This loop had no tally of its own. The run that scored nothing produced
    # 2,576 identical per-pose warnings and no summary, so the collapse was
    # only visible by counting warnings in a 76,000-line log.
    placement.report_scored_fraction(
        sum(len(r) for r in warmup_results),
        total_placements,
        context="Warmup poses",
        log=logger,
    )
    
    # Clean up large objects
    del all_products
    if 'placements_df' in locals():
        del placements_df
    del all_warmup_combinations
    del results_by_iteration
    import gc
    gc.collect()
    
    # Save results incrementally
    try:
        save_results_incrementally()
    except Exception as e:
        logger.warning(f"Error saving warmup results: {e}")
    
    logger.info(f"Warmup complete: {sum(len(r) for r in warmup_results)} successful evaluations from {num_combinations} combinations")
    
    return warmup_results, warmup_pairs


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

    iteration_results = []

    try:
        products_df = placement.enumerate_products_for_pairs(
            [selected_reagents_per_position],
            reaction_smarts=reaction_smarts,
            scaffold=scaffold,
            output_dir=output_dir,
            route_uuid=route_uuid,
            atom_diff_min=atom_diff_min,
            atom_diff_max=atom_diff_max,
            reaction_name=reaction_name,
            base_reactant_mols=base_reactant_mols,
            # Each iteration places into a directory of its own, so product
            # names need no disambiguating suffix.
            tag=None,
        )

        if products_df is None or products_df.empty:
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

        # Fragmenstein can count interactions itself; when it has, the
        # evaluators take that count instead of registering the pose with HIPPO.
        use_fragmenstein_interactions = bool(
            fitter is not None
            and getattr(fitter, 'use_fragmenstein_interactions', False)
        )
        if use_fragmenstein_interactions:
            logger.info(f"TS iteration {iteration}: using Fragmenstein interactions")

        # Evaluate products
        for idx, row in placements_df.iterrows():
            pose_path = placement.resolve_pose_path(row, iteration_output_dir)
            if pose_path is None:
                continue

            try:
                score = placement.evaluate_pose(
                    row,
                    evaluator,
                    pose_path=pose_path,
                    iteration=iteration,
                    use_fragmenstein_interactions=use_fragmenstein_interactions,
                )

                if score is None or np.isnan(score):
                    logger.debug(f"Iteration {iteration}, product {row.get('name', 'unknown')}: evaluation returned NaN")
                    continue

                iteration_results.append(
                    placement.build_result_record(
                        row,
                        iteration=iteration,
                        score=score,
                        pose_path=pose_path,
                        is_warmup=is_warmup,
                        default_r1=default_r1_smiles,
                        default_r2=default_r2_smiles,
                    )
                )
            except Exception as e:
                logger.warning(f"Iteration {iteration}, product {row.get('name', 'unknown')}: Error evaluating pose {pose_path}: {e}")
                import traceback
                logger.debug(traceback.format_exc())
                continue

        # Clean up temporary objects aggressively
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
