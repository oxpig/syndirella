#!/usr/bin/env python3
"""
Pipeline integration for TS/RWS in syndirella.
"""

import logging
import pandas as pd
from typing import Dict, Optional, List

from rdkit import Chem

logger = logging.getLogger(__name__)


def get_reaction_smarts_from_library(library) -> Optional[str]:
    """
    Extract reaction SMARTS from a Library object.
    
    Args:
        library: Library object containing reaction information
        
    Returns:
        SMARTS string or None if not available
    """
    try:
        if hasattr(library, 'reaction') and hasattr(library.reaction, 'reaction_name'):
            reaction_name = library.reaction.reaction_name
            if hasattr(library.reaction, 'smarts_handler'):
                smarts_handler = library.reaction.smarts_handler
                if hasattr(smarts_handler, 'reaction_smarts'):
                    reaction_smarts = smarts_handler.reaction_smarts
                    if reaction_name in reaction_smarts:
                        # Extract SMARTS from the reaction pattern
                        # This is a simplified version - may need adjustment based on actual structure
                        return reaction_smarts[reaction_name]
    except Exception as e:
        logger.warning(f"Could not extract reaction SMARTS: {e}")
    
    return None



def get_reagent_lists_from_library(library) -> Optional[List[List[str]]]:
    """
    Extract per-position reagent SMILES from a Library's analogue frames.

    This is the step ts_main never had: it carried a "TODO: Extract reagents
    from library object" placeholder that returned an empty list, so the
    integrated sampling path could only ever work from explicit reagent files.
    The analogues the pipeline already found by database search live in
    library.analogues_dataframes, keyed 'r1', 'r2', ... with a '<prefix>_smiles'
    column.

    Returns one SMILES list per reactant position, or None if the library has no
    usable analogues.
    """
    frames = getattr(library, "analogues_dataframes", None)
    if not frames:
        logger.warning("Library has no analogues_dataframes; cannot derive reagent lists.")
        return None

    reagent_lists: List[List[str]] = []
    for prefix in sorted(frames.keys()):
        entry = frames[prefix]
        df = entry[0] if isinstance(entry, tuple) else entry
        column = f"{prefix}_smiles"
        if df is None or column not in getattr(df, "columns", []):
            logger.warning("Library analogues for %s have no %s column.", prefix, column)
            return None
        smiles = df[column].dropna().astype(str).unique().tolist()
        if not smiles:
            logger.warning("Library analogues for %s are empty.", prefix)
            return None
        reagent_lists.append(smiles)

    if len(reagent_lists) != 2:
        logger.warning(
            "Reactant-space sampling expects 2 reactant positions, library has %d.",
            len(reagent_lists),
        )
        return None
    return reagent_lists


def get_base_reactant_mols_from_library(library) -> Dict[int, Chem.Mol]:
    """The library's original reactants, 1-indexed as create_minimal_library expects."""
    reactants = getattr(getattr(library, "reaction", None), "reactants", None) or []
    return {i + 1: mol for i, mol in enumerate(reactants) if mol is not None}


def _write_reactant_list_json(path: str, series_id: str,
                              reagent_lists: List[List[str]]) -> str:
    """Write reagent lists in the schema the surrogate loop reads."""
    import json
    import os

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "series": [
            {
                "series_id": series_id,
                "r1_smiles": reagent_lists[0],
                "r2_smiles": reagent_lists[1],
            }
        ]
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return path


def _run_surrogate_al_for_single_step(
    library,
    reaction_smarts: str,
    scaffold: str,
    template_path: str,
    hits_path: str,
    hits_names: List[str],
    output_dir: str,
    route_uuid: str,
    atom_diff_min: int,
    atom_diff_max: int,
    num_warmup: int,
    scaffold_placements,
    ts_config_dict: Optional[Dict],
) -> pd.DataFrame:
    """
    Run surrogate active learning on a single-step route, scoring by real placement.

    The surrogate loop reads a config file, so this writes one into the output
    directory alongside the reagent lists it references -- which doubles as a
    record of the run. The PlacementEvaluator itself is built here and handed to
    the loop directly, because it holds RDKit molecules and scaffold placements
    that have no JSON representation.
    """
    import json
    import os

    from syndirella.sampling_methods.evaluators import PlacementEvaluator
    from syndirella.sampling_methods.surrogate_al.loop import run_surrogate_al_pipeline

    cfg = dict(ts_config_dict or {})

    reagent_lists = get_reagent_lists_from_library(library)
    if reagent_lists is None:
        logger.warning("Could not derive reagent lists from the library; skipping surrogate AL.")
        return pd.DataFrame()

    reaction_name = getattr(getattr(library, "reaction", None), "reaction_name", "") or ""
    series_id = str(cfg.get("series_id") or route_uuid or "series")
    sampling_dir = os.path.join(output_dir, "surrogate_al")
    os.makedirs(sampling_dir, exist_ok=True)

    reactant_json = _write_reactant_list_json(
        os.path.join(sampling_dir, "reactant_lists.json"), series_id, reagent_lists
    )

    n_total = len(reagent_lists[0]) * len(reagent_lists[1])
    budget = cfg.get("max_products_to_evaluate")
    if budget is None:
        fraction = float(cfg.get("budget", 0.05))
        budget = max(1, int(round(fraction * n_total)))
    logger.info(
        "Surrogate AL over %d x %d = %d candidate products; budget %d (%.2f%%).",
        len(reagent_lists[0]), len(reagent_lists[1]), n_total, budget,
        100.0 * budget / n_total if n_total else 0.0,
    )

    results_filename = cfg.get("results_filename", "surrogate_al_results.csv")
    evaluator_arg = {
        "template_path": template_path,
        "hits_path": hits_path,
        "hits_names": list(hits_names or []),
        "scaffold": scaffold,
        "reaction_smarts": reaction_smarts,
        "reaction_name": reaction_name,
        "output_dir": sampling_dir,
        "route_uuid": route_uuid,
        "atom_diff_min": atom_diff_min,
        "atom_diff_max": atom_diff_max,
        "pose_evaluator_class_name": cfg.get("pose_evaluator_class_name", "CombinedScoreEvaluator"),
        "pose_evaluator_arg": cfg.get("pose_evaluator_arg", {}),
        "n_cores": cfg.get("n_cores"),
        "placement_chunk_size": cfg.get("placement_chunk_size"),
        "evaluation_batch_size": cfg.get("evaluation_batch_size", 200),
        "aggregate": cfg.get("aggregate", "max"),
        "fragmenstein_expand_isomers": cfg.get("fragmenstein_expand_isomers", False),
        "fragmenstein_use_interactions": cfg.get("fragmenstein_use_interactions", False),
        "fragmenstein_use_pyrosetta": cfg.get("fragmenstein_use_pyrosetta", False),
    }

    run_config = {
        "sampling_method": "surrogate_al",
        "surrogate_model": cfg.get("surrogate_model", "rf"),
        "training_mode": cfg.get("training_mode", "independent"),
        "num_warmup_trials": int(cfg.get("num_warmup_trials", max(1, num_warmup))),
        "max_products_to_evaluate": int(budget),
        "evaluator_class_name": "PlacementEvaluator",
        "evaluator_arg": evaluator_arg,
        "output": sampling_dir,
        "results_filename": results_filename,
        "series": [
            {
                "series_id": series_id,
                "reactant_list_json": reactant_json,
                "reaction_name": reaction_name,
                "reaction_smarts": reaction_smarts,
            }
        ],
    }
    for passthrough in ("epsilon", "batch_size", "batch_policy", "checkpoint",
                        "rws_cooling_schedule", "rws_gamma_0", "rws_gamma_min",
                        "rws_gamma_decay"):
        if passthrough in cfg:
            run_config[passthrough] = cfg[passthrough]

    config_path = os.path.join(sampling_dir, "surrogate_al_config.json")
    with open(config_path, "w", encoding="utf-8") as fh:
        json.dump(run_config, fh, indent=2)

    evaluator = PlacementEvaluator(
        dict(evaluator_arg,
             base_reactant_mols=get_base_reactant_mols_from_library(library),
             scaffold_placements=scaffold_placements)
    )

    run_surrogate_al_pipeline(config_path, evaluator=evaluator)

    results_path = os.path.join(sampling_dir, results_filename)
    if not os.path.isfile(results_path):
        logger.warning("Surrogate AL wrote no results to %s.", results_path)
        return pd.DataFrame()
    return pd.read_csv(results_path)


def run_ts_rws_pipeline_for_single_step(library,
                                        reaction_smarts: str,
                                        scaffold: str,
                                        template_path: str,
                                        hits_path: str,
                                        hits_names: list,
                                        output_dir: str,
                                        route_uuid: str,
                                        atom_diff_min: int,
                                        atom_diff_max: int,
                                        method: str = 'ts',
                                        num_iterations: int = 1000,
                                        num_warmup: int = 5,
                                        scaffold_placements: Optional[Dict] = None,
                                        score_metric: str = '∆G_bound',
                                        score_function: str = 'min',
                                        evaluator_class_name: Optional[str] = None,
                                        evaluator_arg: Optional[Dict] = None,
                                        reagent_file_list: Optional[List[str]] = None,
                                        ts_config_dict: Optional[Dict] = None) -> pd.DataFrame:
    """
    Run TS/RWS pipeline for a single-step route.
    
    This function performs iterative sampling of reagents and evaluates products
    using the specified method.
    
    Args:
        library: Library object containing reagents
        reaction_smarts: SMARTS string for the reaction
        scaffold: Scaffold SMILES string
        template_path: Path to template PDB file
        hits_path: Path to hits SDF file
        hits_names: List of hit names
        output_dir: Output directory
        route_uuid: Route UUID
        atom_diff_min: Minimum atom difference
        atom_diff_max: Maximum atom difference
        method: 'ts'
        num_iterations: Number of iterations to run
        num_warmup: Number of warmup iterations
        scaffold_placements: Dictionary of scaffold placements
        score_metric: Metric to use for scoring ('∆G_bound', '∆∆G', etc.)
        score_function: Function to apply to scores ('min', 'max', 'mean', etc.)
        
    Returns:
        DataFrame with results
    """
    try:
        from syndirella.sampling_methods.ts.ts_main import run_ts_pipeline
        
        logger.info(f"Running {method.upper()} pipeline for single-step route")
        
        if method.lower() == 'ts':
            results_df = run_ts_pipeline(
                library=library,
                reaction_smarts=reaction_smarts,
                scaffold=scaffold,
                template_path=template_path,
                hits_path=hits_path,
                hits_names=hits_names,
                output_dir=output_dir,
                route_uuid=route_uuid,
                atom_diff_min=atom_diff_min,
                atom_diff_max=atom_diff_max,
                num_iterations=num_iterations,
                num_warmup=num_warmup,
                scaffold_placements=scaffold_placements,
                score_metric=score_metric,
                score_function=score_function,
                evaluator_class_name=evaluator_class_name,
                evaluator_arg=evaluator_arg,
                reagent_file_list=reagent_file_list
            )
        elif method.lower() in ('surrogate_al', 'surrogate-al'):
            results_df = _run_surrogate_al_for_single_step(
                library=library,
                reaction_smarts=reaction_smarts,
                scaffold=scaffold,
                template_path=template_path,
                hits_path=hits_path,
                hits_names=hits_names,
                output_dir=output_dir,
                route_uuid=route_uuid,
                atom_diff_min=atom_diff_min,
                atom_diff_max=atom_diff_max,
                num_warmup=num_warmup,
                scaffold_placements=scaffold_placements,
                ts_config_dict=ts_config_dict,
            )
        else:
            raise ValueError(
                f"Unknown method: {method}. Must be 'ts' or 'surrogate_al'."
            )
        
        return results_df
        
    except ImportError as e:
        logger.error(f"Could not import TS/RWS modules: {e}")
        raise
    except Exception as e:
        logger.error(f"TS/RWS pipeline failed: {e}")
        raise
