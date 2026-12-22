#!/usr/bin/env python3
"""
Pipeline integration for TS/RWS in syndirella.
"""

import logging
import os

import pandas as pd
from typing import Any, Dict, Optional, List

from rdkit import Chem

from syndirella.sampling_methods.budget import budget_from_config, describe_cost
from syndirella.sampling_methods.warmup import DEFAULT_WARMUP_MATRIX_ROUNDS
from syndirella.sampling_methods.reagent_utils import (
    get_base_reactant_mols_from_library,
    get_reagent_lists_from_library,
)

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
        reaction = getattr(library, "reaction", None)
        reaction_name = getattr(reaction, "reaction_name", None)
        handler = getattr(reaction, "smarts_handler", None)
        if not (reaction_name and handler):
            return None

        # Prefer the SMIRKS text. smarts_handler.reaction_smarts holds compiled
        # ChemicalReaction objects, and returning one of those is what used to
        # break this path: it is not JSON serialisable, so writing the sampling
        # run config raised, and it cannot be passed back to ReactionFromSmarts
        # when each reactant combination is enumerated.
        as_text = getattr(handler, "reaction_smirks_str", None)
        if as_text and reaction_name in as_text:
            return as_text[reaction_name]

        # Older handlers keep only the compiled form; recover the text from it.
        compiled = getattr(handler, "reaction_smarts", None) or {}
        if reaction_name in compiled:
            from rdkit.Chem import rdChemReactions
            smirks = rdChemReactions.ReactionToSmarts(compiled[reaction_name])
            if smirks:
                logger.debug("Recovered SMIRKS for %s from the compiled reaction.", reaction_name)
                return smirks
    except Exception as e:
        logger.warning(f"Could not extract reaction SMARTS: {e}")

    return None



def _default_pose_evaluator(cfg: Dict[str, Any], *, template_path: str,
                            hits_path: str, hits_names) -> Dict[str, Any]:
    """
    Choose the pose evaluator for a from-scratch run, and say which was chosen.

    The manuscript scores sucos_x_cnnvs = fragments_sucos_joint * CNN_VS. SuCOS is
    pure RDKit and always available; CNN_VS comes from GNINA, which is a separate
    install and deliberately not a dependency of Syndirella. So a run gets the
    paper's full score when GNINA is installed and the fragment-overlap half of
    it when GNINA is missing -- loudly, because the two are different objectives
    and a reader comparing numbers to the paper needs to know which they ran.
    """
    configured = cfg.get("pose_evaluator_class_name")
    if configured:
        return {
            "pose_evaluator_class_name": configured,
            "pose_evaluator_arg": cfg.get("pose_evaluator_arg", {}),
        }

    from syndirella.sampling_methods import gnina as gnina_mod

    base_arg: Dict[str, Any] = {
        "hits_path": hits_path,
        "hits_names": list(hits_names or []),
        "reference": cfg.get("sucos_reference", "joint"),
    }

    gnina_path = gnina_mod.find_gnina(cfg.get("gnina_path"))
    if gnina_path is None:
        logger.warning(
            "=" * 72
            + "\nScoring poses by SuCOS alone (SucosEvaluator).\n\n"
            "GNINA was not found, so the CNN_VS term of the manuscript's score "
            "cannot be computed. The objective being optimised here is "
            "fragments_sucos_joint, the fragment-overlap half of the paper's "
            "sucos_x_cnnvs -- a different objective, so scores are NOT "
            "comparable to the published numbers.\n\n"
            "To score sucos_x_cnnvs as the paper did, install GNINA "
            "(https://github.com/gnina/gnina) and put it on your PATH or set "
            "GNINA_PATH=/path/to/gnina. It is a separate install because it is "
            "a large binary that wants a GPU.\n"
            + "=" * 72
        )
        return {
            "pose_evaluator_class_name": "SucosEvaluator",
            "pose_evaluator_arg": base_arg,
        }

    logger.info(
        "Found GNINA at %s; scoring poses by SuCOS x CNN_VS, the manuscript's objective.",
        gnina_path,
    )
    cnn_arg = dict(base_arg)
    cnn_arg.update({
        "template_path": template_path,
        "gnina_path": gnina_path,
        "cnn": cfg.get("cnn", "fast"),
        "cnn_scoring": cfg.get("cnn_scoring", "rescore"),
        "gnina_cpu_cores": cfg.get("gnina_cpu_cores", 1),
        "gnina_no_gpu": cfg.get("gnina_no_gpu", False),
        "gnina_timeout": cfg.get("gnina_timeout"),
    })
    return {
        "pose_evaluator_class_name": "SucosCnnVsEvaluator",
        "pose_evaluator_arg": cnn_arg,
    }


def build_placement_evaluator_arg(cfg: Dict[str, Any], *, template_path: str,
                                 hits_path: str, hits_names, scaffold: str,
                                 reaction_smarts: str, reaction_name: str,
                                 output_dir: str, route_uuid: str,
                                 atom_diff_min: int, atom_diff_max: int) -> Dict[str, Any]:
    """
    Build the PlacementEvaluator config both sampling methods score with.

    Thompson sampling and surrogate AL ask different questions of the reactant
    space but score a placed pose identically, so they take the same evaluator.
    Keeping its construction here is what lets `--sampling ts` work on a fresh
    target with no JSON: without it, the TS path reached ts_main with no
    evaluator at all and returned an empty frame.
    """
    return {
        "template_path": template_path,
        "hits_path": hits_path,
        "hits_names": list(hits_names or []),
        "scaffold": scaffold,
        "reaction_smarts": reaction_smarts,
        "reaction_name": reaction_name,
        "output_dir": output_dir,
        "route_uuid": route_uuid,
        "atom_diff_min": atom_diff_min,
        "atom_diff_max": atom_diff_max,
        # The manuscript's objective is sucos_x_cnnvs = fragments_sucos_joint x
        # CNN_VS. Neither term involves protein-ligand interactions, so nothing
        # here needs a HIPPO database -- CombinedScoreEvaluator, which does,
        # returns NaN for every pose without one, silently, and a whole run then
        # scores nothing and still reports success.
        #
        # SuCOS needs only RDKit, so it always works; CNN_VS needs GNINA, a
        # separate install. The default is therefore the full product score when
        # GNINA is present and SuCOS alone when it is not. Override with
        # pose_evaluator_class_name.
        **_default_pose_evaluator(cfg, template_path=template_path,
                                  hits_path=hits_path, hits_names=hits_names),
        "n_cores": cfg.get("n_cores"),
        "placement_chunk_size": cfg.get("placement_chunk_size"),
        "evaluation_batch_size": cfg.get("evaluation_batch_size", 200),
        "aggregate": cfg.get("aggregate", "max"),
        "fragmenstein_expand_isomers": cfg.get("fragmenstein_expand_isomers", False),
        "fragmenstein_use_interactions": cfg.get("fragmenstein_use_interactions", False),
        "fragmenstein_use_pyrosetta": cfg.get("fragmenstein_use_pyrosetta", False),
    }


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
        budget = budget_from_config(cfg, n_total)
    logger.info(
        "Surrogate AL over %d x %d = %d candidate products.",
        len(reagent_lists[0]), len(reagent_lists[1]), n_total,
    )

    results_filename = cfg.get("results_filename", "surrogate_al_results.csv")
    evaluator_arg = build_placement_evaluator_arg(
        cfg,
        template_path=template_path,
        hits_path=hits_path,
        hits_names=hits_names,
        scaffold=scaffold,
        reaction_smarts=reaction_smarts,
        reaction_name=reaction_name,
        output_dir=sampling_dir,
        route_uuid=route_uuid,
        atom_diff_min=atom_diff_min,
        atom_diff_max=atom_diff_max,
    )

    # Defaults are the paper's independent-surrogate configuration, because
    # `--sampling surrogate-al` claims to be the method the paper recommends.
    # n_batches matters most: without it the loop acquires one product at a
    # time, which is the sequential behaviour the batching exists to avoid --
    # the difference between the paper's 19.5 hours and 8.9 days.
    n_batches = int(cfg.get("n_batches", 10))

    # Budget accounting follows the reference implementation and the paper's own
    # runs: the budget is the *post-warmup* evaluation count. Upstream TS keeps
    # `num_warmup_trials` and `num_ts_iterations` as independent knobs and never
    # deducts one from the other, and this package's loop stops a series on
    # `_sampled_after_warmup(sid) >= target_samples`. So `--budget` sets
    # target_samples, and warmup is paid on top of it.
    #
    # `max_products_to_evaluate` is a different quantity: a hard cap on *all*
    # evaluations, warmup included (loop.py breaks on it inside warmup and in the
    # round loop). Setting it to the budget alone lets warmup consume the entire
    # cap, after which the surrogate never trains and the run still exits 0.
    # It has to cover warmup as well.
    #
    # Warmup size is set by `warmup_matrix_rounds` (default 3), not by
    # `num_warmup_trials` -- the loop validates and logs the latter but never
    # acts on it. Matrix warmup zips two shuffled, cycled reagent columns, so it
    # costs about rounds * max(n_r1, n_r2) per series, not rounds * (n_r1 + n_r2).
    warmup_rounds = int(cfg.get("warmup_matrix_rounds", 3))
    widest_side = max((len(side) for side in reagent_lists), default=0)
    warmup_estimate = warmup_rounds * widest_side
    max_products = int(cfg.get("max_products_to_evaluate", warmup_estimate + int(budget)))

    # Say what the run will actually cost. --budget is the post-warmup figure,
    # so reporting it alone understates the placements a user is about to pay
    # for -- on a lopsided space warmup can be the larger half.
    logger.info(
        describe_cost(
            int(budget), warmup_estimate, n_total,
            f"{warmup_rounds} rounds x {widest_side} reagents on the widest side",
        )
    )
    if warmup_estimate > int(budget):
        logger.warning(
            "Warmup (about %d evaluations) costs more than the acquisition budget "
            "(%d) on this reactant space. Lower --warmup_rounds, or raise "
            "--budget, if you would rather spend the placements on acquisition.",
            warmup_estimate, int(budget),
        )
    run_config = {
        "sampling_method": "surrogate_al",
        "surrogate_model": cfg.get("surrogate_model", "ffnn_mve"),
        "acquisition_function": cfg.get("acquisition_function", "ts"),
        "featurization": cfg.get("featurization", "morgan_ohe_series"),
        "epsilon": float(cfg.get("epsilon", 0.05)),
        "training_mode": cfg.get("training_mode", "independent"),
        "num_warmup_trials": int(cfg.get("num_warmup_trials", 3)),
        "warmup_matrix_rounds": warmup_rounds,
        "n_batches": n_batches,
        "batch_size": int(cfg.get("batch_size", max(1, budget // n_batches))),
        "max_products_to_evaluate": max_products,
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
        "series_sampling": {
            series_id: {
                "n_products": int(n_total),
                "n_batches": n_batches,
                "target_samples": int(budget),
                "batch_size": int(max(1, budget // n_batches)),
            }
        },
    }
    for passthrough in ("batch_policy", "checkpoint",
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
            _cfg = ts_config_dict or {}
            cfg_budget = _cfg.get("budget")
            # Same key and same default as surrogate AL, so a budget costs the
            # same warmup whichever sampler is asked for.
            ts_warmup_rounds = int(_cfg.get("warmup_matrix_rounds",
                                           DEFAULT_WARMUP_MATRIX_ROUNDS))
            if _cfg.get("num_warmup_trials") is not None:
                logger.warning(
                    "num_warmup_trials=%s is set but no longer sizes TS warmup. "
                    "TS now uses matrix warmup (warmup_matrix_rounds=%d), the same "
                    "rule as surrogate AL. Set warmup_matrix_rounds instead.",
                    _cfg.get("num_warmup_trials"), ts_warmup_rounds,
                )
            # Without an evaluator ts_main returns an empty frame, so a run with
            # no --ts_config would silently do nothing.
            #
            # This has to be a *pose* evaluator, not PlacementEvaluator. The TS
            # path places its products itself -- ts_main calls
            # fitter.fit_products() and then scores the poses that come out --
            # whereas PlacementEvaluator takes reagent SMILES and does the
            # placement internally. Handing it to the TS path made
            # placement.evaluate_pose raise "PlacementEvaluator.evaluate needs
            # r1_smiles and r2_smiles" for every pose, because evaluate_pose
            # passes a pose and its SMILES, not reagents. A full run therefore
            # placed 2,642 products over fourteen hours, scored none of them,
            # logged "No successful evaluations during warmup", ran all 200
            # acquisition iterations against empty beliefs in 107 seconds, wrote
            # a 1-byte results CSV and reported "Pipeline complete."
            #
            # _default_pose_evaluator gives the same objective the surrogate
            # path scores with -- the paper's product score when GNINA is
            # present, SuCOS alone when it is not.
            if not evaluator_class_name:
                cfg = dict(ts_config_dict or {})
                sampling_dir = os.path.join(output_dir, "ts")
                os.makedirs(sampling_dir, exist_ok=True)
                _pose = _default_pose_evaluator(
                    cfg,
                    template_path=template_path,
                    hits_path=hits_path,
                    hits_names=hits_names,
                )
                evaluator_class_name = _pose["pose_evaluator_class_name"]
                evaluator_arg = dict(_pose["pose_evaluator_arg"])
                logger.info(
                    "No evaluator configured; scoring Thompson sampling with %s "
                    "over the poses TS places.", evaluator_class_name,
                )

            # --budget used to stop here: num_iterations came from
            # ts_rws_num_iterations (default 1000) and cfg["budget"] was read
            # only by the surrogate path, so `--sampling ts --budget 0.05`
            # silently scored 1000 products whatever the space size. The
            # reagent lists are not known until ts_main loads them, so the
            # budget goes down as-is and is resolved there.
            results_df = run_ts_pipeline(
                library=library,
                budget=cfg_budget,
                warmup_matrix_rounds=ts_warmup_rounds,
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
