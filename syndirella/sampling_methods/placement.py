#!/usr/bin/env python3
"""
Shared placement-and-scoring kernel for the reactant-space sampling methods.

Both Thompson sampling and surrogate active learning need the same thing: given
some reactant combinations, enumerate their products, place them with
Fragmenstein, and score the resulting poses. Placing a batch parallelises across
cores; placing one product at a time does not, which is the whole of the paper's
19.5 hours against 8.9 days.

This module holds that kernel once. ts_main's warmup precalculation and
PlacementEvaluator (used by surrogate AL) both call it.
"""

import logging
import os
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem

import syndirella.utils.fairy as fairy

logger = logging.getLogger(__name__)

# How a reactant pair's several products collapse to one score for the pair.
AGGREGATORS: Dict[str, Callable[[List[float]], float]] = {
    "max": max,
    "min": min,
    "mean": lambda xs: float(np.mean(xs)),
}


def _as_positions(combination) -> List[List[str]]:
    """
    Normalise one reactant combination to a list of per-position reagent lists.

    Callers hold combinations in two shapes: a flat tuple of one SMILES per
    position (what the samplers pick), or a list of per-position lists (what
    create_minimal_library wants). Accept both.
    """
    return [[item] if isinstance(item, str) else list(item) for item in combination]


def enumerate_products_for_pairs(
    pairs: List[Tuple[str, ...]],
    *,
    reaction_smarts: str,
    scaffold: str,
    output_dir: str,
    route_uuid: str,
    atom_diff_min: int,
    atom_diff_max: int,
    reaction_name: str,
    base_reactant_mols: Dict[int, Chem.Mol],
    tag: Optional[str] = "batch",
    index_column: str = "_pair_idx",
    extra_columns: Optional[List[Dict[str, Any]]] = None,
) -> Optional[pd.DataFrame]:
    """
    Enumerate products for each reactant combination, tagged by its index.

    Each row carries `index_column`, so scores can be mapped back to the pair
    that produced them. When `tag` is given, each name is suffixed with it and
    that index, so two pairs yielding the same SMILES still get their own
    product directory instead of being deduplicated into one; pass tag=None to
    leave names untouched, which is right when each combination is already
    placed into an output directory of its own.

    `extra_columns`, if given, holds one dict of additional columns per pair --
    whatever the caller needs carried through placement and back.

    Returns the concatenated products, or None if nothing enumerated.
    """
    from syndirella.slipper.slipper_synthesizer.SlipperSynthesizer import SlipperSynthesizer
    from syndirella.sampling_methods.ts.minimal_library import create_minimal_library

    frames: List[pd.DataFrame] = []
    # A pair whose products all fall outside the atom-difference window is an
    # ordinary outcome, not an error: on a real target most pairs do. Count
    # those and report once, so genuine failures stay visible in the log.
    n_filtered = 0
    n_empty = 0
    failures: Dict[str, int] = {}
    for pair_idx, reagents in enumerate(pairs):
        try:
            temp_library = create_minimal_library(
                reagent_lists=_as_positions(reagents),
                reaction_smarts=reaction_smarts,
                scaffold_smiles=scaffold,
                output_dir=output_dir,
                route_uuid=route_uuid,
                atom_diff_min=atom_diff_min,
                atom_diff_max=atom_diff_max,
                reaction_name=reaction_name,
                base_reactant_mols=base_reactant_mols,
            )
            synthesizer = SlipperSynthesizer(
                library=temp_library,
                output_dir=output_dir,
                skip_filtering=True,
            )
            products_df = synthesizer.get_products()

            if products_df is None or products_df.empty:
                n_empty += 1
                logger.debug("No products enumerated for pair %d.", pair_idx)
                continue

            products_df = products_df.copy()
            products_df[index_column] = pair_idx
            if extra_columns is not None and pair_idx < len(extra_columns):
                for column, value in extra_columns[pair_idx].items():
                    products_df[column] = value
            if tag is not None:
                if "name" in products_df.columns:
                    products_df["name"] = (
                        products_df["name"].astype(str) + f"-{tag}-{pair_idx}"
                    )
                else:
                    products_df["name"] = products_df["smiles"].astype(str).apply(
                        lambda x: f"{x[:50]}-{tag}-{pair_idx}"
                    )
            frames.append(products_df)
        except Exception as exc:
            message = str(exc)
            if "All products filtered" in message:
                n_filtered += 1
                logger.debug("All products filtered out for pair %d.", pair_idx)
            else:
                failures[message] = failures.get(message, 0) + 1
                logger.debug("Error enumerating products for pair %d: %s", pair_idx, exc)
            continue
        finally:
            # Release the per-pair objects promptly; a batch can hold many.
            if "temp_library" in locals():
                del temp_library
            if "synthesizer" in locals():
                del synthesizer
            if "products_df" in locals():
                del products_df

    if n_filtered or n_empty:
        logger.info(
            "%d of %d reactant combinations yielded no product within the "
            "atom-difference window (%d filtered, %d enumerated nothing).",
            n_filtered + n_empty, len(pairs), n_filtered, n_empty,
        )
    for message, count in sorted(failures.items(), key=lambda kv: -kv[1]):
        logger.warning("Enumeration failed for %d pair(s): %s", count, message)

    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def pose_path_for(name: str, placement_output_dir: str) -> str:
    """
    Where Fragmenstein writes the minimised pose for a placed product.

    Placements land in `<output_dir>/output/<name>/<name>.minimised.mol`, one
    directory per product, named by the placements frame's `name` column.
    """
    return os.path.join(
        placement_output_dir, "output", str(name), f"{name}.minimised.mol"
    )


def resolve_pose_path(row, placement_output_dir: Optional[str] = None) -> Optional[str]:
    """
    Return the row's pose file if it exists and is readable, else None.

    The frame returned by SlipperFitter.fit_products carries no pose-path
    column -- it holds name, smiles, the energies, comRMSD, LE and the flags,
    and nothing else -- so the path is derived from `name` and the directory
    the fitter placed into. `path_to_mol` is still honoured when a caller
    supplies one.

    A row can carry no path at all, NaN, a non-path object, a path to a file
    Fragmenstein never wrote, or one we cannot read. All of those mean the same
    thing to a caller: there is no pose here to score.
    """
    pose_path = row.get("path_to_mol")
    if (
        (pose_path is None or (isinstance(pose_path, float) and np.isnan(pose_path)))
        and placement_output_dir
        and row.get("name") is not None
        and not (isinstance(row.get("name"), float) and np.isnan(row.get("name")))
    ):
        pose_path = pose_path_for(row.get("name"), placement_output_dir)
    if pose_path is None or (isinstance(pose_path, float) and np.isnan(pose_path)):
        return None
    if not isinstance(pose_path, (str, os.PathLike)):
        logger.warning(
            "Product %s: pose_path has invalid type %s.",
            row.get("name", "unknown"),
            type(pose_path),
        )
        return None
    pose_path = str(pose_path)
    if not os.path.exists(pose_path):
        logger.debug("Product %s: pose file not found: %s", row.get("name", "unknown"), pose_path)
        return None
    if not os.access(pose_path, os.R_OK):
        logger.warning(
            "Product %s: pose file not readable: %s", row.get("name", "unknown"), pose_path
        )
        return None
    return pose_path


#: Below this fraction of attempted products scoring, say so loudly.
#:
#: Chosen from the SuCOS validation run, where legitimate rates are high enough
#: that a tighter threshold would cry wolf every batch: matrix warmup scored
#: 848/2278, 818/2215 and 797/2132 -- about 37% -- because most random reagent
#: pairs either do not enumerate into a product or fail to place, while
#: acquisition batches scored 83-98%. So 37% is normal and 20% is not.
#:
#: Zero scored is handled separately and more severely: the pipeline raises
#: SamplingProducedNothingError for an explicit --sampling run.
LOW_SCORE_FRACTION_WARNING = 0.20


def report_scored_fraction(n_scored: int, n_attempted: int, *, context: str,
                           log=logger) -> None:
    """Say how many products of those attempted actually got a score.

    Silent partial failure is the gap this closes. A run where 40% of poses
    score NaN for a systematic reason looks exactly like a run where 40% of
    reagent pairs genuinely do not react, and evaluators return NaN with no log
    of their own in half the places they return it. Printing the ratio every
    time makes the shape of a run visible in its log; warning under a threshold
    makes a collapse visible without reading it.
    """
    if n_attempted <= 0:
        log.warning("%s: nothing was attempted, so nothing could be scored.", context)
        return

    fraction = n_scored / n_attempted
    log.info("%s: scored %d of %d (%.1f%%).", context, n_scored, n_attempted,
             100.0 * fraction)

    if n_scored == 0:
        log.warning(
            "%s: scored none of %d attempted. Every pose was dropped or returned "
            "no score -- look for repeated per-pose warnings above, and check the "
            "evaluator is the right kind for this path.",
            context, n_attempted,
        )
    elif fraction < LOW_SCORE_FRACTION_WARNING:
        log.warning(
            "%s: only %d of %d attempted products scored (%.1f%%, below the %.0f%% "
            "floor). Some pairs legitimately fail to enumerate or place, but this "
            "is low enough to suspect a systematic cause -- an evaluator returning "
            "NaN, unreadable poses, or a missing input.",
            context, n_scored, n_attempted, 100.0 * fraction,
            100.0 * LOW_SCORE_FRACTION_WARNING,
        )


def evaluate_pose(
    row,
    pose_evaluator,
    *,
    pose_path: str,
    iteration: int,
    use_fragmenstein_interactions: bool = False,
) -> float:
    """
    Score one placed pose, reading the fields the evaluators expect off the row.

    Every evaluator takes the pose and its SMILES; the composite ones also want
    ddG, RMSD, ligand efficiency and heavy-atom count, and reading those off a
    Fragmenstein row is the fiddly part worth having in one place.

    With `use_fragmenstein_interactions`, an n_interactions column on the row is
    passed straight through and the pose path is withheld, which is what tells
    the interaction evaluators not to register the pose with HIPPO themselves.
    """
    le_value = row.get("LE", np.nan)
    le_value = float(le_value) if pd.notna(le_value) else None

    n_ha = row.get("N_HA", None)
    n_ha = int(n_ha) if pd.notna(n_ha) else None

    kwargs = dict(
        smiles=row.get("smiles", ""),
        iteration=iteration,
        ddG=row.get("∆∆G", np.nan),
        rmsd=row.get("comRMSD", np.nan),
        LE=le_value,
        n_heavy_atoms=n_ha,
    )

    if use_fragmenstein_interactions:
        n_interactions = row.get("n_interactions", np.nan)
        if pd.notna(n_interactions):
            return pose_evaluator.evaluate(
                None, n_interactions=float(n_interactions), **kwargs
            )
        logger.warning(
            "Product %s: n_interactions not found in row, falling back to HIPPO.",
            row.get("name", "unknown"),
        )

    return pose_evaluator.evaluate(pose_path, **kwargs)


def build_result_record(
    row,
    *,
    iteration: int,
    score: float,
    pose_path: Optional[str],
    is_warmup: bool,
    default_r1: str = "",
    default_r2: str = "",
) -> Dict[str, Any]:
    """
    Turn a scored placement row into the result record the TS results CSV holds.

    Every Fragmenstein column is kept, with anything unserialisable (RDKit mols,
    chiefly) stringified, so nothing placement measured is lost. The ddG columns
    are aliased to ASCII names alongside the originals, because the analysis
    scripts in the Zenodo deposit read `ddG`, not `∆∆G`.
    """
    product_smiles = row.get("smiles", "")

    inchi_key = None
    if product_smiles:
        try:
            inchi_key = fairy.generate_inchi_ID(product_smiles, isomeric=False)
        except Exception as exc:
            logger.debug("Could not generate InChI key for %s: %s", product_smiles, exc)

    result = row.to_dict()
    for key, value in result.items():
        if (
            value is not None
            and not isinstance(value, (str, int, float, bool, list, dict))
            and not pd.isna(value)
        ):
            try:
                result[key] = str(value)
            except Exception:
                result[key] = ""

    result.update(
        {
            "iteration": int(iteration),
            "is_warmup": is_warmup,
            "product_name": row.get("name", ""),
            "product_smiles": product_smiles,
            "inchi_key": inchi_key,
            "r1_smiles": row.get("r1_smiles", default_r1),
            "r2_smiles": row.get("r2_smiles", default_r2),
            "pose_path": pose_path,
            "score": score,
            "timestamp": datetime.now().isoformat(),
        }
    )

    for original, ascii_name in (
        ("∆∆G", "ddG"),
        ("∆G_bound", "dG_bound"),
        ("∆G_unbound", "dG_unbound"),
    ):
        if original in result and ascii_name not in result:
            result[ascii_name] = result[original]

    return result


def score_placements(
    placements_df: pd.DataFrame,
    pose_evaluator,
    *,
    evaluation_batch_size: int = 200,
    placement_output_dir: Optional[str] = None,
) -> List[Tuple[int, float]]:
    """
    Score placed poses, in batches, returning (pair_idx, score) for each pose.

    Poses whose file is missing, or which the evaluator scores as NaN, are
    dropped rather than scored as zero -- a failed placement is an absence of
    evidence, not evidence of a bad compound.
    """
    scored: List[Tuple[int, float]] = []
    n_missing = 0
    total = len(placements_df)
    if total == 0:
        return scored

    num_batches = (total + evaluation_batch_size - 1) // evaluation_batch_size
    for batch_idx in range(num_batches):
        start = batch_idx * evaluation_batch_size
        end = min(start + evaluation_batch_size, total)
        batch_df = placements_df.iloc[start:end]
        logger.info(
            "Evaluating batch %d/%d (poses %d-%d of %d)...",
            batch_idx + 1,
            num_batches,
            start + 1,
            end,
            total,
        )

        # Resolve the batch's pose paths up front, so an evaluator that
        # rescores with an external tool (GNINA) can do the whole batch in one
        # call instead of launching per pose.
        batch_rows = []
        for _, row in batch_df.iterrows():
            pose_path = resolve_pose_path(row, placement_output_dir)
            if pose_path is None:
                n_missing += 1
                continue
            batch_rows.append((row, pose_path))

        prepare = getattr(pose_evaluator, "prepare_batch", None)
        if callable(prepare) and batch_rows:
            try:
                prepare([path for _, path in batch_rows])
            except Exception as exc:
                logger.warning("Evaluator could not prepare a batch of poses: %s", exc)

        for row, pose_path in batch_rows:
            try:
                score = evaluate_pose(
                    row,
                    pose_evaluator,
                    pose_path=pose_path,
                    iteration=int(row.get("_pair_idx", 0)),
                )
            except Exception as exc:
                logger.warning("Evaluator failed on pose %s: %s", pose_path, exc)
                continue

            if score is None or pd.isna(score):
                continue
            scored.append((int(row.get("_pair_idx", 0)), float(score)))

    if n_missing:
        logger.warning(
            "No readable pose for %d of %d placements%s.",
            n_missing, total,
            f" under {placement_output_dir}" if placement_output_dir else
            " (no placement output directory was given, so paths could not be derived)",
        )
    return scored


def place_and_score_pairs(
    pairs: List[Tuple[str, ...]],
    *,
    reaction_smarts: str,
    scaffold: str,
    output_dir: str,
    route_uuid: str,
    atom_diff_min: int,
    atom_diff_max: int,
    reaction_name: str,
    base_reactant_mols: Dict[int, Chem.Mol],
    fitter,
    pose_evaluator,
    evaluation_batch_size: int = 200,
    aggregate: str = "max",
    tag: str = "batch",
) -> Dict[int, float]:
    """
    Enumerate, place and score a batch of reactant combinations.

    Returns {pair_idx: score} for the pairs that produced a scoreable pose.
    Pairs absent from the result failed somewhere -- no product enumerated, no
    pose placed, or no pose scored -- and the caller should treat them as NaN.

    `aggregate` decides how a pair's several products collapse to one score.
    It defaults to "max" because the surrogate maximises its acquisition target;
    pass "min" for a metric where lower is better, such as a raw ddG.
    """
    if aggregate not in AGGREGATORS:
        raise ValueError(
            f"Unknown aggregate {aggregate!r}. Choose one of {sorted(AGGREGATORS)}."
        )
    if not pairs:
        return {}

    all_products = enumerate_products_for_pairs(
        pairs,
        reaction_smarts=reaction_smarts,
        scaffold=scaffold,
        output_dir=output_dir,
        route_uuid=route_uuid,
        atom_diff_min=atom_diff_min,
        atom_diff_max=atom_diff_max,
        reaction_name=reaction_name,
        base_reactant_mols=base_reactant_mols,
        tag=tag,
    )
    if all_products is None:
        logger.warning("No products enumerated for any of %d pairs.", len(pairs))
        return {}

    logger.info(
        "Enumerated %d products from %d reactant combinations. Placing in parallel...",
        len(all_products),
        len(pairs),
    )

    batch_output_dir = os.path.join(output_dir, tag)
    fitter.output_dir = batch_output_dir
    fitter.final_products = all_products
    fitter.final_products_pkl_path = None
    fitter.final_products_csv_path = None

    try:
        placements_df = fitter.fit_products()
    except Exception as exc:
        logger.error("Error placing products for %s: %s", tag, exc)
        return {}

    if placements_df is None or placements_df.empty:
        logger.warning("No products placed for %s.", tag)
        return {}

    # fit_products does not necessarily carry our tag column through, so recover
    # the pair each pose came from via the name suffix when it is missing.
    if "_pair_idx" not in placements_df.columns:
        placements_df = placements_df.copy()
        placements_df["_pair_idx"] = (
            placements_df.get("name", pd.Series(dtype=str))
            .astype(str)
            .str.extract(rf"-{tag}-(\d+)$", expand=False)
            .astype(float)
        )
        placements_df = placements_df.dropna(subset=["_pair_idx"])
        placements_df["_pair_idx"] = placements_df["_pair_idx"].astype(int)

    scored = score_placements(
        placements_df,
        pose_evaluator,
        evaluation_batch_size=evaluation_batch_size,
        placement_output_dir=batch_output_dir,
    )

    by_pair: Dict[int, List[float]] = {}
    for pair_idx, score in scored:
        by_pair.setdefault(pair_idx, []).append(score)

    reducer = AGGREGATORS[aggregate]
    results = {idx: float(reducer(scores)) for idx, scores in by_pair.items()}
    report_scored_fraction(
        len(results), len(pairs),
        context=f"Reactant combinations ({len(scored)} poses)",
    )
    return results
