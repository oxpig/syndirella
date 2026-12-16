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
    tag: str = "batch",
) -> Optional[pd.DataFrame]:
    """
    Enumerate products for each reactant combination, tagged by its index.

    Each row carries `_pair_idx`, so scores can be mapped back to the pair that
    produced them, and a name suffixed with `tag` and that index, so two pairs
    yielding the same SMILES still get their own product directory instead of
    being deduplicated into one.

    Returns the concatenated products, or None if nothing enumerated.
    """
    from syndirella.slipper.slipper_synthesizer.SlipperSynthesizer import SlipperSynthesizer
    from syndirella.sampling_methods.ts.minimal_library import create_minimal_library

    frames: List[pd.DataFrame] = []
    for pair_idx, reagents in enumerate(pairs):
        try:
            temp_library = create_minimal_library(
                reagent_lists=[[smi] for smi in reagents],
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
                logger.debug("No products enumerated for pair %d.", pair_idx)
                continue

            products_df = products_df.copy()
            products_df["_pair_idx"] = pair_idx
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
            logger.warning("Error enumerating products for pair %d: %s", pair_idx, exc)
            continue
        finally:
            # Release the per-pair objects promptly; a batch can hold many.
            if "temp_library" in locals():
                del temp_library
            if "synthesizer" in locals():
                del synthesizer
            if "products_df" in locals():
                del products_df

    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def score_placements(
    placements_df: pd.DataFrame,
    pose_evaluator,
    *,
    evaluation_batch_size: int = 200,
) -> List[Tuple[int, float]]:
    """
    Score placed poses, in batches, returning (pair_idx, score) for each pose.

    Poses whose file is missing, or which the evaluator scores as NaN, are
    dropped rather than scored as zero -- a failed placement is an absence of
    evidence, not evidence of a bad compound.
    """
    scored: List[Tuple[int, float]] = []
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

        for _, row in batch_df.iterrows():
            pose_path = row.get("path_to_mol")
            if not (pose_path and isinstance(pose_path, str) and os.path.exists(pose_path)):
                continue
            try:
                le_value = row.get("LE", np.nan)
                le_value = float(le_value) if pd.notna(le_value) else None
                n_ha = row.get("N_HA", None)
                n_ha = int(n_ha) if pd.notna(n_ha) else None

                score = pose_evaluator.evaluate(
                    pose_path,
                    smiles=row.get("smiles", ""),
                    iteration=int(row.get("_pair_idx", 0)),
                    ddG=row.get("∆∆G", np.nan),
                    rmsd=row.get("comRMSD", np.nan),
                    LE=le_value,
                    n_heavy_atoms=n_ha,
                )
            except Exception as exc:
                logger.warning("Evaluator failed on pose %s: %s", pose_path, exc)
                continue

            if score is None or pd.isna(score):
                continue
            scored.append((int(row.get("_pair_idx", 0)), float(score)))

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
        placements_df, pose_evaluator, evaluation_batch_size=evaluation_batch_size
    )

    by_pair: Dict[int, List[float]] = {}
    for pair_idx, score in scored:
        by_pair.setdefault(pair_idx, []).append(score)

    reducer = AGGREGATORS[aggregate]
    results = {idx: float(reducer(scores)) for idx, scores in by_pair.items()}
    logger.info(
        "Scored %d of %d reactant combinations (%d poses).",
        len(results),
        len(pairs),
        len(scored),
    )
    return results
