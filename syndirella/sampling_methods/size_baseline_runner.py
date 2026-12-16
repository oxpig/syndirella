#!/usr/bin/env python3
"""
Syndirella 1.0 size-baseline runner.

Deterministic baseline: sort r1 and r2 reagents by heavy-atom count (ascending),
iterate the top-left corner of the r1×r2 product matrix up to
ceil(target_depth_pct × total_products) products, and look up scores via
DatabaseLookupEvaluator.

This is a thin wrapper that re-uses the infrastructure from tabular_ts_runner:
  - _load_reagent_lists_from_files()
  - _build_evaluator()
  - _normalize_ts_csv()

The core enumeration logic mirrors cache_syndirella10_baseline.py.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from rdkit import Chem
from tqdm.auto import tqdm

from syndirella.sampling_methods.ts_rws.tabular_ts_runner import (
    _build_evaluator,
    _load_reagent_lists_from_files,
    _load_reagent_lists_from_series_cfg,
)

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


# ──────────────────────────────────────────────────────────────────────────────
# Heavy-atom helpers
# ──────────────────────────────────────────────────────────────────────────────

def _num_heavy_atoms(smiles: str) -> int:
    """Return heavy-atom count for a SMILES string. Returns a large int on parse failure."""
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return 9999
    return int(mol.GetNumHeavyAtoms())


def _sort_by_heavy_atoms(smiles_list: List[str]) -> List[str]:
    """Return smiles_list sorted ascending by heavy-atom count (then alphabetically)."""
    scored: List[tuple] = []
    for smi in tqdm(smiles_list, desc="Counting heavy atoms", unit="smiles", leave=False):
        scored.append((_num_heavy_atoms(smi), smi, smi))
    scored.sort(key=lambda t: (t[0], t[2]))
    return [t[1] for t in scored]


# ──────────────────────────────────────────────────────────────────────────────
# Single-series execution
# ──────────────────────────────────────────────────────────────────────────────

def _run_single_series_size_baseline(
    config: Dict[str, Any],
    series_cfg: Dict[str, Any],
    output_dir: str,
    results_filename: str,
) -> None:
    """
    Execute the size-baseline for a single reagent series.

    Loads reagent pkl.gz files, sorts r1 and r2 by heavy-atom count, iterates
    the top-left corner of the product matrix up to max_products, looks up scores
    via DatabaseLookupEvaluator, and writes a CSV + run_summary.json.
    """
    series_id = str(series_cfg.get("series_id", "unknown"))

    target_depth_pct: float = float(config.get("target_depth_pct", 1.0))
    evaluator_class_name: str = config.get("evaluator_class_name", "DatabaseLookupEvaluator")
    evaluator_arg: Dict[str, Any] = config.get("evaluator_arg", {})

    os.makedirs(output_dir, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Size baseline — series: %s", series_id)
    logger.info("  output_dir:        %s", output_dir)
    logger.info("  results_filename:  %s", results_filename)
    logger.info("  target_depth_pct:  %.4f", target_depth_pct)

    # ── Build evaluator ──────────────────────────────────────────────────────
    evaluator = _build_evaluator(evaluator_class_name, evaluator_arg)

    # ── Load reagents (reactant_list_json preferred; fallback: reagent_file_list) ──
    # Pre-sorted JSON skips the per-reagent N_HA computation step.
    from_json: bool = bool(series_cfg.get("reactant_list_json"))
    reagent_lists = _load_reagent_lists_from_series_cfg(series_cfg)
    if len(reagent_lists) != 2:
        raise ValueError(
            f"size_baseline requires exactly 2 reagent files (r1, r2), got {len(reagent_lists)}"
        )

    r1_raw, r2_raw = reagent_lists
    logger.info("  r1: %d reagents, r2: %d reagents", len(r1_raw), len(r2_raw))

    if from_json:
        # Already sorted ascending by N_HA by create_reactant_lists.py
        r1_sorted = r1_raw
        r2_sorted = r2_raw
        logger.info("Reactants pre-sorted (from reactant_list_json); skipping N_HA sort.")
    else:
        logger.info("Sorting r1 by heavy-atom count (%d reagents)...", len(r1_raw))
        r1_sorted = _sort_by_heavy_atoms(r1_raw)
        logger.info("Sorting r2 by heavy-atom count (%d reagents)...", len(r2_raw))
        r2_sorted = _sort_by_heavy_atoms(r2_raw)

    total_products = len(r1_sorted) * len(r2_sorted)
    max_products = math.ceil(target_depth_pct * total_products)
    logger.info(
        "Total products: %d  |  target depth: %.4f%%  |  max_products: %d",
        total_products,
        target_depth_pct * 100,
        max_products,
    )

    # ── Enumerate top-left corner of product matrix ──────────────────────────
    rows: List[Dict[str, Any]] = []
    step = 0

    with tqdm(total=max_products, desc=f"Size baseline {series_id}", unit="product") as pbar:
        outer_loop = True
        for r1_smi in r1_sorted:
            if not outer_loop:
                break
            r1_ha = _num_heavy_atoms(r1_smi)
            for r2_smi in r2_sorted:
                if step >= max_products:
                    outer_loop = False
                    break
                r2_ha = _num_heavy_atoms(r2_smi)
                score = evaluator.evaluate(
                    None,
                    r1_smiles=r1_smi,
                    r2_smiles=r2_smi,
                    series_id=series_id,
                )
                score_val = float(score) if score is not None and not pd.isna(score) else np.nan
                rows.append(
                    {
                        "series_id": series_id,
                        "r1": r1_smi,
                        "r2": r2_smi,
                        "score": score_val,
                        "r1_heavy_atoms": r1_ha,
                        "r2_heavy_atoms": r2_ha,
                        "product_heavy_atoms": r1_ha + r2_ha,
                        "step": step,
                        "acquired_count": step + 1,
                        "phase": "search",
                        "method": "syndirella_1_0",
                        "timestamp": datetime.now().isoformat(),
                    }
                )
                step += 1
                pbar.update(1)

    out = pd.DataFrame(rows)
    if "timestamp" not in out.columns:
        if out.empty:
            out["timestamp"] = pd.Series(dtype="object")
        else:
            out["timestamp"] = datetime.now().isoformat()
    results_path = os.path.join(output_dir, results_filename)
    out.to_csv(results_path, index=False)
    logger.info("Wrote %d rows → %s", len(out), results_path)

    # ── Per-series summary ───────────────────────────────────────────────────
    valid_scores = out["score"].dropna()
    series_summary = {
        "method": "syndirella_1_0",
        "series_id": series_id,
        "n_evaluated": int(len(out)),
        "n_scored": int(len(valid_scores)),
        "total_products": total_products,
        "target_depth_pct": target_depth_pct,
        "best_score": float(valid_scores.max()) if not valid_scores.empty else None,
        "results_csv": results_path,
        **_hardware_stats(),
    }
    summary_path = os.path.join(output_dir, "run_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(series_summary, f, indent=2)
    logger.info("Wrote run summary → %s", summary_path)


# ──────────────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────────────

def run_size_baseline_standalone(
    config: Dict[str, Any],
    output_dir: str,
) -> None:
    """
    Run the size-baseline for all series in config, one series per sub-directory.

    Args:
        config:     Config dict with keys: target_depth_pct, evaluator_class_name,
                    evaluator_arg, results_filename, series (list of {series_id,
                    reagent_file_list}).
        output_dir: Root output directory; per-series sub-dirs are created under it.
    """
    series_list: List[Dict[str, Any]] = config.get("series", [])
    if not series_list:
        raise ValueError("config must contain a non-empty 'series' list")

    os.makedirs(output_dir, exist_ok=True)

    base_results_filename: str = str(config.get("results_filename", "size_baseline_results.csv"))

    # ── Already in isolated single-series mode ────────────────────────────────
    if bool(config.get("_isolated_series_execution", False)):
        series_cfg = series_list[0]
        _run_single_series_size_baseline(
            config=config,
            series_cfg=series_cfg,
            output_dir=output_dir,
            results_filename=base_results_filename,
        )
        return

    # ── Multi-series: run each series in its own sub-directory ───────────────
    logger.info(
        "Multi-series size baseline: %d series.", len(series_list)
    )

    merged_frames: List[pd.DataFrame] = []
    per_series_outputs: Dict[str, Dict[str, Any]] = {}
    run_start_time = time.monotonic()
    run_start_dt = datetime.now().isoformat()

    for idx, series_cfg in enumerate(series_list, start=1):
        sid = str(series_cfg.get("series_id", f"series_{idx:02d}"))
        stem, ext = os.path.splitext(base_results_filename)
        child_results_filename = f"{stem}_{sid}{ext}"

        child_config = copy.deepcopy(config)
        child_config["_isolated_series_execution"] = True
        child_config["series"] = [series_cfg]
        child_config["results_filename"] = child_results_filename

        series_output_dir = os.path.join(output_dir, sid)
        logger.info("Running size baseline series %s (%d/%d)", sid, idx, len(series_list))
        series_start = time.monotonic()

        run_size_baseline_standalone(
            config=child_config,
            output_dir=series_output_dir,
        )
        series_wall = round(time.monotonic() - series_start, 2)

        child_results_path = os.path.join(series_output_dir, child_results_filename)
        per_series_outputs[sid] = {
            "output_dir": series_output_dir,
            "results_csv": child_results_path,
            "wall_time_seconds": series_wall,
        }

        if os.path.exists(child_results_path):
            try:
                child_df = pd.read_csv(child_results_path)
                if "series_id" not in child_df.columns:
                    child_df["series_id"] = sid
                merged_frames.append(child_df)
            except Exception as e:
                logger.warning("Could not read per-series results %s: %s", child_results_path, e)

    # ── Merge and write combined CSV ──────────────────────────────────────────
    merged_path = os.path.join(output_dir, base_results_filename)
    merged_df = pd.concat(merged_frames, ignore_index=True) if merged_frames else pd.DataFrame()
    if "timestamp" not in merged_df.columns:
        merged_df["timestamp"] = pd.Series(dtype="object")
    merged_df.to_csv(merged_path, index=False)
    logger.info("Saved merged results → %s (%d rows)", merged_path, len(merged_df))

    # ── Summary JSON ──────────────────────────────────────────────────────────
    summary_path = os.path.join(output_dir, "run_summary.json")
    summary = {
        "sampling_method": "size_baseline",
        "method": "syndirella_1_0",
        "isolated_series_execution": True,
        "n_series": len(series_list),
        "merged_results_csv": merged_path,
        "start_time": run_start_dt,
        "end_time": datetime.now().isoformat(),
        "wall_time_seconds": round(time.monotonic() - run_start_time, 2),
        **_hardware_stats(),
        "per_series": per_series_outputs,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Wrote run summary → %s", summary_path)
