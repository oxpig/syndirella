#!/usr/bin/env python3
"""
Tabular Thompson Sampling runner.

Provides run_tabular_ts_standalone(), which mirrors the structure of
the standalone runners in this package:
  - Multi-series isolation (each series runs as an independent sub-invocation)
  - Per-series CSV normalisation (r1, r2, phase, step) compatible with
    make_presentation_figures_13may.py
  - run_summary.json written on completion

Only DatabaseLookupEvaluator (lookup-only) is supported here.
Fragmenstein pose placement is not used.
"""

from __future__ import annotations

import copy
import importlib
import json
import logging
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import math

import pandas as pd

from syndirella.sampling_methods.ts_rws.tabular_ts_sampler import TabularTSSampler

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
# Evaluator factory (same pattern as the other standalone runners)
# ──────────────────────────────────────────────────────────────────────────────

def _build_evaluator(evaluator_class_name: str, evaluator_arg: Dict[str, Any]):
    """Instantiate an evaluator from syndirella.sampling_methods.evaluators."""
    try:
        module = importlib.import_module("syndirella.sampling_methods.evaluators")
        cls = getattr(module, evaluator_class_name)
        ev = cls(evaluator_arg)
        logger.info("Loaded evaluator: %s", evaluator_class_name)
        return ev
    except Exception as e:
        raise RuntimeError(
            f"Failed to initialise evaluator {evaluator_class_name}"
        ) from e


# ──────────────────────────────────────────────────────────────────────────────
# Reagent loader
# ──────────────────────────────────────────────────────────────────────────────

def _load_reagent_lists_from_files(reagent_file_list: List[str]) -> List[List[str]]:
    """
    Load reagent SMILES lists from .pkl.gz files (one file per reactant position).

    Returns a list of SMILES lists: [[r1_smiles, ...], [r2_smiles, ...], ...]
    """
    import gzip
    import pickle

    reagent_lists: List[List[str]] = []
    for filepath in reagent_file_list:
        with gzip.open(filepath, "rb") as f:
            df = pickle.load(f)

        # Find SMILES column
        smiles_col = next((c for c in df.columns if "smiles" in c.lower()), None)
        if smiles_col is None:
            raise ValueError(f"No SMILES column found in {filepath}")

        smiles_list = (
            df[smiles_col].dropna().astype(str).str.strip().tolist()
        )
        reagent_lists.append(smiles_list)
        logger.info("  Loaded %d reagents from %s", len(smiles_list), os.path.basename(filepath))

    return reagent_lists


def _load_reagent_lists_from_reactant_json(
    series_cfg: Dict[str, Any],
) -> Optional[List[List[str]]]:
    """
    Load r1/r2 SMILES from a pre-computed reactant-list JSON
    (schema_version: reactant_list_v1, created by create_reactant_lists.py).

    The JSON contains one entry per series keyed by series_id; the SMILES lists
    are already sorted ascending by N heavy atoms, so no re-sorting is needed.

    Returns [r1_smiles_list, r2_smiles_list], or None if the key is absent from
    series_cfg or the file / series entry cannot be found.
    """
    json_path: Optional[str] = series_cfg.get("reactant_list_json")
    if not json_path:
        return None

    if not os.path.exists(json_path):
        raise RuntimeError(
            f"reactant_list_json not found: {json_path}\n"
            "Run create_reactant_lists.py on HPC to generate it before launching runners."
        )

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    target_sid = str(series_cfg.get("series_id", ""))
    series_entries: List[Dict[str, Any]] = data.get("series", [])
    entry = next((s for s in series_entries if str(s.get("series_id", "")) == target_sid), None)
    if entry is None:
        logger.warning(
            "series_id %r not found in reactant_list_json %s", target_sid, json_path
        )
        return None

    r1_smiles: List[str] = entry.get("r1_smiles", [])
    r2_smiles: List[str] = entry.get("r2_smiles", [])
    if not r1_smiles or not r2_smiles:
        logger.warning("Empty r1/r2 lists in reactant_list_json for series %r", target_sid)
        return None

    logger.info(
        "Loaded reactant lists from JSON for %s: r1=%d  r2=%d (pre-sorted by N_HA)",
        target_sid, len(r1_smiles), len(r2_smiles),
    )
    return [r1_smiles, r2_smiles]


def _load_reagent_lists_from_series_cfg(
    series_cfg: Dict[str, Any],
) -> List[List[str]]:
    """
    Unified reagent loader: tries reactant_list_json first (canonical,
    derived from the lookup parquet), then falls back to reagent_file_list
    (.pkl.gz files).
    """
    from_json = _load_reagent_lists_from_reactant_json(series_cfg)
    if from_json is not None:
        return from_json

    reagent_file_list: List[str] = series_cfg.get("reagent_file_list", [])
    if not reagent_file_list:
        raise ValueError(
            "series_cfg must contain either 'reactant_list_json' or 'reagent_file_list'"
        )
    return _load_reagent_lists_from_files(reagent_file_list)


# ──────────────────────────────────────────────────────────────────────────────
# CSV normalisation (shared convention across the standalone runners)
# ──────────────────────────────────────────────────────────────────────────────

def _normalize_ts_csv(df: pd.DataFrame, series_id: str) -> pd.DataFrame:
    """
    Ensure the result CSV has the columns expected by
    make_presentation_figures_13may.py: series_id, r1, r2, phase, step.
    """
    df = df.copy()
    if "series_id" not in df.columns:
        df["series_id"] = series_id
    if "r1" not in df.columns:
        for src in ("r1_smiles_key", "r1_smiles"):
            if src in df.columns:
                df["r1"] = df[src]
                break
    if "r2" not in df.columns:
        for src in ("r2_smiles_key", "r2_smiles"):
            if src in df.columns:
                df["r2"] = df[src]
                break
    if "phase" not in df.columns and "is_warmup" in df.columns:
        df["phase"] = df["is_warmup"].map(
            {True: "warmup", False: "search", 1: "warmup", 0: "search"}
        )
    if "timestamp" not in df.columns:
        if df.empty:
            df["timestamp"] = pd.Series(dtype="object")
        else:
            df["timestamp"] = datetime.now().isoformat()
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Single-series execution
# ──────────────────────────────────────────────────────────────────────────────

def _run_single_series(
    ts_config: Dict[str, Any],
    series_cfg: Dict[str, Any],
    output_dir: str,
    results_filename: str,
    log_filename: str,
) -> Dict[str, Any]:
    """
    Execute tabular TS for a single series.  This is the leaf function that
    actually creates and runs a TabularTSSampler.
    """
    series_id = str(series_cfg.get("series_id", "unknown"))
    reaction_name = series_cfg.get("reaction_name", "TabularTS_Reaction")

    sampling_method: str = str(ts_config.get("sampling_method", "tabular_ts"))
    is_batched = sampling_method == "tabular_ts_batched"

    # Hyper-parameters (from config, with defaults)
    num_warmup_trials: int = int(ts_config.get("num_warmup_trials", 1))
    num_cycles: int = int(ts_config.get("num_cycles", 50000))
    stop: int = int(ts_config.get("stop", 5000))
    seed: Optional[int] = ts_config.get("seed")
    max_warmup_pairs: Optional[int] = ts_config.get("max_warmup_pairs")
    save_incremental_csv: bool = bool(ts_config.get("save_incremental_csv", True))

    evaluator_class_name: str = ts_config.get("evaluator_class_name", "DatabaseLookupEvaluator")
    evaluator_arg: Dict[str, Any] = ts_config.get("evaluator_arg", {})

    append_timestamp = bool(ts_config.get("append_timestamp_to_filenames", False))
    if append_timestamp:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        name, ext = os.path.splitext(results_filename)
        results_filename = f"{name}_{ts}{ext}"
        name2, ext2 = os.path.splitext(log_filename)
        log_filename = f"{name2}_{ts}{ext2}"

    os.makedirs(output_dir, exist_ok=True)

    # ── Set up file logging ──────────────────────────────────────────────────
    log_path = os.path.join(output_dir, log_filename)

    class _FlushHandler(logging.FileHandler):
        def emit(self, record: logging.LogRecord) -> None:
            super().emit(record)
            self.flush()

    file_handler = _FlushHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    file_handler.setLevel(logging.INFO)
    ts_rws_logger = logging.getLogger("syndirella.sampling_methods.ts_rws")
    ts_rws_logger.addHandler(file_handler)
    ts_rws_logger.setLevel(logging.INFO)

    try:
        series_start_dt = datetime.now().isoformat()
        series_start_clock = time.monotonic()
        logger.info("=" * 60)
        logger.info("Tabular TS (%s) — series: %s", sampling_method, series_id)
        logger.info("  output_dir: %s", output_dir)
        logger.info("  results_filename: %s", results_filename)
        if is_batched:
            logger.info("  num_warmup_trials: %d  seed: %s", num_warmup_trials, seed)
        else:
            logger.info("  num_warmup_trials: %d  num_cycles: %d  stop: %d  seed: %s",
                        num_warmup_trials, num_cycles, stop, seed)

        # ── Build evaluator ──────────────────────────────────────────────────
        evaluator = _build_evaluator(evaluator_class_name, evaluator_arg)

        # ── Load reagents (reactant_list_json preferred; fallback: reagent_file_list) ──
        reagent_lists = _load_reagent_lists_from_series_cfg(series_cfg)
        for i, rl in enumerate(reagent_lists):
            logger.info("  Position %d: %d reagents", i, len(rl))

        # ── Per-series num_cycles via target_depth_pct * n_r1 * n_r2 ──────────
        target_depth_pct: Optional[float] = ts_config.get("target_depth_pct")
        if target_depth_pct is not None and len(reagent_lists) >= 2:
            n_r1 = len(reagent_lists[0])
            n_r2 = len(reagent_lists[1])
            per_series_space = n_r1 * n_r2
            num_cycles = max(500, math.ceil(target_depth_pct * per_series_space))
            stop = min(50000, max(5000, num_cycles * 5))
            logger.info(
                "target_depth_pct=%.4f * n_r1=%d * n_r2=%d → num_cycles=%d  stop=%d",
                target_depth_pct, n_r1, n_r2, num_cycles, stop,
            )

        # ── Create sampler ───────────────────────────────────────────────────
        sampler = TabularTSSampler(
            evaluator=evaluator,
            seed=seed,
            output_dir=output_dir,
            save_incremental_csv=save_incremental_csv,
            series_id=series_id,
        )
        sampler.read_reagents_from_lists(reagent_lists)

        # ── Warm-up ──────────────────────────────────────────────────────────
        logger.info("Starting warmup (num_warmup_trials=%d)", num_warmup_trials)
        warmup_start = datetime.now().isoformat()
        n_warmup = sampler.warm_up(
            num_warmup_trials=num_warmup_trials,
            results_filename=results_filename,
            max_warmup_pairs=max_warmup_pairs,
        )
        warmup_end = datetime.now().isoformat()
        logger.info("Warmup complete: %d pairs evaluated", n_warmup)

        # ── Search ───────────────────────────────────────────────────────────
        if is_batched:
            series_sampling: Dict[str, Any] = ts_config.get("series_sampling", {})
            plan = series_sampling.get(series_id)
            if plan is None:
                raise ValueError(
                    f"sampling_method={sampling_method!r} requires series_sampling[{series_id!r}] "
                    "with target_samples/batch_size/n_batches"
                )
            target_samples = int(plan["target_samples"])
            batch_size = int(plan["batch_size"])
            n_batches = int(plan.get("n_batches", ts_config.get("n_batches", 10)))
            logger.info(
                "Starting batched TS search (target_samples=%d, batch_size=%d, n_batches=%d)",
                target_samples, batch_size, n_batches,
            )
            search_rows = sampler.search_batched(
                target_samples=target_samples,
                batch_size=batch_size,
                n_batches=n_batches,
                results_filename=results_filename,
            )
            logger.info("Batched search complete: %d pairs evaluated", len(search_rows))
        else:
            logger.info("Starting serial TS search (num_cycles=%d, stop=%d)", num_cycles, stop)
            search_rows = sampler.search(
                num_cycles=num_cycles,
                stop=stop,
                results_filename=results_filename,
            )
            logger.info("Search complete: %d cycles run", len(search_rows))

        # ── Normalise CSV (add series_id, r1, r2 aliases if missing) ─────────
        results_path = os.path.join(output_dir, results_filename)
        if os.path.exists(results_path):
            try:
                df = pd.read_csv(results_path)
                df = _normalize_ts_csv(df, series_id)
                df.to_csv(results_path, index=False)
                logger.info("Normalised results CSV: %s (%d rows)", results_path, len(df))
            except Exception as e:
                logger.warning("Could not normalise results CSV: %s", e)

        series_end_dt = datetime.now().isoformat()
        series_wall = round(time.monotonic() - series_start_clock, 2)
        return {
            "start_time": series_start_dt,
            "end_time": series_end_dt,
            "wall_time_seconds": series_wall,
            "warmup_start": warmup_start,
            "warmup_end": warmup_end,
            "results_csv": results_path,
            "log_file": log_path,
            "n_warmup": int(n_warmup),
            "n_search_cycles": int(len(search_rows)),
        }

    finally:
        # Always remove our file handler so it doesn't accumulate across series
        ts_rws_logger.removeHandler(file_handler)
        file_handler.close()


# ──────────────────────────────────────────────────────────────────────────────
# Public entry point (mirrors run_rws_standalone)
# ──────────────────────────────────────────────────────────────────────────────

def run_tabular_ts_standalone(
    ts_config: Dict[str, Any],
    output_dir: str,
) -> None:
    """
    Run tabular Thompson Sampling, one independent sub-run per series.

    Args:
        ts_config:  Config dict (see generate_ts_baseline_configs.py for schema).
        output_dir: Root output directory; per-series sub-dirs are created under it.
    """
    series_list: List[Dict[str, Any]] = ts_config.get("series", [])
    if not series_list:
        raise ValueError("ts_config must contain a non-empty 'series' list")

    os.makedirs(output_dir, exist_ok=True)

    base_results_filename: str = str(ts_config.get("results_filename", "ts_results.csv"))
    base_log_filename: str = str(ts_config.get("log_filename", "ts_logs.txt"))
    save_incremental_csv: bool = bool(ts_config.get("save_incremental_csv", True))

    # ── Already in isolated single-series mode ────────────────────────────────
    if bool(ts_config.get("_isolated_series_execution", False)):
        series_cfg = series_list[0]
        series_id = str(series_cfg.get("series_id", "series_00"))
        isolated_meta = _run_single_series(
            ts_config=ts_config,
            series_cfg=series_cfg,
            output_dir=output_dir,
            results_filename=base_results_filename,
            log_filename=base_log_filename,
        )
        summary_path = os.path.join(output_dir, "run_summary.json")
        isolated_summary = {
            "sampling_method": ts_config.get("sampling_method", "tabular_ts"),
            "isolated_series_execution": True,
            "series_id": series_id,
            **isolated_meta,
            **_hardware_stats(),
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(isolated_summary, f, indent=2)
        logger.info("Wrote tabular TS run summary → %s", summary_path)
        return

    # ── Multi-series: run each series in isolation ────────────────────────────
    logger.info(
        "Multi-series tabular TS config: %d series.  Running isolated per-series searches.",
        len(series_list),
    )

    merged_frames: List[pd.DataFrame] = []
    per_series_outputs: Dict[str, Dict[str, Any]] = {}
    run_start_time = time.monotonic()
    run_start_dt = datetime.now().isoformat()

    for idx, series_cfg in enumerate(series_list, start=1):
        sid = str(series_cfg.get("series_id", f"series_{idx:02d}"))
        stem, ext = os.path.splitext(base_results_filename)
        child_results_filename = f"{stem}_{sid}{ext}"
        child_log_filename = f"{os.path.splitext(base_log_filename)[0]}_{sid}.txt"

        child_config = copy.deepcopy(ts_config)
        child_config["_isolated_series_execution"] = True
        child_config["series"] = [series_cfg]
        child_config["results_filename"] = child_results_filename
        child_config["log_filename"] = child_log_filename
        child_config["append_timestamp_to_filenames"] = False

        series_output_dir = os.path.join(output_dir, sid)
        logger.info("Running isolated TS series %s (%d/%d)", sid, idx, len(series_list))
        series_start = time.monotonic()

        run_tabular_ts_standalone(
            ts_config=child_config,
            output_dir=series_output_dir,
        )
        series_wall = round(time.monotonic() - series_start, 2)

        child_results_path = os.path.join(series_output_dir, child_results_filename)
        child_summary_path = os.path.join(series_output_dir, "run_summary.json")
        child_summary: Dict[str, Any] = {}
        if os.path.exists(child_summary_path):
            try:
                with open(child_summary_path, "r", encoding="utf-8") as f:
                    child_summary = json.load(f)
            except Exception as e:
                logger.warning("Could not read child TS summary %s: %s", child_summary_path, e)
        per_series_outputs[sid] = {
            "output_dir": series_output_dir,
            "results_csv": child_results_path,
            "wall_time_seconds": series_wall,
            "warmup_start": child_summary.get("warmup_start"),
            "warmup_end": child_summary.get("warmup_end"),
            "start_time": child_summary.get("start_time"),
            "end_time": child_summary.get("end_time"),
        }

        if save_incremental_csv and os.path.exists(child_results_path):
            try:
                child_df = pd.read_csv(child_results_path)
                child_df = _normalize_ts_csv(child_df, sid)
                child_df["isolated_series_run"] = True
                merged_frames.append(child_df)
            except Exception as e:
                logger.warning("Could not read per-series results %s: %s", child_results_path, e)

    # ── Merge and write combined CSV ──────────────────────────────────────────
    if save_incremental_csv:
        merged_path = os.path.join(output_dir, base_results_filename)
        merged_df = pd.concat(merged_frames, ignore_index=True) if merged_frames else pd.DataFrame()
        if "timestamp" not in merged_df.columns:
            merged_df["timestamp"] = pd.Series(dtype="object")
        merged_df.to_csv(merged_path, index=False)
        logger.info("Saved merged tabular TS results → %s (%d rows)", merged_path, len(merged_df))
    else:
        merged_path = ""

    # ── Summary JSON ──────────────────────────────────────────────────────────
    summary_path = os.path.join(output_dir, "run_summary.json")
    summary = {
        "sampling_method": ts_config.get("sampling_method", "tabular_ts"),
        "isolated_series_execution": True,
        "n_series": len(series_list),
        "save_incremental_csv": save_incremental_csv,
        "merged_results_csv": merged_path,
        "start_time": run_start_dt,
        "end_time": datetime.now().isoformat(),
        "wall_time_seconds": round(time.monotonic() - run_start_time, 2),
        **_hardware_stats(),
        "per_series": per_series_outputs,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Wrote tabular TS run summary → %s", summary_path)
