import argparse
import csv
import gzip
import importlib
import json
import logging
import math
import os
import pickle
import random
import shutil
import time
import copy
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from syndirella.sampling_methods.surrogate_al.features import (
    featurize_smiles_maccs,
    featurize_smiles_morgan,
    featurize_smiles_morgan_onehot_series,
)
from syndirella.sampling_methods.surrogate_al.model import (
    FFNNMVESurrogate,
    MultiTaskFFNNMVESurrogate,
    RFSurrogate,
    validate_ffnn_mve_config,
)
from syndirella.sampling_methods.acquisition import (
    compute_cooling_gamma,
    compute_roulette_probabilities,
)
from syndirella.sampling_methods.reagent_utils import create_reagents, create_reagents_from_list
from syndirella.sampling_methods.warmup import matrix_warmup_round

logger = logging.getLogger(__name__)

DEFAULT_EPSILON = 0.05
DEFAULT_RF_N_ESTIMATORS = 100
DEFAULT_RF_MAX_DEPTH = 8
SUPPORTED_SURROGATE_MODELS = {"rf", "ffnn_mve"}
SUPPORTED_ACQUISITION_FUNCTIONS = {"ts", "rws"}
DEFAULT_ACQUISITION_FUNCTION = "ts"
SUPPORTED_FEATURIZATIONS = {"morgan", "morgan_ohe_series", "maccs", "maccs_ohe_series"}
DEFAULT_FEATURIZATION = "morgan"
# Cooling-RWS acquisition defaults (temperature schedule for surrogate-AL)
DEFAULT_RWS_COOLING_SCHEDULE = "exponential"
SUPPORTED_RWS_COOLING_SCHEDULES = {"exponential", "linear", "cosine"}
DEFAULT_RWS_GAMMA_0 = 1.0      # initial temperature (high → more exploration)
DEFAULT_RWS_GAMMA_MIN = 0.05   # minimum temperature (low → exploitation / near-argmax)
DEFAULT_RWS_GAMMA_DECAY = 0.97 # per-round multiplicative decay (exponential schedule)


def load_evaluator(evaluator_class_name: str, evaluator_arg: Dict[str, Any]):
    """
    Build the evaluator named in the config.

    When evaluator_arg carries `series_overrides`, one evaluator is built per
    series and wrapped in a PerSeriesEvaluator. A paired run (across_series or
    multitask) scores every series through one evaluator object, and a
    placing evaluator holds a scaffold, a reaction and a template, so without
    this every series would be scored against the first one's chemistry.

    Each series' arguments are the shared ones updated by that series' entry,
    so common settings (n_cores, aggregate, the pose evaluator) are written once.
    """
    module = importlib.import_module("syndirella.sampling_methods.evaluators")
    evaluator_class = getattr(module, evaluator_class_name)

    overrides = None
    if isinstance(evaluator_arg, dict):
        overrides = evaluator_arg.get("series_overrides")
    if not overrides:
        return evaluator_class(evaluator_arg)

    if not isinstance(overrides, dict):
        raise ValueError(
            "evaluator_arg.series_overrides must be a JSON object keyed by series_id."
        )

    shared = {k: v for k, v in evaluator_arg.items() if k != "series_overrides"}
    per_series = {}
    for sid, series_arg in overrides.items():
        if not isinstance(series_arg, dict):
            raise ValueError(
                f"evaluator_arg.series_overrides[{sid}] must be a JSON object."
            )
        merged = dict(shared)
        merged.update(series_arg)
        per_series[sid] = evaluator_class(merged)
    logger.info(
        "Built one %s per series for %s.",
        evaluator_class_name, sorted(per_series),
    )
    return module.PerSeriesEvaluator(per_series)


def _stable_text_hash(text: str) -> int:
    return sum((i + 1) * ord(ch) for i, ch in enumerate(text))


def _rf_seed(base_seed: int, group_name: str) -> int:
    return int((base_seed + _stable_text_hash(group_name)) % 2147483647)


def _coerce_positive_int(config: Dict[str, Any], key: str) -> int:
    value = config.get(key)
    if not isinstance(value, int) or value <= 0:
        raise ValueError(f"{key} must be a positive integer, got {value}")
    return value


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (float, int)) and not isinstance(value, bool)


def validate_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Strictly validate SALSA RF config semantics."""
    sm = config.get("sampling_method")
    if sm is None:
        sm = config.get("sampling", {}).get("method")

    if sm != "surrogate_al":
        raise ValueError(f"sampling_method must be 'surrogate_al', got {sm}")

    if "norm_mode" in config:
        raise ValueError(
            "norm_mode is no longer supported by run-surrogate-al. "
            "Score normalization must be performed outside the sampling run "
            "(e.g. during data preparation), not inside the SALSA loop."
        )

    if "surrogate_model" not in config:
        raise ValueError("Config is missing required field: surrogate_model")
    surrogate_model = config["surrogate_model"]
    if surrogate_model not in SUPPORTED_SURROGATE_MODELS:
        raise ValueError(
            "surrogate_model must be one of "
            f"{sorted(SUPPORTED_SURROGATE_MODELS)}, got {surrogate_model}"
        )

    mode = config.get("training_mode")
    if mode not in {"independent", "across_series", "multitask"}:
        raise ValueError(
            f"training_mode must be 'independent', 'across_series', or 'multitask', got {mode!r}"
        )

    series = config.get("series")
    if not isinstance(series, list) or len(series) == 0:
        raise ValueError("config must contain a non-empty 'series' list")

    series_ids = set()
    for s in series:
        sid = s.get("series_id")
        if not sid:
            raise ValueError("All series must include a non-empty 'series_id'")
        if sid in series_ids:
            raise ValueError(f"Duplicate series_id found: {sid}")
        series_ids.add(sid)

        reagent_file_list = s.get("reagent_file_list")
        reactant_list_json = s.get("reactant_list_json")
        has_reagent_files = isinstance(reagent_file_list, list) and len(reagent_file_list) == 2
        has_reactant_json = isinstance(reactant_list_json, str) and bool(reactant_list_json.strip())
        if not has_reagent_files and not has_reactant_json:
            raise NotImplementedError(
                "surrogate_al series must provide either reactant_list_json or "
                "reagent_file_list (length == 2)"
            )
        # reaction_name and reaction_smarts are optional — not required by the SALSA runner

    if mode == "independent":
        if config.get("across_series_groups"):
            raise ValueError("across_series_groups must be absent or empty in independent mode")
    elif mode == "multitask":
        if config.get("across_series_groups"):
            raise ValueError("across_series_groups must not be set in multitask mode")
        if len(series_ids) < 2:
            raise ValueError(
                f"training_mode='multitask' requires at least 2 series, got {len(series_ids)}"
            )
    else:  # across_series
        groups = config.get("across_series_groups")
        if not isinstance(groups, dict) or len(groups) == 0:
            raise ValueError("across_series_groups must be explicit and non-empty in across_series mode")

        assignment_counts: Dict[str, int] = {}
        for group_name, items in groups.items():
            if not isinstance(items, list) or len(items) == 0:
                raise ValueError(f"Group {group_name} must contain at least one side assignment")
            for item in items:
                if not isinstance(item, str) or ":" not in item:
                    raise ValueError(f"across_series assignment '{item}' must be 'series_id:r1' or 'series_id:r2'")
                sid, side = item.split(":", 1)
                if sid not in series_ids:
                    raise ValueError(f"across_series_groups references unknown series_id: {sid}")
                if side not in {"r1", "r2"}:
                    raise ValueError(f"Invalid side in across_series_groups: {item}")
                assignment_counts[item] = assignment_counts.get(item, 0) + 1

        for sid in series_ids:
            for side in ["r1", "r2"]:
                side_key = f"{sid}:{side}"
                count = assignment_counts.get(side_key, 0)
                if count == 0:
                    raise ValueError(f"Side {side_key} is missing from across_series_groups")
                if count > 1:
                    raise ValueError(f"Side {side_key} is assigned multiple times in across_series_groups")

    required = [
        "num_warmup_trials",
        "max_products_to_evaluate",
        "evaluator_class_name",
        "evaluator_arg",
        "output",
        "results_filename",
    ]
    for req in required:
        if req not in config:
            raise ValueError(f"Config is missing required field: {req}")

    # A paired run scores every series through one evaluator object. An
    # evaluator that places its own products carries a scaffold, a reaction and
    # a template, so without per-series arguments series B would be scored
    # against series A's chemistry -- and silently, as NaNs rather than an
    # error. Refuse the config instead.
    from syndirella.sampling_methods.evaluators import SERIES_SPECIFIC_EVALUATORS

    if (
        mode in {"across_series", "multitask"}
        and len(series) > 1
        and config["evaluator_class_name"] in SERIES_SPECIFIC_EVALUATORS
        and not (config.get("evaluator_arg") or {}).get("series_overrides")
    ):
        raise ValueError(
            f"training_mode '{mode}' runs {len(series)} series through one "
            f"{config['evaluator_class_name']}, which places its own products and "
            f"so is tied to one scaffold, reaction and template. Give each series "
            f"its own settings under evaluator_arg.series_overrides, keyed by "
            f"series_id ({sorted(series_ids)}); shared settings stay alongside it. "
            f"Without this every series would be scored against the first one's "
            f"chemistry."
        )

    # Hard requirement from requested ablation: at least one warmup trial per reagent.
    warmup_trials = _coerce_positive_int(config, "num_warmup_trials")
    if warmup_trials < 1:
        raise ValueError("num_warmup_trials must be >= 1")

    _coerce_positive_int(config, "max_products_to_evaluate")

    epsilon = config.get("epsilon", DEFAULT_EPSILON)
    if not _is_real_number(epsilon):
        raise ValueError(f"epsilon must be numeric, got {epsilon}")
    epsilon = float(epsilon)
    if surrogate_model == "rf" and not math.isclose(epsilon, DEFAULT_EPSILON, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"epsilon must be exactly {DEFAULT_EPSILON} for RF ablation, got {epsilon}")

    # NOTE: top-level "batch_size" is not validated here — for pooled/multitask
    # configs the per-series batch sizes (series_sampling[*].batch_size) differ,
    # so a single positive-int requirement on this field doesn't make sense. It
    # is still read below for the optional strict-batching cross-check.
    batch_size = config.get("batch_size", 1)

    n_batches = config.get("n_batches", 10)
    if not isinstance(n_batches, int) or n_batches <= 0:
        raise ValueError(f"n_batches must be a positive integer, got {n_batches}")

    if surrogate_model == "ffnn_mve":
        config["ffnn_mve"] = validate_ffnn_mve_config(config.get("ffnn_mve"))
    elif "ffnn_mve" in config and config["ffnn_mve"] is not None:
        # Validate explicit ffnn_mve blocks even when RF is selected so malformed configs fail loudly.
        validate_ffnn_mve_config(config["ffnn_mve"])

    if mode == "multitask" and surrogate_model != "ffnn_mve":
        raise ValueError(
            f"training_mode='multitask' requires surrogate_model='ffnn_mve', got {surrogate_model!r}"
        )

    acq_fn = config.get("acquisition_function", DEFAULT_ACQUISITION_FUNCTION)
    if not isinstance(acq_fn, str) or acq_fn not in SUPPORTED_ACQUISITION_FUNCTIONS:
        raise ValueError(
            f"acquisition_function must be one of {sorted(SUPPORTED_ACQUISITION_FUNCTIONS)}, got {acq_fn!r}"
        )
    config["acquisition_function"] = acq_fn

    # Featurization
    featurization = config.get("featurization", DEFAULT_FEATURIZATION)
    if not isinstance(featurization, str) or featurization not in SUPPORTED_FEATURIZATIONS:
        raise ValueError(
            f"featurization must be one of {sorted(SUPPORTED_FEATURIZATIONS)}, got {featurization!r}"
        )
    config["featurization"] = featurization

    # RWS-acquisition cooling-schedule params (only meaningful when acq_fn == "rws",
    # but normalized here so the pipeline can read them unconditionally).
    if acq_fn == "rws":
        if surrogate_model != "ffnn_mve":
            raise ValueError(
                "acquisition_function='rws' requires surrogate_model='ffnn_mve' "
                "(RF surrogate has no predictive variance for Boltzmann weighting)."
            )
    rws_cooling_schedule = config.get("rws_cooling_schedule", DEFAULT_RWS_COOLING_SCHEDULE)
    if not isinstance(rws_cooling_schedule, str) or rws_cooling_schedule not in SUPPORTED_RWS_COOLING_SCHEDULES:
        raise ValueError(
            f"rws_cooling_schedule must be one of {sorted(SUPPORTED_RWS_COOLING_SCHEDULES)}, "
            f"got {rws_cooling_schedule!r}"
        )
    config["rws_cooling_schedule"] = rws_cooling_schedule
    rws_gamma_0 = float(config.get("rws_gamma_0", DEFAULT_RWS_GAMMA_0))
    if rws_gamma_0 <= 0.0:
        raise ValueError(f"rws_gamma_0 must be a positive number, got {rws_gamma_0}")
    config["rws_gamma_0"] = rws_gamma_0
    rws_gamma_min = float(config.get("rws_gamma_min", DEFAULT_RWS_GAMMA_MIN))
    if rws_gamma_min <= 0.0 or rws_gamma_min > rws_gamma_0:
        raise ValueError(
            f"rws_gamma_min must satisfy 0 < rws_gamma_min <= rws_gamma_0 ({rws_gamma_0}), "
            f"got {rws_gamma_min}"
        )
    config["rws_gamma_min"] = rws_gamma_min
    rws_gamma_decay = float(config.get("rws_gamma_decay", DEFAULT_RWS_GAMMA_DECAY))
    if not (0.0 < rws_gamma_decay <= 1.0):
        raise ValueError(
            f"rws_gamma_decay must satisfy 0 < rws_gamma_decay <= 1.0, got {rws_gamma_decay}"
        )
    config["rws_gamma_decay"] = rws_gamma_decay

    # Optional strict batching schema: if present, cross-check against native keys.
    batching = config.get("batching")
    if batching is not None:
        if not isinstance(batching, dict):
            raise ValueError("Config 'batching' must be a JSON object")
        required_batching_fields = [
            "policy_name",
            "mode",
            "k_per_series",
            "base_batches_B",
            "effective_batch_size_molecules",
            "effective_max_products_to_evaluate",
            "budget_formula",
        ]
        for field in required_batching_fields:
            if field not in batching:
                raise ValueError(f"Config 'batching' is missing required field: {field}")
        effective_batch = batching["effective_batch_size_molecules"]
        effective_max = batching["effective_max_products_to_evaluate"]
        if not isinstance(effective_batch, int) or effective_batch <= 0:
            raise ValueError(
                f"batching.effective_batch_size_molecules must be a positive integer, got {effective_batch}"
            )
        if not isinstance(effective_max, int) or effective_max <= 0:
            raise ValueError(
                f"batching.effective_max_products_to_evaluate must be a positive integer, got {effective_max}"
            )
        if batch_size != effective_batch:
            raise ValueError(
                f"Strict batching mismatch: batch_size={batch_size} != "
                f"batching.effective_batch_size_molecules={effective_batch}. "
                "Fix the config so these values agree."
            )
        native_max = config.get("max_products_to_evaluate")
        if native_max != effective_max:
            raise ValueError(
                f"Strict batching mismatch: max_products_to_evaluate={native_max} != "
                f"batching.effective_max_products_to_evaluate={effective_max}. "
                "Fix the config so these values agree."
            )

    raw_log = config.get("log_training_loss", False)
    if not isinstance(raw_log, bool):
        raise ValueError(
            f"log_training_loss must be a boolean (true/false), got {raw_log!r}"
        )
    if raw_log and config["surrogate_model"] == "rf":
        raise ValueError(
            "log_training_loss=true is not supported for surrogate_model='rf' "
            "(RF has no epoch-level training loss). Remove the flag or switch to ffnn_mve."
        )
    config["log_training_loss"] = raw_log

    return config


def _build_group_map(config: Dict[str, Any], series_ids: List[str]) -> Dict[str, str]:
    mode = config["training_mode"]
    group_map: Dict[str, str] = {}
    if mode == "independent":
        for sid in series_ids:
            group_map[f"{sid}:r1"] = f"{sid}_r1"
            group_map[f"{sid}:r2"] = f"{sid}_r2"
    elif mode == "multitask":
        for sid in series_ids:
            group_map[f"{sid}:r1"] = "r1_mt"
            group_map[f"{sid}:r2"] = "r2_mt"
    else:  # across_series
        for group_name, items in config["across_series_groups"].items():
            for item in items:
                group_map[item] = group_name
    return group_map


def _safe_evaluate(
    evaluator,
    r1_smi: str,
    r2_smi: str,
    sid: str,
    cache: Optional[Dict[Tuple[str, str, str], float]] = None,
) -> float:
    """Score one product, preferring a score already batched into `cache`."""
    key = (r1_smi, r2_smi, sid)
    if cache is not None and key in cache:
        score = cache.pop(key)
    else:
        score = evaluator.evaluate(pd.Series(), r1_smiles=r1_smi, r2_smiles=r2_smi, series_id=sid)
    if pd.isna(score) or math.isnan(score):
        return float("nan")
    return float(score)


def _prefetch_scores(
    evaluator,
    items: List[Tuple[str, str, str]],
    cache: Dict[Tuple[str, str, str], float],
) -> float:
    """
    Score a batch of products in one evaluator call, into `cache`.

    This is what makes real placement affordable: placing a batch parallelises
    across cores, while placing one product at a time does not. Returns the
    seconds spent scoring, so the caller can keep the timing breakdown honest.

    On any failure the cache is left untouched and _safe_evaluate falls back to
    scoring product by product, so batching can change throughput but never
    results.
    """
    pending = [it for it in items if it not in cache]
    if not pending:
        return 0.0
    t0 = time.perf_counter()
    try:
        scores = evaluator.evaluate_batch(pending)
    except Exception as exc:
        logger.warning(
            "evaluate_batch failed (%s); falling back to per-product scoring.", exc
        )
        return time.perf_counter() - t0
    elapsed = time.perf_counter() - t0
    if len(scores) != len(pending):
        logger.warning(
            "evaluate_batch returned %d scores for %d products; falling back to "
            "per-product scoring.",
            len(scores),
            len(pending),
        )
        return elapsed
    for it, score in zip(pending, scores):
        cache[it] = score
    return elapsed


def _load_reagent_lists_from_reactant_json(series_cfg: Dict[str, Any]) -> Optional[List[List[str]]]:
    """Load [r1_smiles, r2_smiles] for a series from reactant_list_json."""
    json_path = series_cfg.get("reactant_list_json")
    if not json_path:
        return None
    if not os.path.exists(json_path):
        raise RuntimeError(
            f"reactant_list_json not found: {json_path}. "
            "Run create_reactant_lists.py before launching surrogate_al."
        )

    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    target_sid = str(series_cfg.get("series_id", ""))
    entry = next(
        (s for s in payload.get("series", []) if str(s.get("series_id", "")) == target_sid),
        None,
    )
    if entry is None:
        raise RuntimeError(
            f"series_id={target_sid!r} not found in reactant_list_json {json_path}"
        )

    r1_smiles = entry.get("r1_smiles", [])
    r2_smiles = entry.get("r2_smiles", [])
    if not r1_smiles or not r2_smiles:
        raise RuntimeError(
            f"reactant_list_json has empty r1/r2 for series_id={target_sid!r}"
        )
    return [r1_smiles, r2_smiles]


def _merge_series_loss_csvs(series_list: List[Dict], output_dir: str, parent_loss_csv_path: str) -> None:
    frames = []
    for series_cfg in series_list:
        sid = str(series_cfg["series_id"])
        per_series_csv = os.path.join(output_dir, sid, "training_loss.csv")
        if os.path.exists(per_series_csv):
            frames.append(pd.read_csv(per_series_csv))
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(parent_loss_csv_path, index=False)


def _run_isolated_independent_series(config: Dict[str, Any], config_path: str) -> None:
    """
    Fan out independent-mode runs into one fully isolated run per series.

    This preserves the input config schema while ensuring there is no cross-series
    selection step in independent mode.
    """
    output_root = str(config["output"])
    results_filename = str(config["results_filename"])
    keep_isolated_series_outputs = bool(config.get("keep_isolated_series_outputs", True))
    os.makedirs(output_root, exist_ok=True)

    merged_frames: List[pd.DataFrame] = []
    per_series_summaries: Dict[str, Any] = {}

    series_list = list(config["series"])
    logger.info(
        "Independent mode with %d series detected. Running fully isolated per-series searches.",
        len(series_list),
    )

    for idx, series_cfg in enumerate(series_list, start=1):
        sid = str(series_cfg["series_id"])
        series_output = os.path.join(output_root, sid)
        os.makedirs(series_output, exist_ok=True)

        series_config = copy.deepcopy(config)
        series_config["series"] = [series_cfg]
        series_config["output"] = series_output
        series_config["_isolated_series_execution"] = True

        series_results_filename = results_filename
        if len(series_list) > 1:
            stem, ext = os.path.splitext(results_filename)
            series_results_filename = f"{stem}_{sid}{ext}"
        series_config["results_filename"] = series_results_filename

        series_config_path = os.path.join(series_output, f"isolated_config_{sid}.json")
        with open(series_config_path, "w", encoding="utf-8") as f:
            json.dump(series_config, f, indent=2)

        logger.info(
            "Running isolated surrogate_al series %s (%d/%d) with config %s",
            sid,
            idx,
            len(series_list),
            series_config_path,
        )
        run_surrogate_al_pipeline(series_config_path)

        child_results_path = os.path.join(series_output, series_results_filename)
        if not os.path.exists(child_results_path):
            raise RuntimeError(f"Isolated series run did not produce results CSV: {child_results_path}")

        child_df = pd.read_csv(child_results_path)
        if "series_id" not in child_df.columns:
            child_df["series_id"] = sid
        child_df["isolated_series_run"] = True
        merged_frames.append(child_df)

        child_summary_path = os.path.join(series_output, "run_summary.json")
        if os.path.exists(child_summary_path):
            with open(child_summary_path, "r", encoding="utf-8") as f:
                per_series_summaries[sid] = json.load(f)
        else:
            per_series_summaries[sid] = {"results_csv": child_results_path}

    merged_df = pd.concat(merged_frames, ignore_index=True) if merged_frames else pd.DataFrame()
    merged_results_path = os.path.join(output_root, results_filename)
    merged_df.to_csv(merged_results_path, index=False)

    summary_path = os.path.join(output_root, "run_summary.json")

    # Aggregate timing across all per-series runs
    agg_total = 0.0
    agg_scoring = 0.0
    agg_training = 0.0
    agg_inference = 0.0
    has_timing = False
    for s in per_series_summaries.values():
        if s.get("total_time") is not None:
            agg_total += s["total_time"]
        tb = s.get("timing_breakdown")
        if tb:
            has_timing = True
            agg_scoring += tb.get("scoring_seconds", 0.0)
            agg_training += tb.get("training_seconds", 0.0)
            agg_inference += tb.get("inference_seconds", 0.0)

    summary = {
        "sampling_method": "surrogate_al",
        "surrogate_model": config["surrogate_model"],
        "training_mode": "independent",
        "isolated_series_execution": True,
        "n_series": len(series_list),
        "n_evaluated": int(len(merged_df)),
        "total_time": agg_total if agg_total > 0 else None,
        "timing_breakdown": {
            "scoring_seconds": agg_scoring,
            "training_seconds": agg_training,
            "inference_seconds": agg_inference,
        } if has_timing else None,
        "config_path": config_path,
        "output_paths": {
            "results_csv": merged_results_path,
            "summary_json": summary_path,
        },
        "per_series": per_series_summaries,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if not keep_isolated_series_outputs:
        for series_cfg in series_list:
            sid = str(series_cfg["series_id"])
            series_output = os.path.join(output_root, sid)
            if os.path.isdir(series_output):
                shutil.rmtree(series_output)
        logger.info("Removed isolated per-series output directories after merge (keep_isolated_series_outputs=false)")

    logger.info("Isolated independent runs complete. Wrote merged results to %s", merged_results_path)


def run_surrogate_al_pipeline(config_path: str, evaluator=None):
    """
    Run the surrogate active-learning loop from a config file.

    `evaluator`, when given, is used instead of constructing one from
    evaluator_class_name. The pipeline passes a live PlacementEvaluator this
    way: it holds RDKit molecules and scaffold placements, which have no JSON
    representation to put in a config file.
    """
    pipeline_t0 = time.perf_counter()

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    config = validate_config(config)

    output_dir = config["output"]
    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, config["results_filename"])

    # Skip-if-done: if a completed run_summary.json already exists, skip this run.
    # This lets orchestrators re-submit jobs and only run seeds whose output is missing.
    # Bypass when checkpoint.resume=true so that a run can be resumed to a higher
    # depth threshold even after a prior depth threshold wrote run_summary.json.
    _resume_requested = bool(config.get("checkpoint", {}).get("resume", False))
    if config.get("skip_if_done", False) and not _resume_requested:
        _summary_path = os.path.join(output_dir, "run_summary.json")
        if os.path.isfile(_summary_path):
            logger.info(
                "skip_if_done=true and run_summary.json found at %s — skipping run.",
                _summary_path,
            )
            return

    log_training_loss = config["log_training_loss"]
    loss_csv_path: Optional[str] = None
    if log_training_loss:
        loss_csv_path = os.path.join(output_dir, "training_loss.csv")
        if not os.path.exists(loss_csv_path):
            with open(loss_csv_path, "w", newline="", encoding="utf-8") as _f:
                csv.writer(_f).writerow(
                    ["al_round", "group", "epoch", "train_loss_mean", "val_loss"]
                )

    seed = int(config.get("seed", 1001))
    random.seed(seed)
    np.random.seed(seed)

    mode = config["training_mode"]
    surrogate_model = config["surrogate_model"]

    if (
        mode == "independent"
        and len(config["series"]) > 1
        and not bool(config.get("_isolated_series_execution", False))
    ):
        _run_isolated_independent_series(config=config, config_path=config_path)
        if log_training_loss and loss_csv_path is not None:
            _merge_series_loss_csvs(config["series"], output_dir, loss_csv_path)
        return

    if evaluator is None:
        evaluator = load_evaluator(config["evaluator_class_name"], config["evaluator_arg"])
    else:
        logger.info(
            "Using the evaluator supplied by the caller (%s); "
            "evaluator_class_name in the config is recorded but not used.",
            type(evaluator).__name__,
        )

    logger.info(
        "Starting surrogate_al pipeline in %s mode with surrogate_model=%s",
        mode,
        surrogate_model,
    )

    series_configs = {s["series_id"]: s for s in config["series"]}
    series_ids = list(series_configs.keys())
    group_map = _build_group_map(config, series_ids)
    unique_groups = sorted(set(group_map.values()))

    epsilon = float(config.get("epsilon", DEFAULT_EPSILON))
    batch_size = int(config.get("batch_size", 1))
    n_batches = int(config.get("n_batches", 10))
    warmup_trials = int(config["num_warmup_trials"])
    max_products = int(config["max_products_to_evaluate"])

    # Optional depth-threshold stopping: stop when any series reaches
    # ceil(target_depth_pct × series_total_products) post-warmup evaluations.
    _raw_depth = config.get("target_depth_pct")
    target_depth_pct: Optional[float] = float(_raw_depth) if _raw_depth is not None else None

    batching_config = config.get("batching")  # Optional strict batching object
    batch_policy = batching_config["policy_name"] if batching_config else "unspecified"
    acquisition_function = config.get("acquisition_function", DEFAULT_ACQUISITION_FUNCTION)
    featurization = config.get("featurization", DEFAULT_FEATURIZATION)
    rws_cooling_schedule = config.get("rws_cooling_schedule", DEFAULT_RWS_COOLING_SCHEDULE)
    rws_gamma_0 = float(config.get("rws_gamma_0", DEFAULT_RWS_GAMMA_0))
    rws_gamma_min = float(config.get("rws_gamma_min", DEFAULT_RWS_GAMMA_MIN))
    rws_gamma_decay = float(config.get("rws_gamma_decay", DEFAULT_RWS_GAMMA_DECAY))

    logger.info(
        "Acquisition config: surrogate_model=%s acq_fn=%s featurization=%s epsilon=%.2f batch_size=%d warmup_trials=%d max_products=%d",
        surrogate_model,
        acquisition_function,
        featurization,
        epsilon,
        batch_size,
        warmup_trials,
        max_products,
    )
    if acquisition_function == "rws":
        logger.info(
            "=== Cooling-RWS temperature schedule: schedule=%s  gamma_0=%.3f  gamma_min=%.4f  gamma_decay=%.4f ===",
            rws_cooling_schedule,
            rws_gamma_0,
            rws_gamma_min,
            rws_gamma_decay,
        )

    reagents_store: Dict[str, Dict[str, Dict[str, Any]]] = {}
    features: Dict[str, np.ndarray] = {}
    series_total_products: Dict[str, int] = {}

    for sid in series_ids:
        cfg = series_configs[sid]
        logger.info("Loading reagents for series %s", sid)
        from_json = _load_reagent_lists_from_reactant_json(cfg)
        if from_json is not None:
            r1_list = create_reagents_from_list(from_json[0])
            r2_list = create_reagents_from_list(from_json[1])
        else:
            r1_list = create_reagents(cfg["reagent_file_list"][0])
            r2_list = create_reagents(cfg["reagent_file_list"][1])

        if not r1_list or not r2_list:
            raise ValueError(f"Empty reagent list found for series {sid}")

        reagents_store[sid] = {"r1": {}, "r2": {}}
        for side, r_list in [("r1", r1_list), ("r2", r2_list)]:
            for r in r_list:
                smi = r.smiles.strip()
                if smi not in features:
                    if featurization in ("maccs", "maccs_ohe_series"):
                        features[smi] = featurize_smiles_maccs(smi)
                    else:
                        features[smi] = featurize_smiles_morgan(
                            smi,
                            radius=3,
                            n_bits=2048,
                        )
                reagents_store[sid][side][smi] = r

        n_r1 = len(reagents_store[sid]["r1"])
        n_r2 = len(reagents_store[sid]["r2"])
        series_total_products[sid] = n_r1 * n_r2
        logger.info(
            "Series %s reagent counts: r1=%d, r2=%d, candidate_products=%d",
            sid,
            n_r1,
            n_r2,
            series_total_products[sid],
        )

    n_total_products = int(sum(series_total_products.values()))
    logger.info("Total candidate product universe size: %d", n_total_products)
    if n_total_products == 0:
        raise ValueError("Empty candidate universe")

    # Fixed-batch per-series plan for surrogate AL methods.
    # Each series uses:
    #   target_samples = ceil(threshold * n_products)
    #   batch_size     = ceil(target_samples / n_batches)
    series_sampling_cfg = config.get("series_sampling", {})
    if series_sampling_cfg is None:
        series_sampling_cfg = {}
    if not isinstance(series_sampling_cfg, dict):
        raise ValueError("series_sampling must be a JSON object keyed by series_id")

    series_sampling_plan: Dict[str, Dict[str, Any]] = {}
    for sid in series_ids:
        sid_cfg = series_sampling_cfg.get(sid, {})
        if sid_cfg is None:
            sid_cfg = {}
        if not isinstance(sid_cfg, dict):
            raise ValueError(f"series_sampling[{sid}] must be an object")

        n_products_sid = int(sid_cfg.get("n_products", series_total_products[sid]))
        threshold_sid = float(sid_cfg.get("threshold", target_depth_pct if target_depth_pct is not None else 0.0))
        n_batches_sid = int(sid_cfg.get("n_batches", n_batches))
        target_samples_sid = int(
            sid_cfg.get("target_samples", math.ceil(threshold_sid * n_products_sid))
        )
        batch_size_sid = int(
            sid_cfg.get(
                "batch_size",
                math.ceil(target_samples_sid / n_batches_sid) if target_samples_sid > 0 else 0,
            )
        )

        if n_products_sid < 0:
            raise ValueError(f"series_sampling[{sid}].n_products must be >= 0, got {n_products_sid}")
        if threshold_sid < 0.0:
            raise ValueError(f"series_sampling[{sid}].threshold must be >= 0, got {threshold_sid}")
        if n_batches_sid <= 0:
            raise ValueError(f"series_sampling[{sid}].n_batches must be > 0, got {n_batches_sid}")
        if target_samples_sid < 0:
            raise ValueError(f"series_sampling[{sid}].target_samples must be >= 0, got {target_samples_sid}")
        if batch_size_sid < 0:
            raise ValueError(f"series_sampling[{sid}].batch_size must be >= 0, got {batch_size_sid}")

        series_sampling_plan[sid] = {
            "n_products": n_products_sid,
            "threshold": threshold_sid,
            "n_batches": n_batches_sid,
            "target_samples": target_samples_sid,
            "batch_size": batch_size_sid,
        }

    logger.info("Per-series fixed-batch sampling plan: %s", series_sampling_plan)

    # ── Featurization setup ───────────────────────────────────────────────
    # For "*_ohe_series", append a one-hot vector encoding series identity
    # to the base fingerprint.  The OHE is assembled at training/inference time
    # (not cached in `features`) to avoid duplicating fingerprints when the same
    # SMILES appears in multiple series.  Alphabetical ordering of series IDs is
    # fixed for the lifetime of this run so the encoding is stable.
    series_ohe: Dict[str, np.ndarray] = {}
    if featurization == "maccs_ohe_series":
        sorted_sids = sorted(series_ids)
        n_series = len(sorted_sids)
        for _i, _sid in enumerate(sorted_sids):
            _ohe = np.zeros(n_series, dtype=np.float32)
            _ohe[_i] = 1.0
            series_ohe[_sid] = _ohe
        logger.info(
            "Featurization: maccs_ohe_series — MACCS keys (167 bits) + "
            "one-hot series ID  (%d series, alphabetically ordered: %s)",
            n_series,
            sorted_sids,
        )
    elif featurization == "morgan_ohe_series":
        logger.info(
            "Featurization: morgan_ohe_series — Morgan(radius=3, n_bits=2048) + "
            "one-hot series ID  (%d series, alphabetically ordered: %s)",
            len(series_ids),
            sorted(series_ids),
        )
    elif featurization == "maccs":
        logger.info("Featurization: maccs (167 bits)")
    else:
        logger.info("Featurization: morgan (radius=3, n_bits=2048)")

    def _make_feature(smi: str, sid: str) -> np.ndarray:
        """Return the feature vector for reagent *smi* belonging to series *sid*."""
        fp = features[smi]
        if featurization == "morgan_ohe_series":
            return featurize_smiles_morgan_onehot_series(smi, sid, series_ids, radius=3, n_bits=2048)
        if featurization == "maccs_ohe_series":
            return np.concatenate([fp, series_ohe[sid]])
        return fp

    # Number of acquisition rounds (used for both loop control and the RWS schedule).
    max_rounds = int(max(v["n_batches"] for v in series_sampling_plan.values()))

    evaluated_products: List[Dict[str, Any]] = []
    evaluated_keys = set()
    series_evaluated_counts = {sid: 0 for sid in series_ids}
    # Run-scoped product blacklist: once a product is seen (evaluated or duplicate proposal),
    # it is permanently blacklisted and never proposed again across rounds.
    pruned_keys: set = set()
    series_pruned_counts: Dict[str, int] = {sid: 0 for sid in series_ids}

    reagent_counts = {
        sid: {
            "r1": {smi: 0 for smi in reagents_store[sid]["r1"].keys()},
            "r2": {smi: 0 for smi in reagents_store[sid]["r2"].keys()},
        }
        for sid in series_ids
    }

    # Timing accumulators for scoring/training/inference breakdown.
    eval_durations: List[float] = []   # time in evaluator calls (scoring)

    # Scores batched ahead of _append_evaluated by _prefetch_scores. Entries are
    # popped as they are consumed, so this holds at most one round's batch.
    batch_score_cache: Dict[Tuple[str, str, str], float] = {}

    def _append_evaluated(
        sid: str,
        r1_smi: str,
        r2_smi: str,
        phase: str,
        step: int,
        round_idx: int,
        pred_r1: float,
        pred_r2: float,
        mu_r1: float,
        var_r1: float,
        mu_r2: float,
        var_r2: float,
        was_random_r1: bool,
        was_random_r2: bool,
        target_batch_size: int,
        batch_size_realized: int = 1,
    ) -> None:
        key = (sid, r1_smi, r2_smi)
        if key in evaluated_keys:
            return

        _eval_t0 = time.perf_counter()
        observed_score = _safe_evaluate(
            evaluator, r1_smi, r2_smi, sid, cache=batch_score_cache
        )
        eval_durations.append(time.perf_counter() - _eval_t0)
        evaluation_failed = pd.isna(observed_score) or math.isnan(observed_score)

        r1_id = reagents_store[sid]["r1"][r1_smi].reagent_name
        r2_id = reagents_store[sid]["r2"][r2_smi].reagent_name

        row = {
            "step": step,
            "round": round_idx,
            "batch_index": round_idx,
            "batch_policy": batch_policy,
            "target_batch_size": int(target_batch_size),
            "batch_size_realized": batch_size_realized,
            "phase": phase,
            "training_mode": mode,
            "surrogate_model": surrogate_model,
            "series_id": sid,
            "reaction_name": series_configs[sid].get("reaction_name", ""),
            "r1": r1_smi,
            "r2": r2_smi,
            "r1_identifier": r1_id,
            "r2_identifier": r2_id,
            "product_id": f"{r1_id}_{r2_id}",
            "observed_score": float(observed_score),
            "score": float(observed_score),
            "pred_r1": float(pred_r1),
            "pred_r2": float(pred_r2),
            "mu_r1": float(mu_r1),
            "var_r1": float(var_r1),
            "mu_r2": float(mu_r2),
            "var_r2": float(var_r2),
            "was_random_r1": bool(was_random_r1),
            "was_random_r2": bool(was_random_r2),
            "evaluation_failed": bool(evaluation_failed),
            "surrogate_r1_group": group_map[f"{sid}:r1"],
            "surrogate_r2_group": group_map[f"{sid}:r2"],
            "timestamp": datetime.now().isoformat(),
        }
        evaluated_products.append(row)

        evaluated_keys.add(key)
        series_evaluated_counts[sid] += 1
        reagent_counts[sid]["r1"][r1_smi] += 1
        reagent_counts[sid]["r2"][r2_smi] += 1

    warmup_matrix_rounds = int(config.get("warmup_matrix_rounds", 3))
    logger.info(
        "Starting matrix warmup phase (%d rounds per series, %d series)",
        warmup_matrix_rounds,
        len(series_ids),
    )
    step_counter = 0

    for warmup_round in range(warmup_matrix_rounds):
        if len(evaluated_products) >= max_products:
            break
        for sid in series_ids:
            if len(evaluated_products) >= max_products:
                break
            # Matrix warmup now lives in sampling_methods.warmup so that
            # placement-backed TS can use the same rule. The helper shuffles
            # copies of both columns through the stdlib random module in this
            # same order, so a seeded run produces the pairs it did when this
            # was inline here.
            warmup_pairs = matrix_warmup_round(
                list(reagents_store[sid]["r1"].keys()),
                list(reagents_store[sid]["r2"].keys()),
            )

            # Batch this series' warmup pairs in one evaluator call. The guards
            # below mirror the scoring loop's, so exactly the products it would
            # score get batched -- no more, no less.
            _warmup_budget = max_products - len(evaluated_products)
            _warmup_pending: List[Tuple[str, str, str]] = []
            _warmup_seen: set = set()
            for _r1, _r2 in warmup_pairs:
                if len(_warmup_pending) >= _warmup_budget:
                    break
                _key = (sid, _r1, _r2)
                if _key in evaluated_keys or _key in _warmup_seen:
                    continue
                _warmup_seen.add(_key)
                _warmup_pending.append((_r1, _r2, sid))
            eval_durations.append(
                _prefetch_scores(evaluator, _warmup_pending, batch_score_cache)
            )

            for r1_smi, r2_smi in warmup_pairs:
                if len(evaluated_products) >= max_products:
                    break
                key = (sid, r1_smi, r2_smi)
                if key in evaluated_keys:
                    continue
                _append_evaluated(
                    sid=sid,
                    r1_smi=r1_smi,
                    r2_smi=r2_smi,
                    phase="warmup",
                    step=step_counter,
                    round_idx=0,
                    pred_r1=float("nan"),
                    pred_r2=float("nan"),
                    mu_r1=float("nan"),
                    var_r1=float("nan"),
                    mu_r2=float("nan"),
                    var_r2=float("nan"),
                    was_random_r1=True,
                    was_random_r2=True,
                    target_batch_size=0,
                )
                step_counter += 1

    n_warmup = len(evaluated_products)
    logger.info("Matrix warmup finished with %d evaluations (%d rounds × %d series).", n_warmup, warmup_matrix_rounds, len(series_ids))

    # SALSA rounds: one model per side/group, then model-specific acquisition.
    round_idx = 0
    batch_durations: List[float] = []
    fit_durations: List[float] = []    # time in model.fit() per round
    pred_durations: List[float] = []   # time in model.predict() per round
    batch_timings_by_round: List[Dict[str, Any]] = []
    batch_timings: Dict[str, Dict[str, str]] = {}
    early_stop_info: Optional[Dict[str, Any]] = None
    # Track cooling-RWS temperature (gamma_t) per acquisition round for the run summary.
    rws_gamma_history: List[Dict[str, object]] = []

    # Record per-series warmup counts (used for depth-threshold stopping and checkpoints).
    n_warmup_per_series: Dict[str, int] = {sid: series_evaluated_counts[sid] for sid in series_ids}

    # Checkpoint resume: if enabled and a checkpoint exists, restore state from it.
    _ckpt_cfg = config.get("checkpoint", {})
    checkpoint_enabled: bool = bool(_ckpt_cfg.get("enabled", False))
    checkpoint_resume: bool = bool(_ckpt_cfg.get("resume", False))
    checkpoint_path: str = os.path.join(output_dir, "checkpoint.pkl.gz")
    CHECKPOINT_VERSION = "salsa_v1"
    if checkpoint_resume and os.path.isfile(checkpoint_path):
        try:
            with gzip.open(checkpoint_path, "rb") as _ckpt_f:
                _ckpt = pickle.load(_ckpt_f)
            if _ckpt.get("version") == CHECKPOINT_VERSION:
                evaluated_products = _ckpt["evaluated_products"]
                evaluated_keys = set(_ckpt["evaluated_keys"])
                pruned_keys = set(_ckpt["pruned_keys"])
                series_evaluated_counts = _ckpt["series_evaluated_counts"]
                series_pruned_counts = _ckpt["series_pruned_counts"]
                n_warmup_per_series = _ckpt["n_warmup_per_series"]
                rws_gamma_history = _ckpt["rws_gamma_history"]
                round_idx = _ckpt["round_idx"]
                logger.info(
                    "Resuming from SALSA checkpoint: round=%d, evaluated=%d",
                    round_idx, len(evaluated_products),
                )
            else:
                logger.warning(
                    "SALSA checkpoint version mismatch (%s != %s); ignoring.",
                    _ckpt.get("version"), CHECKPOINT_VERSION,
                )
        except Exception as _ckpt_err:
            logger.warning("Failed to load SALSA checkpoint from %s: %s", checkpoint_path, _ckpt_err)

    def _sampled_after_warmup(sid: str) -> int:
        return max(0, series_evaluated_counts[sid] - n_warmup_per_series[sid])

    def _series_reached_target(sid: str) -> bool:
        return _sampled_after_warmup(sid) >= int(series_sampling_plan[sid]["target_samples"])

    def _all_series_capped() -> bool:
        return all(_series_reached_target(sid) for sid in series_ids)

    while len(evaluated_products) < max_products and round_idx < max_rounds and not _all_series_capped():
        round_idx += 1
        round_t0 = time.perf_counter()
        round_timing: Dict[str, str] = {}

        X_trains: Dict[str, List] = {g: [] for g in unique_groups}
        y_trains: Dict[str, List] = {g: [] for g in unique_groups}
        if mode == "multitask":
            X_trains_by_task: Dict[str, Dict[str, List]] = {
                g: {sid: [] for sid in series_ids} for g in unique_groups
            }
            y_trains_by_task: Dict[str, Dict[str, List]] = {
                g: {sid: [] for sid in series_ids} for g in unique_groups
            }

        for row in evaluated_products:
            if row["evaluation_failed"]:
                continue
            sid = row["series_id"]
            observed_score = row["observed_score"]
            g1 = group_map[f"{sid}:r1"]
            g2 = group_map[f"{sid}:r2"]
            feat_r1 = _make_feature(row["r1"], sid)
            feat_r2 = _make_feature(row["r2"], sid)
            X_trains[g1].append(feat_r1)
            y_trains[g1].append(observed_score)
            X_trains[g2].append(feat_r2)
            y_trains[g2].append(observed_score)
            if mode == "multitask":
                X_trains_by_task[g1][sid].append(feat_r1)
                y_trains_by_task[g1][sid].append(observed_score)
                X_trains_by_task[g2][sid].append(feat_r2)
                y_trains_by_task[g2][sid].append(observed_score)

        missing_groups = [g for g in unique_groups if len(X_trains[g]) == 0]
        if missing_groups:
            raise RuntimeError(
                "Training data empty for group(s): "
                f"{missing_groups}. Increase warmup or check evaluator coverage."
            )
        if mode == "multitask":
            missing_tasks = [
                f"{g}::{sid}"
                for g in unique_groups
                for sid in series_ids
                if len(X_trains_by_task[g][sid]) == 0
            ]
            if missing_tasks:
                raise RuntimeError(
                    "Multitask training data empty for (group, series) pair(s): "
                    f"{missing_tasks}. Increase warmup or check evaluator coverage."
                )

        models: Dict[str, Any] = {}
        round_timing["training_start"] = datetime.now().isoformat()
        fit_t0 = time.perf_counter()
        for g in unique_groups:
            if mode == "multitask":
                X_by_task_g: Dict[str, np.ndarray] = {}
                y_by_task_g: Dict[str, np.ndarray] = {}
                for sid in series_ids:
                    X_t = np.array(X_trains_by_task[g][sid], dtype=np.float32)
                    y_t = np.array(y_trains_by_task[g][sid], dtype=np.float64)
                    X_by_task_g[sid] = X_t
                    y_by_task_g[sid] = y_t.astype(np.float32)
                input_dim = int(next(iter(X_by_task_g.values())).shape[1])
                trunk_depth = config["ffnn_mve"].get("trunk_depth")
                models[g] = MultiTaskFFNNMVESurrogate(
                    input_dim=input_dim,
                    config=config["ffnn_mve"],
                    seed=_rf_seed(seed, g),
                    task_ids=series_ids,
                    trunk_depth=trunk_depth,
                )
                loss_history = models[g].fit(X_by_task_g, y_by_task_g)
            else:
                X_group = np.array(X_trains[g], dtype=np.float32)
                y_group = np.array(y_trains[g], dtype=np.float64)

                if len(X_group) == 0:
                    raise RuntimeError(f"Zero-length training dataset for group {g}")

                if surrogate_model == "rf":
                    models[g] = RFSurrogate(
                        random_state=_rf_seed(seed, g),
                        n_estimators=DEFAULT_RF_N_ESTIMATORS,
                        max_depth=DEFAULT_RF_MAX_DEPTH,
                    )
                elif surrogate_model == "ffnn_mve":
                    if len(X_group) < 10:
                        raise ValueError(
                            "FFNN-MVE requires at least 10 training samples per group. "
                            f"Group {g} has {len(X_group)}."
                        )
                    models[g] = FFNNMVESurrogate(
                        input_dim=int(X_group.shape[1]),
                        config=config["ffnn_mve"],
                        seed=_rf_seed(seed, g),
                    )
                else:
                    raise RuntimeError(f"Unexpected surrogate_model at train time: {surrogate_model}")

                loss_history = models[g].fit(X_group, y_group)

            if log_training_loss and loss_csv_path is not None:
                with open(loss_csv_path, "a", newline="", encoding="utf-8") as _lf:
                    _writer = csv.writer(_lf)
                    train_losses = loss_history["train_loss"]
                    val_losses = loss_history["val_loss"]
                    for epoch_idx, (tl, vl) in enumerate(zip(train_losses, val_losses)):
                        _writer.writerow([round_idx, g, epoch_idx, tl, vl])
            if loss_history is not None:
                _tl = loss_history["train_loss"]
                _vl = loss_history["val_loss"]
                logger.info(
                    "Round %d [group=%s]: NLL train %.4f→%.4f  val %.4f→%.4f  (epochs=%d/%d%s)",
                    round_idx, g,
                    _tl[0], _tl[-1],
                    _vl[0], _vl[-1],
                    loss_history["stopped_epoch"] + 1,
                    config["ffnn_mve"]["max_epochs"],
                    " [early stop]" if loss_history["stopped_epoch"] + 1 < config["ffnn_mve"]["max_epochs"] else "",
                )
        fit_seconds = time.perf_counter() - fit_t0
        round_timing["training_end"] = datetime.now().isoformat()
        fit_durations.append(fit_seconds)

        pred_mu: Dict[str, Dict[str, Dict[str, float]]] = {}
        pred_var: Dict[str, Dict[str, Dict[str, float]]] = {}
        round_timing["acquisition_start"] = datetime.now().isoformat()
        round_timing["inference_start"] = datetime.now().isoformat()
        pred_t0 = time.perf_counter()
        for sid in series_ids:
            pred_mu[sid] = {"r1": {}, "r2": {}}
            pred_var[sid] = {"r1": {}, "r2": {}}
            for side in ["r1", "r2"]:
                group = group_map[f"{sid}:{side}"]
                model = models[group]

                smiles_list = list(reagents_store[sid][side].keys())
                X_side = np.array([_make_feature(smi, sid) for smi in smiles_list], dtype=np.float32)
                if len(X_side) == 0:
                    raise RuntimeError(f"No reagents found for series={sid}, side={side}")

                if surrogate_model == "rf":
                    mu_values = model.predict_mean(X_side)
                    for smi, mu in zip(smiles_list, mu_values):
                        mu_float = float(mu)
                        if not np.isfinite(mu_float):
                            raise RuntimeError(f"RF produced non-finite mean for reagent {smi}")
                        pred_mu[sid][side][smi] = mu_float
                        pred_var[sid][side][smi] = float("nan")
                elif surrogate_model == "ffnn_mve":
                    mu_values, var_values = model.predict_mean_variance(X_side, task_id=sid)
                    for smi, mu, var in zip(smiles_list, mu_values, var_values):
                        mu_float = float(mu)
                        var_float = float(var)
                        if not np.isfinite(mu_float):
                            raise RuntimeError(f"FFNN-MVE produced NaN/Inf mean for reagent {smi}")
                        if not np.isfinite(var_float):
                            raise RuntimeError(f"FFNN-MVE produced NaN/Inf variance for reagent {smi}")
                        if var_float <= 0.0:
                            raise RuntimeError(f"FFNN-MVE produced non-positive variance for reagent {smi}")
                        pred_mu[sid][side][smi] = mu_float
                        pred_var[sid][side][smi] = var_float
                else:
                    raise RuntimeError(f"Unexpected surrogate_model at prediction time: {surrogate_model}")
        pred_seconds = time.perf_counter() - pred_t0
        round_timing["inference_end"] = datetime.now().isoformat()
        pred_durations.append(pred_seconds)

        top_synthon = None
        if surrogate_model == "rf":
            top_synthon = {
                sid: {
                    side: max(pred_mu[sid][side], key=pred_mu[sid][side].get)
                    for side in ["r1", "r2"]
                }
                for sid in series_ids
            }

        m_new = []
        pending_keys = set()

        # Acquisition loop: one pass per active series per round.
        # Each active series acquires up to its own fixed per-round batch_size.
        for sid in series_ids:
            if len(evaluated_products) + len(m_new) >= max_products:
                break
            if _series_reached_target(sid):
                continue
            if series_evaluated_counts[sid] + series_pruned_counts[sid] >= series_total_products[sid]:
                continue

            target_batch_for_series = int(series_sampling_plan[sid]["batch_size"])
            if target_batch_for_series <= 0:
                continue

            acquired_for_series = 0
            attempts = 0
            max_attempts = max(1000, target_batch_for_series * 200)

            while (
                acquired_for_series < target_batch_for_series
                and len(evaluated_products) + len(m_new) < max_products
            ):
                if _series_reached_target(sid):
                    break
                if series_evaluated_counts[sid] + series_pruned_counts[sid] >= series_total_products[sid]:
                    break

                attempts += 1
                if attempts > max_attempts:
                    logger.warning(
                        "Round %d: series %s hit max_attempts=%d before filling batch (%d/%d).",
                        round_idx,
                        sid,
                        max_attempts,
                        acquired_for_series,
                        target_batch_for_series,
                    )
                    break

                r1_candidates = list(reagents_store[sid]["r1"].keys())
                r2_candidates = list(reagents_store[sid]["r2"].keys())

                if surrogate_model == "rf":
                    random_r1: bool = random.random() < epsilon
                    random_r2: bool = random.random() < epsilon

                    if random_r1:
                        r1_smi = random.choice(r1_candidates)
                    else:
                        r1_smi = top_synthon[sid]["r1"]

                    if random_r2:
                        r2_smi = random.choice(r2_candidates)
                    else:
                        r2_smi = top_synthon[sid]["r2"]

                    chosen_pred_r1 = float(pred_mu[sid]["r1"][r1_smi])
                    chosen_pred_r2 = float(pred_mu[sid]["r2"][r2_smi])
                    chosen_mu_r1 = float("nan")
                    chosen_var_r1 = float("nan")
                    chosen_mu_r2 = float("nan")
                    chosen_var_r2 = float("nan")
                elif surrogate_model == "ffnn_mve":
                    random_r1 = False
                    random_r2 = False

                    r1_mus = np.array([pred_mu[sid]["r1"][smi] for smi in r1_candidates], dtype=np.float64)
                    r1_vars = np.array([pred_var[sid]["r1"][smi] for smi in r1_candidates], dtype=np.float64)
                    r2_mus = np.array([pred_mu[sid]["r2"][smi] for smi in r2_candidates], dtype=np.float64)
                    r2_vars = np.array([pred_var[sid]["r2"][smi] for smi in r2_candidates], dtype=np.float64)

                    r1_std = np.sqrt(r1_vars)
                    r2_std = np.sqrt(r2_vars)
                    if not np.isfinite(r1_std).all() or not np.isfinite(r2_std).all():
                        raise RuntimeError(f"Non-finite std encountered for series {sid}")

                    # Sample from predictive distribution (used by both TS and cooling-RWS)
                    acq_r1_scores = np.random.normal(loc=r1_mus, scale=r1_std)
                    acq_r2_scores = np.random.normal(loc=r2_mus, scale=r2_std)

                    if not np.isfinite(acq_r1_scores).all() or not np.isfinite(acq_r2_scores).all():
                        raise RuntimeError(f"Non-finite acquisition scores for series {sid}")

                    if acquisition_function == "ts":
                        # Thompson Sampling: argmax of sampled scores
                        r1_idx = int(np.argmax(acq_r1_scores))
                        r2_idx = int(np.argmax(acq_r2_scores))
                    elif acquisition_function == "rws":
                        # ── Cooling-RWS acquisition ───────────────────────────────────────
                        # Boltzmann weights:  p_i ∝ exp(score_i / (γ_t · σ))
                        # γ_t decays monotonically from γ_0 → γ_min following the configured
                        # schedule (exponential / linear / cosine).
                        #   • Large γ_t  → near-uniform sampling  (exploration)
                        #   • Small γ_t  → argmax  (exploitation)
                        # This is the temperature schedule implemented by
                        # compute_cooling_gamma / compute_roulette_probabilities, applied
                        # here round-by-round to the FFNN-MVE TS-sampled scores.
                        gamma_t = compute_cooling_gamma(
                            cycle_idx=round_idx - 1,
                            total_cycles=max_rounds,
                            schedule=rws_cooling_schedule,
                            gamma_0=rws_gamma_0,
                            gamma_min=rws_gamma_min,
                            gamma_decay=rws_gamma_decay,
                        )
                        logger.info(
                            "Round %d [series=%s] Cooling-RWS: schedule=%s  "
                            "γ_0=%.3f  γ_min=%.4f  γ_decay=%.4f  →  γ_t=%.4f",
                            round_idx, sid, rws_cooling_schedule,
                            rws_gamma_0, rws_gamma_min, rws_gamma_decay, gamma_t,
                        )
                        rws_gamma_history.append(
                            {"round": round_idx, "series_id": sid, "gamma_t": round(gamma_t, 6)}
                        )
                        r1_probs = compute_roulette_probabilities(acq_r1_scores, gamma_t=gamma_t)
                        r2_probs = compute_roulette_probabilities(acq_r2_scores, gamma_t=gamma_t)
                        r1_idx = int(np.random.choice(len(r1_candidates), p=r1_probs))
                        r2_idx = int(np.random.choice(len(r2_candidates), p=r2_probs))
                    else:
                        raise RuntimeError(
                            f"Unexpected acquisition_function at acquisition time: {acquisition_function}"
                        )

                    r1_smi = r1_candidates[r1_idx]
                    r2_smi = r2_candidates[r2_idx]
                    chosen_pred_r1 = float(acq_r1_scores[r1_idx])
                    chosen_pred_r2 = float(acq_r2_scores[r2_idx])
                    chosen_mu_r1 = float(r1_mus[r1_idx])
                    chosen_var_r1 = float(r1_vars[r1_idx])
                    chosen_mu_r2 = float(r2_mus[r2_idx])
                    chosen_var_r2 = float(r2_vars[r2_idx])

                    if not np.isfinite(chosen_pred_r1) or not np.isfinite(chosen_pred_r2):
                        raise RuntimeError(f"Non-finite acquisition score selected for series {sid}")
                else:
                    raise RuntimeError(f"Unexpected surrogate_model at acquisition time: {surrogate_model}")

                key = (sid, r1_smi, r2_smi)
                if key in pruned_keys:
                    continue  # already blacklisted this run; silently skip
                if key in evaluated_keys or key in pending_keys:
                    # First time we see this as a duplicate — permanently blacklist it
                    pruned_keys.add(key)
                    series_pruned_counts[sid] += 1
                    continue

                m_new.append(
                    {
                        "series_id": sid,
                        "r1": r1_smi,
                        "r2": r2_smi,
                        "pred_r1": chosen_pred_r1,
                        "pred_r2": chosen_pred_r2,
                        "mu_r1": chosen_mu_r1,
                        "var_r1": chosen_var_r1,
                        "mu_r2": chosen_mu_r2,
                        "var_r2": chosen_var_r2,
                        "was_random_r1": random_r1,
                        "was_random_r2": random_r2,
                        "target_batch_size": target_batch_for_series,
                    }
                )
                pending_keys.add(key)
                acquired_for_series += 1

        series_exhausted = not any(
            series_evaluated_counts[sid] + series_pruned_counts[sid] < series_total_products[sid]
            and not _series_reached_target(sid)
            for sid in series_ids
        )
        round_target_total = sum(
            int(series_sampling_plan[sid]["batch_size"])
            for sid in series_ids
            if not _series_reached_target(sid)
        )
        if series_exhausted and round_target_total > 0 and len(m_new) < round_target_total:
            _batch_fill = len(m_new) / round_target_total if round_target_total > 0 else 0.0
            logger.info(
                "Round %d: all series exhausted (evaluated+pruned covers full candidate space). "
                "Batch partially filled: %d/%d (%.1f%%). Stopping.",
                round_idx,
                len(m_new),
                round_target_total,
                100.0 * _batch_fill,
            )

        if not m_new:
            round_timing["acquisition_end"] = datetime.now().isoformat()
            logger.info(
                "Round %d: no unseen products acquired. "
                "evaluated=%d pruned=%d total_candidates=%d. Stopping.",
                round_idx,
                len(evaluated_products),
                sum(series_pruned_counts.values()),
                n_total_products,
            )
            break

        round_timing["acquisition_end"] = datetime.now().isoformat()
        round_timing["scoring_start"] = datetime.now().isoformat()
        _eval_count_before = len(eval_durations)
        eval_durations.append(
            _prefetch_scores(
                evaluator,
                [(c["r1"], c["r2"], c["series_id"]) for c in m_new],
                batch_score_cache,
            )
        )
        for cand in m_new:
            _append_evaluated(
                sid=cand["series_id"],
                r1_smi=cand["r1"],
                r2_smi=cand["r2"],
                phase="salsa_rf" if surrogate_model == "rf" else "salsa_ffnn_mve",
                step=step_counter,
                round_idx=round_idx,
                pred_r1=cand["pred_r1"],
                pred_r2=cand["pred_r2"],
                mu_r1=cand["mu_r1"],
                var_r1=cand["var_r1"],
                mu_r2=cand["mu_r2"],
                var_r2=cand["var_r2"],
                was_random_r1=cand["was_random_r1"],
                was_random_r2=cand["was_random_r2"],
                target_batch_size=int(cand["target_batch_size"]),
                batch_size_realized=len(m_new),
            )
            step_counter += 1
        round_timing["scoring_end"] = datetime.now().isoformat()

        round_seconds = time.perf_counter() - round_t0
        round_scoring_seconds = float(sum(eval_durations[_eval_count_before:]))
        batch_durations.append(float(round_seconds))
        batch_timings[f"batch{round_idx}"] = round_timing
        batch_timings_by_round.append(
            {
                "round": int(round_idx),
                "acquired": int(len(m_new)),
                "scoring_seconds": round_scoring_seconds,
                "training_seconds": float(fit_seconds),
                "inference_seconds": float(pred_seconds),
                "total_seconds": float(round_seconds),
            }
        )

        successful_this_round = sum(not row["evaluation_failed"] for row in evaluated_products if row["round"] == round_idx)
        logger.info(
            "Round %d complete: acquired=%d pruned=%d fit=%.2fs pred=%.2fs total=%.2fs successful=%d",
            round_idx,
            len(m_new),
            sum(series_pruned_counts.values()),
            fit_seconds,
            pred_seconds,
            round_seconds,
            successful_this_round,
        )

        if checkpoint_enabled:
            _payload = {
                "version": CHECKPOINT_VERSION,
                "round_idx": round_idx,
                "evaluated_products": evaluated_products,
                "evaluated_keys": list(evaluated_keys),
                "pruned_keys": list(pruned_keys),
                "series_evaluated_counts": series_evaluated_counts,
                "series_pruned_counts": series_pruned_counts,
                "n_warmup_per_series": n_warmup_per_series,
                "rws_gamma_history": rws_gamma_history,
            }
            try:
                with gzip.open(checkpoint_path, "wb") as _ckpt_out:
                    pickle.dump(_payload, _ckpt_out, protocol=pickle.HIGHEST_PROTOCOL)
                logger.info(
                    "Saved SALSA checkpoint to %s (round=%d, evaluated=%d)",
                    checkpoint_path, round_idx, len(evaluated_products),
                )
            except Exception as _ckpt_save_err:
                logger.warning("Failed to save SALSA checkpoint: %s", _ckpt_save_err)

        if series_exhausted:
            break

    df = pd.DataFrame(evaluated_products)
    if not df.empty:
        desired_order = [
            "step",
            "round",
            "batch_index",
            "batch_policy",
            "target_batch_size",
            "batch_size_realized",
            "phase",
            "training_mode",
            "surrogate_model",
            "series_id",
            "reaction_name",
            "r1",
            "r2",
            "r1_identifier",
            "r2_identifier",
            "product_id",
            "observed_score",
            "score",
            "pred_r1",
            "pred_r2",
            "mu_r1",
            "var_r1",
            "mu_r2",
            "var_r2",
            "was_random_r1",
            "was_random_r2",
            "evaluation_failed",
            "surrogate_r1_group",
            "surrogate_r2_group",
            "timestamp",
        ]
        existing = [c for c in desired_order if c in df.columns]
        df = df[existing]

    df.to_csv(results_path, index=False)
    logger.info("Saved %d evaluated products to %s", len(df), results_path)

    summary_path = os.path.join(output_dir, "run_summary.json")
    if not df.empty:
        scored_df = df.loc[~df["evaluation_failed"] & df["observed_score"].notna()].copy()
        if not scored_df.empty:
            best_row = scored_df.loc[scored_df["observed_score"].idxmax()]
            best_score = float(best_row["observed_score"])
            best_product_id = str(best_row["product_id"])
            best_series_id = str(best_row["series_id"])
        else:
            best_score = None
            best_product_id = None
            best_series_id = None
    else:
        best_score = None
        best_product_id = None
        best_series_id = None

    total_time = float(time.perf_counter() - pipeline_t0)
    avg_time_per_batch = float(sum(batch_durations) / len(batch_durations)) if batch_durations else None

    # Realized batch size stats (search rounds only)
    search_rows = [r for r in evaluated_products if r.get("phase", "").startswith("salsa_")]
    if search_rows:
        realized_sizes = [r["batch_size_realized"] for r in search_rows]
        realized_batch_stats = {
            "min": int(min(realized_sizes)),
            "mean": round(sum(realized_sizes) / len(realized_sizes), 2),
            "max": int(max(realized_sizes)),
        }
    else:
        realized_batch_stats = None

    summary = {
        "sampling_method": "surrogate_al",
        "surrogate_model": surrogate_model,
        "acquisition_function": acquisition_function,
        "ucb_beta": ucb_beta if acquisition_function == "ucb" else None,
        "training_mode": mode,
        "seed": seed,
        "epsilon": epsilon,
        "batch_size": batch_size,
        "n_batches": n_batches,
        "series_sampling": {
            sid: {
                "n_products": int(series_sampling_plan[sid]["n_products"]),
                "threshold": float(series_sampling_plan[sid]["threshold"]),
                "n_batches": int(series_sampling_plan[sid]["n_batches"]),
                "batch_size": int(series_sampling_plan[sid]["batch_size"]),
                "target_samples": int(series_sampling_plan[sid]["target_samples"]),
                "sampled_count": int(_sampled_after_warmup(sid)),
            }
            for sid in series_ids
        },
        "n_series": len(series_ids),
        "n_total_products": n_total_products,
        "n_evaluated": int(len(df)),
        "n_warmup": int(n_warmup),
        "n_rounds": int(df["round"].max()) if not df.empty else 0,
        "n_batches_realized": int(round_idx),
        "total_time": total_time,
        "avg_time_per_batch": avg_time_per_batch,
        "batch_timings": batch_timings,
        "batch_timings_by_round": batch_timings_by_round,
        "timing_breakdown": {
            "scoring_seconds": float(sum(eval_durations)),
            "training_seconds": float(sum(fit_durations)),
            "inference_seconds": float(sum(pred_durations)),
        },
        "realized_batch_size_stats": realized_batch_stats,
        "best_score": best_score,
        "best_product_id": best_product_id,
        "best_series_id": best_series_id,
        "batching": batching_config,
        "early_stop": early_stop_info,
        "rws_temperature_schedule": (
            {
                "schedule": rws_cooling_schedule,
                "gamma_0": rws_gamma_0,
                "gamma_min": rws_gamma_min,
                "gamma_decay": rws_gamma_decay,
                "max_rounds": max_rounds,
                "gamma_per_round": rws_gamma_history,
            }
            if acquisition_function == "rws"
            else None
        ),
        "output_paths": {
            "results_csv": results_path,
            "summary_json": summary_path,
        },
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Pipeline complete. Summary written to %s", summary_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to surrogate_al config JSON")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    run_surrogate_al_pipeline(args.config)
