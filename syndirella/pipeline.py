#!/usr/bin/env python3
"""
syndirella.run_pipeline.py

This script contains the main pipeline for syndirella.
"""

import datetime
import json
import logging
import os
import time
import traceback
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass

import pandas as pd
from rdkit.Chem import inchi
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

import syndirella.utils.check_inputs as check_inputs
import syndirella.utils.fairy as fairy
import syndirella.utils.structure_outputs as structure_outputs
from syndirella.route.Cobbler import Cobbler
from syndirella.utils.error import *
from syndirella.route.CobblersWorkshop import CobblersWorkshop
from syndirella.slipper.Slipper import Slipper
from syndirella.slipper.SlipperFitter import SlipperFitter
from syndirella.slipper import _placement_data as placement_data
from syndirella.constants import DatabaseSearchTool, RetrosynthesisTool, DEFAULT_DATABASE_SEARCH_TOOL, DEFAULT_RETROSYNTHESIS_TOOL, ATOM_DIFF_MIN_DEFAULT, ATOM_DIFF_MAX_DEFAULT

logger = logging.getLogger(__name__)


# --sampling values and the pipeline method each selects. Omitting --sampling
# entirely is the original Syndirella-1 size-threshold behavior; there is no
# 'size' value, because naming the default as a sampler implied it was one.
def _count_scored_products(results_df) -> int:
    """How many products a sampling run actually scored.

    An empty frame is the obvious failure, but not the only one: a frame can
    carry a row per attempted product with a NaN score in every one of them,
    which is what a broken evaluator produces. Both mean nothing was scored.

    Counts finite values in whichever score column the frame carries -- the TS
    results use 'score', the surrogate loop 'observed_score'. A frame with rows
    but no recognizable score column counts as scored, because the caller
    cannot tell a renamed column from a failed run and should not stop a
    working pipeline over a guess.
    """
    if results_df is None:
        return 0
    try:
        if len(results_df) == 0:
            return 0
    except TypeError:
        return 0

    for column in ("observed_score", "score"):
        if column in getattr(results_df, "columns", ()):
            values = pd.to_numeric(results_df[column], errors="coerce")
            # Infinity is not a score either: it is what a divide-by-zero or
            # an unguarded ratio produces, and it would pass a notna() check.
            finite = values.notna() & values.abs().ne(float("inf"))
            return int(finite.sum())

    return len(results_df)


SAMPLING_CHOICES = {
    'ts': 'ts',
    'surrogate-al': 'surrogate_al',
    'surrogate_al': 'surrogate_al',
}


@dataclass
class PipelineConfig:
    """Configuration class for pipeline settings to reduce variable definitions."""
    # Required settings
    csv_path: str
    output_dir: str
    template_dir: str
    hits_path: str
    batch_num: Optional[int]  # None when place_full_enumeration
    atom_diff_min: int
    atom_diff_max: int
    scaffold_place_num: int
    retro_tool: RetrosynthesisTool
    db_search_tool: DatabaseSearchTool
    
    # Optional settings with defaults
    manual_routes: bool = False
    only_scaffold_place: bool = False
    scaffold_place: bool = True
    elab_single_reactant: bool = False
    additional_columns: List[str] = None
    reference_db: str = None
    assert_scaffold_intra_geom_flatness: bool = True
    substructure_check_products: bool = False
    
    # TS/RWS settings
    use_ts_rws: bool = False
    ts_rws_method: str = 'ts'  # 'ts' or 'surrogate_al'
    ts_rws_num_iterations: int = 1000
    ts_rws_num_warmup: int = 5
    ts_rws_score_metric: str = '∆G_bound'  # '∆∆G', '∆G_bound', '∆G_unbound', 'comRMSD', 'num_successful', 'percent_successful'
    ts_rws_score_function: str = 'min'  # 'min', 'max', 'mean', 'median', 'sum'
    ts_config_path: Optional[str] = None  # Path to TS configuration JSON file
    ts_config_dict: Optional[Dict] = None  # Loaded TS configuration dictionary
    
    # Fragmenstein settings
    fragmenstein_expand_isomers: bool = False
    fragmenstein_use_interactions: bool = False
    fragmenstein_use_pyrosetta: bool = False
    
    # Reagent file settings (only for manual routes, 1-step reactions)
    r1_file: Optional[str] = None
    r2_file: Optional[str] = None
    
    # Placement parallelism
    n_cores: Optional[int] = None
    
    # Full enumeration: no reactant cap, no atom-diff filter, no placement cap
    place_full_enumeration: bool = False
    
    # Chunked placement: when set, place in chunks and save incrementally
    placement_chunk_size: Optional[int] = None
    # Resume chunked placement from existing chunk files (skip clearing output)
    placement_resume: bool = False
    # Chunked placement memory controls
    placement_reinit_lab_every_n_chunks: int = 1
    placement_force_gc: bool = True
    placement_cleanup_temp_each_chunk: bool = True
    # Full enumeration product generation/output controls
    full_enum_reactant_chunk_size: Optional[int] = None
    skip_final_products_csv: bool = False

    # Reactant-space sampling, selectable without a config file (Phase 2d).
    sampling: Optional[str] = None      # None = Syndirella-1 size threshold; 'ts' or 'surrogate-al'
    # Set when --sampling selected a sampling method, as opposed to it being
    # inferred from a config file. An explicit request must not fall back.
    sampling_explicit: bool = False
    budget: Optional[float] = None      # fraction of the space, or an absolute count
    warmup_rounds: Optional[int] = None  # matrix warmup rounds; None = the shared default

    def __post_init__(self):
        if self.additional_columns is None:
            self.additional_columns = ['compound_set']
        
        # Load TS config file if provided
        if self.ts_config_path and os.path.exists(self.ts_config_path):
            try:
                with open(self.ts_config_path, 'r') as f:
                    self.ts_config_dict = json.load(f)
                
                # Auto-enable reactant-space sampling if the config carries its fields.
                # Detect a tabular-TS config by 'num_ts_iterations'.
                # A config with 'max_products_to_evaluate' and no 'num_ts_iterations' is a
                # surrogate active-learning config, which the pipeline cannot yet dispatch.
                if self.ts_config_dict:
                    # An explicit sampling_method settles it; the heuristics below
                    # are only for configs that predate the key.
                    sampling_block = self.ts_config_dict.get('sampling', {})
                    if not isinstance(sampling_block, dict):
                        sampling_block = {}
                    declared_method = sampling_block.get(
                        'method', self.ts_config_dict.get('sampling_method'))

                    has_ts_fields = 'num_ts_iterations' in self.ts_config_dict
                    has_surrogate_fields = 'max_products_to_evaluate' in self.ts_config_dict and 'num_ts_iterations' not in self.ts_config_dict
                    has_evaluator = 'evaluator_class_name' in self.ts_config_dict

                    if declared_method in ('surrogate_al', 'surrogate-al'):
                        self.use_ts_rws = True
                        self.ts_rws_method = 'surrogate_al'
                        logger.info("Reactant-space sampling enabled - config declares sampling_method=surrogate_al")
                    elif declared_method == 'ts':
                        self.use_ts_rws = True
                        self.ts_rws_method = 'ts'
                        logger.info("Reactant-space sampling enabled - config declares sampling_method=ts")
                    elif has_ts_fields or has_surrogate_fields or has_evaluator:
                        self.use_ts_rws = True
                        if has_ts_fields:
                            logger.info("Reactant-space sampling automatically enabled - detected tabular-TS config (has 'num_ts_iterations')")
                            self.ts_rws_method = 'ts'
                        elif has_surrogate_fields:
                            # 'max_products_to_evaluate' without 'num_ts_iterations' is
                            # the shape of a surrogate config. Before this was wired it
                            # was misread as RWS; now it dispatches surrogate AL.
                            logger.info("Reactant-space sampling automatically enabled - detected surrogate config (has 'max_products_to_evaluate')")
                            self.ts_rws_method = 'surrogate_al'
                        else:
                            logger.info("Reactant-space sampling automatically enabled due to evaluator_class_name in config")
                
                # --sampling/--budget are resolved below; --ts_config wins.

                # Validate TS_2025 config structure
                if self.ts_config_dict:
                    # Check for TS config (has num_ts_iterations)
                    if 'num_ts_iterations' in self.ts_config_dict:
                        logger.info(f"Loaded TS configuration (TS_2025 format) from {self.ts_config_path}")
                        # Map TS_2025 config fields to syndirella settings
                        if 'num_ts_iterations' in self.ts_config_dict:
                            self.ts_rws_num_iterations = self.ts_config_dict.get('num_ts_iterations', self.ts_rws_num_iterations)
                        if 'num_warmup_trials' in self.ts_config_dict:
                            self.ts_rws_num_warmup = self.ts_config_dict.get('num_warmup_trials', self.ts_rws_num_warmup)
                        if 'ts_mode' in self.ts_config_dict:
                            # Map ts_mode to score_function: "maximize" -> "max", "minimize" -> "min"
                            ts_mode = self.ts_config_dict.get('ts_mode', 'maximize')
                            self.ts_rws_score_function = 'max' if ts_mode == 'maximize' else 'min'
                    # Check for a surrogate config (has max_products_to_evaluate)
                    elif 'max_products_to_evaluate' in self.ts_config_dict:
                        logger.info(f"Loaded surrogate active-learning configuration from {self.ts_config_path}")
                        if 'num_warmup_trials' in self.ts_config_dict:
                            self.ts_rws_num_warmup = self.ts_config_dict.get('num_warmup_trials', self.ts_rws_num_warmup)
                    else:
                        logger.info(f"Loaded TS configuration (generic format) from {self.ts_config_path}")
            except Exception as e:
                logger.warning(f"Failed to load TS config file {self.ts_config_path}: {e}")
                self.ts_config_dict = None
        elif self.ts_config_path:
            logger.warning(f"TS config file not found: {self.ts_config_path}")
        
        # Resolve --sampling / --budget, so the common case needs no config file.
        # --ts_config is the escape hatch for full control and wins outright.
        if self.sampling:
            choice = str(self.sampling).strip().lower()
            if choice not in SAMPLING_CHOICES:
                raise ValueError(
                    f"--sampling must be one of {sorted(SAMPLING_CHOICES)}, got {self.sampling!r}."
                )
            if self.ts_config_path:
                logger.warning(
                    "Both --ts_config and --sampling %s were given. The config file wins; "
                    "--sampling is ignored.", choice
                )
            else:
                self.use_ts_rws = True
                self.sampling_explicit = True
                self.ts_rws_method = SAMPLING_CHOICES[choice]
                sampling_cfg = dict(self.ts_config_dict or {})
                sampling_cfg['sampling_method'] = SAMPLING_CHOICES[choice]
                if self.budget is not None:
                    sampling_cfg['budget'] = float(self.budget)
                if self.warmup_rounds is not None:
                    # The same key both samplers read, so --warmup_rounds means
                    # the same thing whichever one was asked for.
                    sampling_cfg['warmup_matrix_rounds'] = int(self.warmup_rounds)
                self.ts_config_dict = sampling_cfg
                logger.info(
                    "Reactant-space sampling enabled by --sampling %s (budget=%s, "
                    "warmup_rounds=%s).",
                    choice,
                    f"{float(self.budget):g}" if self.budget is not None else "default",
                    self.warmup_rounds if self.warmup_rounds is not None else "default",
                )

        if self.budget is not None:
            # A fraction of the space, or an absolute number of products. Both
            # are post-warmup; resolve_budget owns the rule and the edge cases.
            b = float(self.budget)
            if b <= 0:
                raise ValueError(f"--budget must be positive, got {self.budget}.")
            if b > 1 and abs(b - round(b)) > 1e-9:
                raise ValueError(
                    f"--budget above 1 is an absolute number of products and must be a whole "
                    f"number, got {self.budget}. For a fraction of the space, pass a value "
                    f"in (0, 1]."
                )
            if not self.sampling:
                logger.warning(
                    "--budget has no effect without --sampling ts or --sampling surrogate-al."
                )

        if self.warmup_rounds is not None:
            if int(self.warmup_rounds) < 1:
                raise ValueError(
                    f"--warmup_rounds must be at least 1, got {self.warmup_rounds}. "
                    f"Sampling needs some warmup to have anything to learn from; to skip "
                    f"sampling entirely, omit --sampling."
                )
            if not self.sampling:
                logger.warning(
                    "--warmup_rounds has no effect without --sampling ts or "
                    "--sampling surrogate-al."
                )

        # The atom-difference window is a feature of hand-run elaboration, where
        # it keeps products growing outward from the scaffold. Sampling explores
        # the whole reactant space and scores every product it forms, so the
        # window is not applied there -- say so rather than ignore it silently.
        if self.sampling and (
            self.atom_diff_min != ATOM_DIFF_MIN_DEFAULT
            or self.atom_diff_max != ATOM_DIFF_MAX_DEFAULT
        ):
            logger.warning(
                "--atom_diff_min/--atom_diff_max (%s/%s) are ignored under "
                "--sampling %s: a sampler scores every product it forms, so the "
                "atom-difference window is not applied to reagents or products.",
                self.atom_diff_min, self.atom_diff_max, self.sampling,
            )

        # Validate reagent files if specified
        if self.r1_file or self.r2_file:
            if not self.manual_routes:
                raise ValueError("Reagent files (--r1_file, --r2_file) can only be used with manual routes (--manual flag). Auto routes are not supported.")
            logger.warning("Using reagent files from user. No validation is performed to ensure these reagents match the specified route. Please verify compatibility.")
    
    @classmethod
    def from_settings(cls, settings: Dict) -> 'PipelineConfig':
        """Create PipelineConfig from settings dictionary."""
        try:
            batch_num = settings['batch_num']
            if settings.get('place_full_enumeration', False):
                batch_num = None
            return cls(
                csv_path=settings['input'],
                output_dir=settings['output'],
                template_dir=settings['templates'],
                hits_path=settings['hits_path'],
                batch_num=batch_num,
                atom_diff_min=settings['atom_diff_min'],
                atom_diff_max=settings['atom_diff_max'] if not settings.get('place_full_enumeration', False) else 999,
                scaffold_place_num=settings['scaffold_place_num'],
                retro_tool=RetrosynthesisTool.from_string(settings.get('retro_tool', DEFAULT_RETROSYNTHESIS_TOOL.value)),
                db_search_tool=DatabaseSearchTool.from_string(settings.get('db_search_tool', DEFAULT_DATABASE_SEARCH_TOOL.value)),
                manual_routes=settings.get('manual', False),
                only_scaffold_place=settings.get('only_scaffold_place', False),
                scaffold_place=not settings.get('no_scaffold_place', False),
                elab_single_reactant=settings.get('elab_single_reactant', False),
                reference_db=settings.get('reference_db', None),
                assert_scaffold_intra_geom_flatness=not settings.get('no_assert_scaffold_intra_geom_flatness', False),
                substructure_check_products=settings.get('substructure_check_products', False),
                sampling=settings.get('sampling'),
                budget=settings.get('budget'),
                warmup_rounds=settings.get('warmup_rounds'),
                use_ts_rws=settings.get('use_ts_rws', False),
                ts_rws_method=settings.get('ts_rws_method', 'ts'),
                ts_rws_num_iterations=settings.get('ts_rws_num_iterations', 1000),
                ts_rws_num_warmup=settings.get('ts_rws_num_warmup', 5),
                ts_rws_score_metric=settings.get('ts_rws_score_metric', '∆G_bound'),
                ts_rws_score_function=settings.get('ts_rws_score_function', 'min'),
                ts_config_path=settings.get('ts_config', None),
                fragmenstein_expand_isomers=settings.get('fragmenstein_expand_isomers', False),
                fragmenstein_use_interactions=settings.get('fragmenstein_use_interactions', False),
                fragmenstein_use_pyrosetta=settings.get('fragmenstein_use_pyrosetta', False),
                r1_file=settings.get('r1_file', None),
                r2_file=settings.get('r2_file', None),
                n_cores=settings.get('n_cores'),
                place_full_enumeration=settings.get('place_full_enumeration', False),
                placement_chunk_size=settings.get('placement_chunk_size'),
                placement_resume=settings.get('placement_resume', False),
                placement_reinit_lab_every_n_chunks=settings.get('placement_reinit_lab_every_n_chunks', 1),
                placement_force_gc=settings.get('placement_force_gc', True),
                placement_cleanup_temp_each_chunk=settings.get('placement_cleanup_temp_each_chunk', True),
                full_enum_reactant_chunk_size=settings.get('full_enum_reactant_chunk_size'),
                skip_final_products_csv=settings.get('skip_final_products_csv', False)
            )
        except KeyError as e:
            logger.critical(f"Missing critical argument to run pipeline: {e}")
            raise


def assert_scaffold_placement(scaffold: str,
                              template_path: str,
                              hits_path: str,
                              hits_names: List[str],
                              output_dir: str,
                              scaffold_place_num: int,
                              assert_intra_geom_flatness: bool = True,
                              use_pyrosetta: bool = False,
                              ) -> Dict[Chem.Mol, str]:
    """
    Assert that the scaffold can be placed for any stereoisomers. If not, raise an error.
    Writes fragmenstein_placements.csv in the scaffold-check dir using Fragmenstein's placements DataFrame.
    """
    scaffold_mol = Chem.MolFromSmiles(scaffold)
    if not scaffold_mol:
        logger.critical(f"Could not create a molecule from the smiles {scaffold}.")
        raise MolError(smiles=scaffold)
    opts = StereoEnumerationOptions(unique=True)
    isomers = list(EnumerateStereoisomers(scaffold_mol, options=opts))
    slipper_fitter = SlipperFitter(template_path, hits_path, hits_names, output_dir,
                                    use_pyrosetta=use_pyrosetta)
    placements: Dict[Chem.Mol, str | None] = {}
    placement_dfs: List[pd.DataFrame] = []
    for i, isomer in enumerate(isomers):
        scaffold_name: str = f'scaffold-{chr(65 + i)}'
        path_result, placements_df = slipper_fitter.check_scaffold(
            scaffold=isomer,
            scaffold_name=scaffold_name,
            scaffold_place_num=scaffold_place_num,
            assert_intra_geom_flatness=assert_intra_geom_flatness,
        )
        placements[isomer] = path_result
        if placements_df is not None:
            passed_intra = path_result is not None
            placement_dfs.append(placements_df.assign(intra_geometry_pass=passed_intra))
    if not any(placements.values()):
        logger.critical(f"Scaffold {scaffold} could not be placed successfully.")
        raise ScaffoldPlacementError(smiles=scaffold)
    # Write CSV from Fragmenstein placements (same pattern as Fragmenstein CLI laboratory place -d)
    if placement_dfs:
        inchi_id = fairy.generate_inchi_ID(scaffold, isomeric=False)
        scaffold_check_dir = os.path.join(output_dir, f'{inchi_id}-scaffold-check')
        os.makedirs(scaffold_check_dir, exist_ok=True)
        combined = pd.concat(placement_dfs, ignore_index=True)
        combined = combined.assign(scaffold_inchi_key=inchi_id)
        # Same success criteria as elaborations: ∆∆G < 0, comRMSD < 2 Å, intra_geometry_pass
        combined['successful'] = (
            (combined['∆∆G'] < 0) & (combined['comRMSD'] < 2) & (combined['intra_geometry_pass'] == True)
        ).fillna(False)
        dir_name = os.path.basename(scaffold_check_dir)
        csv_path = os.path.join(scaffold_check_dir, f'{dir_name}_fragmenstein_placements.csv')
        placement_data.write_placements_csv(combined, csv_path)
        logger.info(f"Wrote scaffold Fragmenstein placements CSV: {csv_path}")
    return placements


def elaborate_from_cobbler_workshops(cobbler_workshops: List[CobblersWorkshop],
                                     template_path: str,
                                     hits_path: str,
                                     hits: List[str],
                                     batch_num: Optional[int],
                                     csv_path: str,
                                     output_dir: str,
                                     scaffold_placements: Dict[Chem.Mol, str],
                                     additional_info=None,
                                     substructure_check_products: bool = False,
                                     use_ts_rws: bool = False,
                                     sampling_explicit: bool = False,
                                     ts_rws_method: str = 'ts',
                                     ts_rws_num_iterations: int = 1000,
                                     ts_rws_num_warmup: int = 5,
                                     ts_rws_score_metric: str = '∆G_bound',
                                     ts_rws_score_function: str = 'min',
                                     ts_config_dict: Optional[Dict] = None,
                                     fragmenstein_expand_isomers: bool = False,
                                     fragmenstein_use_interactions: bool = False,
                                     fragmenstein_use_pyrosetta: bool = False,
                                     n_cores: Optional[int] = None,
                                     place_full_enumeration: bool = False,
                                     placement_chunk_size: Optional[int] = None,
                                     placement_resume: bool = False,
                                     placement_reinit_lab_every_n_chunks: int = 1,
                                     placement_force_gc: bool = True,
                                     placement_cleanup_temp_each_chunk: bool = True,
                                     full_enum_reactant_chunk_size: Optional[int] = None,
                                     skip_final_products_csv: bool = False):
    """
    Does elaboration once the cobbler workshops are created.
    
    For single-step routes with TS/RWS enabled, uses iterative sampling instead of
    generating all products at once.
    """
    if additional_info is None:
        additional_info = []
    for workshop in cobbler_workshops:
        try:
            slipper = None
            final_library = workshop.get_final_library()
            if final_library is None:
                logger.warning(f"Could not get the final library for compound {workshop.scaffold}. Skipping...")
                continue
            
            # Check if we should use TS/RWS for single-step routes
            use_ts_rws_for_this_workshop = False
            if use_ts_rws and workshop.num_steps > 1:
                # Say so rather than falling back silently: a user who passed
                # --sampling on a two-step route would otherwise see ordinary
                # elaboration and conclude the flag was broken.
                logger.warning(
                    "Reactant-space sampling applies to single-step routes only, but this "
                    "route for %s has %d steps. Falling back to normal elaboration for it.",
                    workshop.scaffold,
                    workshop.num_steps,
                )

            if use_ts_rws and workshop.num_steps == 1:
                logger.info(f"Using TS/RWS sampling for single-step route: {workshop.scaffold}")
                try:
                    from syndirella.sampling_methods.ts.pipeline_integration import (
                        run_ts_rws_pipeline_for_single_step,
                        get_reaction_smarts_from_library
                    )
                    
                    # Get reaction SMARTS
                    reaction_smarts = get_reaction_smarts_from_library(final_library)
                    if reaction_smarts is None:
                        logger.warning("Could not extract reaction SMARTS. Falling back to normal pipeline.")
                        raise ValueError("Could not extract reaction SMARTS")
                    
                    # Extract evaluator config and reagent_file_list from TS config dict if available
                    evaluator_class_name = None
                    evaluator_arg = None
                    reagent_file_list = None
                    if ts_config_dict:
                        evaluator_class_name = ts_config_dict.get('evaluator_class_name')
                        evaluator_arg = ts_config_dict.get('evaluator_arg')
                        reagent_file_list = ts_config_dict.get('reagent_file_list')
                        # Check if reagent_file_list is empty or None
                        if reagent_file_list is not None and len(reagent_file_list) == 0:
                            reagent_file_list = None
                    
                    # Run TS/RWS pipeline
                    results_df = run_ts_rws_pipeline_for_single_step(
                        library=final_library,
                        reaction_smarts=reaction_smarts,
                        scaffold=workshop.scaffold,
                        template_path=template_path,
                        hits_path=hits_path,
                        hits_names=hits,
                        # Per-scaffold directory (<output>/<inchikey>), not the top-level
                        # output dir, so two scaffolds in one run cannot overwrite each
                        # other's sampling results.
                        output_dir=final_library.output_dir,
                        route_uuid=workshop.route_uuid,
                        atom_diff_min=workshop.atom_diff_min,
                        atom_diff_max=workshop.atom_diff_max,
                        method=ts_rws_method,
                        num_iterations=ts_rws_num_iterations,
                        num_warmup=ts_rws_num_warmup,
                        scaffold_placements=scaffold_placements,
                        score_metric=ts_rws_score_metric,
                        score_function=ts_rws_score_function,
                        evaluator_class_name=evaluator_class_name,
                        evaluator_arg=evaluator_arg,
                        reagent_file_list=reagent_file_list,
                        ts_config_dict=ts_config_dict  # Pass config dict for RWS-specific parameters
                    )
                    
                    logger.info(f"TS/RWS completed. Found {len(results_df)} evaluated products.")

                    # A sampling run that scored nothing is a failed run, not an
                    # empty one. Every layer below here reports a per-item
                    # failure as a warning and carries on, so a broken evaluator,
                    # an unreadable pose or a mismatched call signature produces
                    # an empty frame rather than an exception -- and without this
                    # check the pipeline then logs "Pipeline complete." over a
                    # 1-byte results CSV. That happened: a --sampling ts run
                    # placed 2,642 products over fourteen hours, scored none of
                    # them, and exited 0.
                    _scored = _count_scored_products(results_df)
                    if sampling_explicit and _scored == 0:
                        raise SamplingProducedNothingError(
                            method=ts_rws_method,
                            n_rows=len(results_df),
                            output_dir=workshop.output_dir,
                        )
                    if _scored == 0:
                        logger.warning(
                            "Reactant-space sampling scored 0 products. Check the log above "
                            "for per-pose warnings; the run continues only because "
                            "--sampling was not requested explicitly."
                        )

                    use_ts_rws_for_this_workshop = True
                    
                    # TODO: Convert TS/RWS results to structured output format
                    # For now, results are saved in ts_rws_results.csv
                    # We may want to create a Slipper-like object or convert the results
                    # to match the expected structured output format
                    
                except Exception as e:
                    tb = traceback.format_exc()
                    if sampling_explicit:
                        # Falling back here would place the entire enumerated
                        # space -- hours of Fragmenstein, and a result that
                        # looks like a successful sampling run but is not one.
                        # Someone who passed --sampling asked for sampling.
                        logger.error(
                            "Reactant-space sampling failed and --sampling was requested "
                            "explicitly, so the run stops rather than silently placing the "
                            "full enumeration instead.\n%s", tb
                        )
                        raise
                    logger.warning(f"TS/RWS pipeline failed: {e}. Falling back to normal pipeline.\n{tb}")
                    # Fall through to normal pipeline
            
            # Normal pipeline (or fallback from TS/RWS)
            if not use_ts_rws_for_this_workshop:
                slipper = Slipper(library=final_library, template=template_path, hits_path=hits_path, hits_names=hits,
                                  batch_num=batch_num, atoms_ids_expansion=None, additional_info=additional_info,
                                  scaffold_placements=scaffold_placements,
                                  substructure_check_products=substructure_check_products,
                                  expand_isomers=fragmenstein_expand_isomers,
                                  use_fragmenstein_interactions=fragmenstein_use_interactions,
                                  use_pyrosetta=fragmenstein_use_pyrosetta,
                                  n_cores=n_cores,
                                  place_full_enumeration=place_full_enumeration,
                                  placement_chunk_size=placement_chunk_size,
                                  placement_resume=placement_resume,
                                  placement_reinit_lab_every_n_chunks=placement_reinit_lab_every_n_chunks,
                                  placement_force_gc=placement_force_gc,
                                  placement_cleanup_temp_each_chunk=placement_cleanup_temp_each_chunk,
                                  full_enum_reactant_chunk_size=full_enum_reactant_chunk_size,
                                  skip_final_products_csv=skip_final_products_csv)
                slipper.get_products()
                slipper.place_products()
                try:
                    slipper.write_products_to_structured_output()  # only write at the end after placement, to get correct route_uuid
                finally:
                    slipper.clean_up_placements()
                    
        except Exception as e:
            tb = traceback.format_exc()
            logger.critical(f"Error elaborating compound {workshop.scaffold}. {tb}")
            structure_outputs.structure_pipeline_outputs(error=e,
                                                         csv_path=csv_path,
                                                         output_dir=output_dir,
                                                         workshop=workshop if workshop is not None else None,
                                                         slipper=slipper if slipper is not None else None)
            continue
        
        # Only write structured output if we used normal pipeline (slipper exists)
        if slipper is not None:
            structure_outputs.structure_pipeline_outputs(csv_path=csv_path,
                                                         output_dir=output_dir,
                                                         workshop=workshop,
                                                         slipper=slipper,
                                                         error=None)


def start_elaboration(product: str,
                      template_path: str,
                      hits_path: str,
                      hits: List[str],
                      output_dir: str,
                      scaffold_place_num: int,
                      scaffold_place: bool,
                      assert_scaffold_intra_geom_flatness: bool = True,
                      use_pyrosetta: bool = False,) -> Tuple[float, Dict[Chem.Mol, str | None] | Dict]:
    """
    Start the elaboration process for a compound.
    """
    start_time = time.time()
    scaffold_placements = {}
    
    if scaffold_place:
        scaffold_placements = assert_scaffold_placement(
            scaffold=product,
            template_path=template_path,
            hits_path=hits_path,
            hits_names=hits,
            output_dir=output_dir,
            scaffold_place_num=scaffold_place_num,
            assert_intra_geom_flatness=assert_scaffold_intra_geom_flatness,
            use_pyrosetta=use_pyrosetta,
        )
    
    return start_time, scaffold_placements


def elaborate_compound_with_manual_routes(product: str,
                                          reactants: List[Tuple[str, str]],
                                          reaction_names: List[str],
                                          num_steps: int,
                                          hits: List[str],
                                          template_path: str,
                                          hits_path: str,
                                          batch_num: Optional[int],
                                          output_dir: str,
                                          csv_path: str,
                                          atom_diff_min: int,
                                          atom_diff_max: int,
                                          scaffold_place_num: int,
                                          only_scaffold_place: bool,
                                          scaffold_place: bool,
                                          elab_single_reactant: bool,
                                          retro_tool: RetrosynthesisTool,
                                          db_search_tool: DatabaseSearchTool,
                                          reference_db: str,
                                          assert_scaffold_intra_geom_flatness: bool = True,
                                          additional_info=None,
                                          substructure_check_products: bool = False,
                                          use_ts_rws: bool = False,
                                          sampling_explicit: bool = False,
                                          ts_config_dict: Optional[Dict] = None,
                                          ts_rws_method: str = 'ts',
                                          ts_rws_num_iterations: int = 1000,
                                          ts_rws_num_warmup: int = 5,
                                          ts_rws_score_metric: str = '∆G_bound',
                                          ts_rws_score_function: str = 'min',
                                          r1_file: Optional[str] = None,
                                          r2_file: Optional[str] = None,
                                          fragmenstein_expand_isomers: bool = False,
                                          fragmenstein_use_interactions: bool = False,
                                          fragmenstein_use_pyrosetta: bool = False,
                                          n_cores: Optional[int] = None,
                                          place_full_enumeration: bool = False,
                                          placement_chunk_size: Optional[int] = None,
                                          placement_resume: bool = False,
                                          placement_reinit_lab_every_n_chunks: int = 1,
                                          placement_force_gc: bool = True,
                                          placement_cleanup_temp_each_chunk: bool = True,
                                          full_enum_reactant_chunk_size: Optional[int] = None,
                                          skip_final_products_csv: bool = False):
    """
    Elaborate compound using manual routes.
    """
    start_time, scaffold_placements = start_elaboration(
        product=product, 
        template_path=template_path,
        hits_path=hits_path,
        hits=hits, 
        output_dir=output_dir,
        scaffold_place_num=scaffold_place_num,
        scaffold_place=scaffold_place,
        use_pyrosetta=fragmenstein_use_pyrosetta,
        assert_scaffold_intra_geom_flatness=assert_scaffold_intra_geom_flatness,
    )
    
    if not only_scaffold_place:
        
        # Load reagent files if specified (only for 1-step reactions)
        reagent_dataframes = None
        if (r1_file or r2_file) and num_steps == 1:
            logger.warning("Reagent files specified. Loading reagent files. No validation is performed to ensure these reagents match the specified route. Please verify compatibility.")
            
            # Build reagent file list
            reagent_file_list = []
            if r1_file:
                if not os.path.exists(r1_file):
                    raise FileNotFoundError(f"Reagent file for reactant 1 not found: {r1_file}")
                reagent_file_list.append(r1_file)
            if r2_file:
                if not os.path.exists(r2_file):
                    raise FileNotFoundError(f"Reagent file for reactant 2 not found: {r2_file}")
                reagent_file_list.append(r2_file)
            
            # Load reagent files using TS/RWS function
            from syndirella.sampling_methods.ts.ts_main import _load_reagents_from_files
            reaction_name = reaction_names[0] if reaction_names else "Unknown"
            result = _load_reagents_from_files(reagent_file_list, reaction_name)
            
            if result is None:
                logger.warning("Failed to load reagent files. Falling back to database search.")
            else:
                reagent_dataframes, _ = result
                if reagent_dataframes is None or len(reagent_dataframes) == 0:
                    logger.warning("Reagent files loaded but empty. Falling back to database search.")
                    reagent_dataframes = None
                else:
                    logger.info(f"Successfully loaded reagent files. Reactant sets: {sorted(reagent_dataframes.keys())}")
        elif (r1_file or r2_file) and num_steps > 1:
            raise ValueError(f"Reagent files can only be used with 1-step reactions. Found {num_steps} steps.")

        # Create manual route workshop
        workshop = CobblersWorkshop(
            scaffold=product,
            reactants=reactants,
            reaction_names=reaction_names,
            num_steps=num_steps,
            output_dir=output_dir,
            atom_diff_min=atom_diff_min,
            atom_diff_max=atom_diff_max,
            elab_single_reactant=elab_single_reactant,
            db_search_tool=db_search_tool,
            retro_tool=retro_tool,
            id=fairy.generate_inchi_ID(product, isomeric=False),
            filter=False,
            reference_db=reference_db,
            reagent_dataframes=reagent_dataframes
        )

        cobbler_workshops = [workshop]
        if elab_single_reactant:
            additional_routes = workshop.get_additional_routes()
            if additional_routes is not None:
                cobbler_workshops = [workshop] + additional_routes
        
        elaborate_from_cobbler_workshops(
            cobbler_workshops=cobbler_workshops,
            template_path=template_path,
            hits_path=hits_path,
            hits=hits,
            batch_num=batch_num,
            additional_info=additional_info,
            csv_path=csv_path,
            output_dir=output_dir,
            scaffold_placements=scaffold_placements,
            substructure_check_products=substructure_check_products,
            use_ts_rws=use_ts_rws,
            sampling_explicit=sampling_explicit,
            ts_rws_method=ts_rws_method,
            ts_rws_num_iterations=ts_rws_num_iterations,
            ts_rws_num_warmup=ts_rws_num_warmup,
            ts_rws_score_metric=ts_rws_score_metric,
            ts_rws_score_function=ts_rws_score_function,
            ts_config_dict=ts_config_dict,
            fragmenstein_expand_isomers=fragmenstein_expand_isomers,
            fragmenstein_use_interactions=fragmenstein_use_interactions,
            fragmenstein_use_pyrosetta=fragmenstein_use_pyrosetta,
            n_cores=n_cores,
            place_full_enumeration=place_full_enumeration,
            placement_chunk_size=placement_chunk_size,
            placement_resume=placement_resume,
            placement_reinit_lab_every_n_chunks=placement_reinit_lab_every_n_chunks,
            placement_force_gc=placement_force_gc,
            placement_cleanup_temp_each_chunk=placement_cleanup_temp_each_chunk,
            full_enum_reactant_chunk_size=full_enum_reactant_chunk_size,
            skip_final_products_csv=skip_final_products_csv
        )
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        logger.info(
            f"Finished Syndirella 👑pipeline for compound {product} | {inchi.MolToInchiKey(Chem.MolFromSmiles(product))} "
            f"after {datetime.timedelta(seconds=elapsed_time)}")
        logger.info("")


def elaborate_compound_full_auto(product: str,
                                 hits: List[str],
                                 template_path: str,
                                 hits_path: str,
                                 batch_num: Optional[int],
                                 output_dir: str,
                                 csv_path: str,
                                 atom_diff_min: int,
                                 atom_diff_max: int,
                                 scaffold_place_num: int,
                                 only_scaffold_place: bool,
                                 scaffold_place: bool,
                                 elab_single_reactant: bool,
                                 retro_tool: RetrosynthesisTool,
                                 db_search_tool: DatabaseSearchTool,
                                 assert_scaffold_intra_geom_flatness: bool = True,
                                 additional_info=None,
                                 substructure_check_products: bool = False,
                                 use_ts_rws: bool = False,
                                 sampling_explicit: bool = False,
                                 ts_config_dict: Optional[Dict] = None,
                                 ts_rws_method: str = 'ts',
                                 ts_rws_num_iterations: int = 1000,
                                 ts_rws_num_warmup: int = 5,
                                 ts_rws_score_metric: str = '∆G_bound',
                                 ts_rws_score_function: str = 'min',
                                 n_cores: Optional[int] = None,
                                 place_full_enumeration: bool = False,
                                 placement_chunk_size: Optional[int] = None,
                                 placement_resume: bool = False,
                                 placement_reinit_lab_every_n_chunks: int = 1,
                                 placement_force_gc: bool = True,
                                 placement_cleanup_temp_each_chunk: bool = True,
                                 full_enum_reactant_chunk_size: Optional[int] = None,
                                 skip_final_products_csv: bool = False,
                                 fragmenstein_use_pyrosetta: bool = False):
    """
    Elaborate compound using full automatic retrosynthesis.
    """
    start_time, scaffold_placements = start_elaboration(
        product=product, 
        template_path=template_path,
        hits_path=hits_path,
        hits=hits, 
        output_dir=output_dir,
        scaffold_place_num=scaffold_place_num,
        scaffold_place=scaffold_place,
        assert_scaffold_intra_geom_flatness=assert_scaffold_intra_geom_flatness,
        use_pyrosetta=fragmenstein_use_pyrosetta,
    )
    
    if only_scaffold_place:
        end_time = time.time()
        elapsed_time = end_time - start_time
        logger.info(
            f"Finished Syndirella 👑pipeline for compound {product} | {inchi.MolToInchiKey(Chem.MolFromSmiles(product))} "
            f"after {datetime.timedelta(seconds=elapsed_time)}")
        logger.info("")
        return

    if not only_scaffold_place:
        cobbler = Cobbler(
            scaffold_compound=product,
            output_dir=output_dir, 
            atom_diff_min=atom_diff_min,
            atom_diff_max=atom_diff_max,
            elab_single_reactant=elab_single_reactant,
            retro_tool=retro_tool,
            db_search_tool=db_search_tool
        )
        cobbler_workshops: List[CobblersWorkshop] = cobbler.get_routes()
        elaborate_from_cobbler_workshops(
            cobbler_workshops=cobbler_workshops, 
            template_path=template_path,
            hits_path=hits_path, 
            hits=hits, 
            batch_num=batch_num,
            additional_info=additional_info, 
            csv_path=csv_path, 
            output_dir=output_dir,
            scaffold_placements=scaffold_placements,
            substructure_check_products=substructure_check_products,
            use_ts_rws=use_ts_rws,
            sampling_explicit=sampling_explicit,
            ts_rws_method=ts_rws_method,
            ts_rws_num_iterations=ts_rws_num_iterations,
            ts_rws_num_warmup=ts_rws_num_warmup,
            ts_rws_score_metric=ts_rws_score_metric,
            ts_rws_score_function=ts_rws_score_function,
            ts_config_dict=ts_config_dict,
            fragmenstein_expand_isomers=False,  # Auto routes don't use fragmenstein_expand_isomers
            fragmenstein_use_interactions=False,  # Auto routes don't use fragmenstein_use_interactions
            n_cores=n_cores,
            place_full_enumeration=place_full_enumeration,
            placement_chunk_size=placement_chunk_size,
            placement_resume=placement_resume,
            placement_reinit_lab_every_n_chunks=placement_reinit_lab_every_n_chunks,
            placement_force_gc=placement_force_gc,
            placement_cleanup_temp_each_chunk=placement_cleanup_temp_each_chunk,
            full_enum_reactant_chunk_size=full_enum_reactant_chunk_size,
            skip_final_products_csv=skip_final_products_csv
        )
        end_time = time.time()
        elapsed_time = end_time - start_time
        logger.info(
            f"Finished Syndirella 👑pipeline for compound {product} | {inchi.MolToInchiKey(Chem.MolFromSmiles(product))} "
            f"after {datetime.timedelta(seconds=elapsed_time)}")
        logger.info("")


def process_row(row: pd.Series, config: PipelineConfig):
    """
    Process a single row from the input CSV.
    """
    additional_info: dict = check_inputs.format_additional_info(row, config.additional_columns)
    template_path: str = check_inputs.get_template_path(
        template_dir=config.template_dir,
        template=row['template']
    )

    hits: List[str] = check_inputs.get_exact_hit_names(
        row=row, 
        hits_path=config.hits_path,
    )

    try:
        if config.manual_routes:
            reactants, reaction_names, num_steps = check_inputs.format_manual_route(row)
            elaborate_compound_with_manual_routes(
                product=row['smiles'],
                reactants=reactants,
                reaction_names=reaction_names,
                num_steps=num_steps,
                hits=hits,
                template_path=template_path,
                hits_path=config.hits_path,
                batch_num=config.batch_num,
                output_dir=config.output_dir,
                additional_info=additional_info,
                csv_path=config.csv_path,
                atom_diff_min=config.atom_diff_min,
                atom_diff_max=config.atom_diff_max,
                scaffold_place_num=config.scaffold_place_num,
                only_scaffold_place=config.only_scaffold_place,
                scaffold_place=config.scaffold_place,
                elab_single_reactant=config.elab_single_reactant,
                retro_tool=config.retro_tool,
                db_search_tool=config.db_search_tool,
                reference_db=config.reference_db,
                assert_scaffold_intra_geom_flatness=config.assert_scaffold_intra_geom_flatness,
                substructure_check_products= config.substructure_check_products,
                use_ts_rws=config.use_ts_rws,
                sampling_explicit=config.sampling_explicit,
                ts_config_dict=config.ts_config_dict,
                ts_rws_method=config.ts_rws_method,
                ts_rws_num_iterations=config.ts_rws_num_iterations,
                ts_rws_num_warmup=config.ts_rws_num_warmup,
                ts_rws_score_metric=config.ts_rws_score_metric,
                ts_rws_score_function=config.ts_rws_score_function,
                r1_file=config.r1_file,
                r2_file=config.r2_file,
                fragmenstein_expand_isomers=config.fragmenstein_expand_isomers,
                fragmenstein_use_interactions=config.fragmenstein_use_interactions,
                fragmenstein_use_pyrosetta=config.fragmenstein_use_pyrosetta,
                n_cores=config.n_cores,
                place_full_enumeration=config.place_full_enumeration,
                placement_chunk_size=config.placement_chunk_size,
                placement_resume=config.placement_resume,
                placement_reinit_lab_every_n_chunks=config.placement_reinit_lab_every_n_chunks,
                placement_force_gc=config.placement_force_gc,
                placement_cleanup_temp_each_chunk=config.placement_cleanup_temp_each_chunk,
                full_enum_reactant_chunk_size=config.full_enum_reactant_chunk_size,
                skip_final_products_csv=config.skip_final_products_csv
            )
        else:
            elaborate_compound_full_auto(
                product=row['smiles'],
                hits=hits,
                template_path=template_path,
                hits_path=config.hits_path,
                batch_num=config.batch_num,
                output_dir=config.output_dir,
                additional_info=additional_info,
                csv_path=config.csv_path,
                atom_diff_min=config.atom_diff_min,
                atom_diff_max=config.atom_diff_max,
                scaffold_place_num=config.scaffold_place_num,
                only_scaffold_place=config.only_scaffold_place,
                scaffold_place=config.scaffold_place,
                elab_single_reactant=config.elab_single_reactant,
                retro_tool=config.retro_tool,
                db_search_tool=config.db_search_tool,
                assert_scaffold_intra_geom_flatness=config.assert_scaffold_intra_geom_flatness,
                substructure_check_products=config.substructure_check_products,
                use_ts_rws=config.use_ts_rws,
                sampling_explicit=config.sampling_explicit,
                ts_config_dict=config.ts_config_dict,
                ts_rws_method=config.ts_rws_method,
                ts_rws_num_iterations=config.ts_rws_num_iterations,
                ts_rws_num_warmup=config.ts_rws_num_warmup,
                ts_rws_score_metric=config.ts_rws_score_metric,
                ts_rws_score_function=config.ts_rws_score_function,
                n_cores=config.n_cores,
                place_full_enumeration=config.place_full_enumeration,
                placement_chunk_size=config.placement_chunk_size,
                placement_resume=config.placement_resume,
                placement_reinit_lab_every_n_chunks=config.placement_reinit_lab_every_n_chunks,
                placement_force_gc=config.placement_force_gc,
                placement_cleanup_temp_each_chunk=config.placement_cleanup_temp_each_chunk,
                full_enum_reactant_chunk_size=config.full_enum_reactant_chunk_size,
                skip_final_products_csv=config.skip_final_products_csv,
                fragmenstein_use_pyrosetta=config.fragmenstein_use_pyrosetta,
            )
    except Exception as e:
        tb = traceback.format_exc()
        logger.critical(f"Error elaborating compound {row['smiles']}. {tb}")
        structure_outputs.structure_pipeline_outputs(
            error=e,
            csv_path=config.csv_path,
            output_dir=config.output_dir,
            smiles=row['smiles'],
            template_path=template_path,
            hits=hits,
            additional_info=additional_info
        )


def run_pipeline(settings: Dict):
    """
    Run the whole syndirella pipeline! 👑
    """
    # Create configuration object
    config = PipelineConfig.from_settings(settings)
    
    # Log pipeline configuration
    if not config.only_scaffold_place:
        logger.info(f"Running the pipeline with {'manual' if config.manual_routes else 'full auto'} routes.")
        logger.info(f"Database search tool: {config.db_search_tool}")
        logger.info(f"Retrosynthesis tool: {config.retro_tool}")
    
    if config.only_scaffold_place:
        logger.info("Only placing scaffolds!")
    
    if not config.scaffold_place:
        logger.warning("Skipping initial scaffold placement! Immediately starting elaboration process.")
    
    if config.elab_single_reactant:
        logger.info("'--elab_single_reactant' set. Only elaborating a single reactant per elaboration series.")
    
    if config.use_ts_rws:
        logger.info(f"TS/RWS mode enabled: method={config.ts_rws_method}, iterations={config.ts_rws_num_iterations}, "
                   f"score_metric={config.ts_rws_score_metric}, score_function={config.ts_rws_score_function}")
        if config.ts_config_dict:
            logger.info(f"TS configuration loaded from file with {len(config.ts_config_dict)} settings")
        logger.info("TS/RWS will be used for single-step routes only.")

    # Validate inputs
    check_inputs.check_pipeline_inputs(
        csv_path=config.csv_path,
        template_dir=config.template_dir,
        hits_path=config.hits_path,
        additional_columns=config.additional_columns,
        manual_routes=config.manual_routes
    )

    # Load data and process each row
    df = pd.read_csv(config.csv_path)
    for index, row in df.iterrows():
        process_row(row=row, config=config)

    logger.info("Pipeline complete.")
