#!/usr/bin/env python3
"""
CLI script to run the Syndirella pipeline or justretroquery 🏁
"""
import argparse
import cProfile
import importlib.util
import logging
import os
import sys
import traceback
from typing import Dict, Any

from syndirella.constants import DatabaseSearchTool, RetrosynthesisTool, DEFAULT_DATABASE_SEARCH_TOOL, DEFAULT_RETROSYNTHESIS_TOOL


class SyndirellaHelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Custom help formatter that shows command arguments more clearly."""
    
    def _format_action(self, action):
        # Get the help from the parent class
        help_text = super()._format_action(action)
        
        # If this is a subparser action, format it specially
        if isinstance(action, argparse._SubParsersAction):
            # Get the subparsers
            subparsers = []
            for choice, subparser in action.choices.items():
                # Get the description if available
                description = getattr(subparser, 'description', '')
                subparsers.append(f"  {choice:<15} {subparser.description or subparser.help}")
            
            # Format the subparsers
            help_text = f"{action.help}:\n" + "\n".join(subparsers)
        
        return help_text


def setup_logging(level=logging.INFO):
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler()]
    )


def load_pipeline_module(syndirella_base_path: str, module_relative_path: str):
    pipeline_module_path = os.path.join(syndirella_base_path, module_relative_path)
    spec = importlib.util.spec_from_file_location("syndirella.pipeline", pipeline_module_path)
    pipeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pipeline)
    return pipeline


def validate_api_credentials(settings: Dict[str, Any]):
    retro_tool = RetrosynthesisTool.from_string(settings.get('retro_tool', DEFAULT_RETROSYNTHESIS_TOOL.value))
    db_search_tool = DatabaseSearchTool.from_string(settings.get('db_search_tool', DEFAULT_DATABASE_SEARCH_TOOL.value))
    
    if retro_tool == RetrosynthesisTool.MANIFOLD:
        if not os.environ.get('MANIFOLD_API_KEY'):
            logging.error("MANIFOLD_API_KEY environment variable not set.")
            sys.exit(1)
        if not os.environ.get('MANIFOLD_API_URL'):
            logging.error("MANIFOLD_API_URL environment variable not set.")
            sys.exit(1)
    
    if db_search_tool == DatabaseSearchTool.ARTHOR:
        if not os.environ.get('ARTHOR_API_URL'):
            logging.warning("ARTHOR_API_URL environment variable not set. Using default: https://arthor.docking.org")


def config_parser(syndirella_base_path: str):
    parser = argparse.ArgumentParser(prog="syndirella",
                                     description="Run the Syndirella pipeline with specified configurations.",
                                     epilog=f"Syndirella is installed at {syndirella_base_path} \n",
                                     formatter_class=SyndirellaHelpFormatter)
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Add setup-aizynth command
    setup_parser = subparsers.add_parser('setup-aizynth', 
                                        help='Setup AiZynthFinder data and configuration',
                                        description='Automatically download AiZynthFinder data and create configuration file.')
    
    pipeline_parser = subparsers.add_parser('run', 
                                           help='Run the main Syndirella pipeline',
                                           description='Run the full Syndirella pipeline with specified input files and parameters.')
    pipeline_parser.add_argument('-i', '--input', type=str, required=True, help="Input .csv file path for the pipeline.")
    pipeline_parser.add_argument('-o', '--output', type=str, required=True, help="Output directory for the pipeline results.")
    pipeline_parser.add_argument('-t', '--templates', type=str, required=False,
                        help="Absolute path to a directory containing the template(s).")
    pipeline_parser.add_argument('--hits_path', type=str, required=False,
                        help="Absolute path to hits_path for placements (.sdf or .mol).")
    pipeline_parser.add_argument('--products', type=str, required=False, help="Absolute path to products for placements.")
    pipeline_parser.add_argument('--batch_num', type=int, default=10000, help="Batch number for processing.")
    pipeline_parser.add_argument('--manual', action='store_true', help="Use manual routes for processing.")
    pipeline_parser.add_argument('--only_scaffold_place', action='store_true',
                        help="Only place scaffolds. Do not continue to elaborate.")
    pipeline_parser.add_argument('--scaffold_place_num', type=int, default=5,
                        help="Number of times to attempt scaffold placement.")
    pipeline_parser.add_argument('--retro_tool', type=str, default=DEFAULT_RETROSYNTHESIS_TOOL.value,
                        choices=[tool.value for tool in RetrosynthesisTool],
                        help="Retrosynthesis tool to use.")
    pipeline_parser.add_argument('--db_search_tool', type=str, default=DEFAULT_DATABASE_SEARCH_TOOL.value,
                        choices=[tool.value for tool in DatabaseSearchTool],
                        help="Database search tool to use.")
    pipeline_parser.add_argument('--profile', action='store_true', help="Run the pipeline with profiling.")
    pipeline_parser.add_argument('--atom_diff_min', type=int, default=0,
                        help="Minimum atom difference between elaborations and scaffold to keep.")
    pipeline_parser.add_argument('--atom_diff_max', type=int, default=10,
                        help="Maximum atom difference between elaborations and scaffold to keep.")
    pipeline_parser.add_argument('--just_retro', action='store_true', help="Only run retrosynthesis querying of scaffolds.")
    pipeline_parser.add_argument('--no_scaffold_place', action='store_true',
                        help="Do not place scaffolds initially before elaborating.")
    pipeline_parser.add_argument('--elab_single_reactant', action='store_true',
                        help="Only elaborate one reactant per elaboration series.")
    pipeline_parser.add_argument('--reference_db', type=str,
                        help="Path to reference HIPPO database file for superstructure search, must set --db_search_tool to 'hippo'.")
    pipeline_parser.add_argument('--no_assert_scaffold_intra_geom_flatness', action='store_true',
                        help="Don't check scaffold for intra geometry or flatness.")
    pipeline_parser.add_argument('--substructure_check_products', action='store_true',
                                 help="Only keep products that are superstructures of their scaffolds.")
    pipeline_parser.add_argument('--ts_config', type=str, required=False,
                        help="Path to TS configuration file for TS sampling.")
    pipeline_parser.add_argument('--fragmenstein_expand_isomers', action='store_true',
                        help="Let Fragmenstein handle stereoisomer enumeration instead of enumerating before placement.")
    pipeline_parser.add_argument('--fragmenstein_use_interactions', action='store_true',
                        help="Use Fragmenstein/PLIP interactions instead of HIPPO interactions. Enables PLIP interaction calculation.")
    pipeline_parser.add_argument('--fragmenstein_use_pyrosetta', action='store_true',
                        help="Use PyRosetta (Victor) for Fragmenstein placement instead of RDKit (Wictor).")
    pipeline_parser.add_argument('--r1_file', type=str, required=False,
                        help="Path to reagent file for reactant 1 (.pkl.gz). Only works with manual routes and 1-step reactions. No validation is performed to ensure reagents match the route.")
    pipeline_parser.add_argument('--r2_file', type=str, required=False,
                        help="Path to reagent file for reactant 2 (.pkl.gz). Only works with manual routes and 1-step reactions. No validation is performed to ensure reagents match the route.")
    pipeline_parser.add_argument('--n_cores', type=int, default=None,
                        help="Number of cores for Fragmenstein placement. Default 8. Often set to SLURM_CPUS_PER_TASK.")
    pipeline_parser.add_argument('--place_full_enumeration', action='store_true',
                        help="Place all products: no reactant cap, no atom-diff filter, no placement batch cap.")
    pipeline_parser.add_argument('--placement_chunk_size', type=int, default=None,
                        help="When set, place in chunks of this size and save incrementally to avoid memory blow-up (e.g. 50000).")
    pipeline_parser.add_argument('--placement_resume', action='store_true',
                        help='Resume chunked placement from existing chunk files in output dir (skip clearing output; use with placement_chunk_size).')
    pipeline_parser.add_argument('--placement_reinit_lab_every_n_chunks', type=int, default=1,
                        help="Recreate Fragmenstein laboratory every N chunks (1 = every chunk) to reduce memory accumulation.")
    pipeline_parser.add_argument('--placement_force_gc', dest='placement_force_gc', action='store_true',
                        help="Force Python garbage collection after each placement chunk.")
    pipeline_parser.add_argument('--no_placement_force_gc', dest='placement_force_gc', action='store_false',
                        help="Disable forced garbage collection after each placement chunk.")
    pipeline_parser.set_defaults(placement_force_gc=True)
    pipeline_parser.add_argument('--placement_cleanup_temp_each_chunk', dest='placement_cleanup_temp_each_chunk', action='store_true',
                        help="Clean temporary PLIP/PDB files after each chunk.")
    pipeline_parser.add_argument('--no_placement_cleanup_temp_each_chunk', dest='placement_cleanup_temp_each_chunk', action='store_false',
                        help="Disable per-chunk temporary file cleanup.")
    pipeline_parser.set_defaults(placement_cleanup_temp_each_chunk=True)
    pipeline_parser.add_argument('--full_enum_reactant_chunk_size', type=int, default=None,
                        help="Chunk size for reactant cartesian expansion in full-enumeration product generation.")
    pipeline_parser.add_argument('--skip_final_products_csv', action='store_true',
                        help="Skip writing final products CSV (still writes pkl.gz) to reduce IO/memory pressure.")
    
    add_reaction_parser = subparsers.add_parser('add-reaction', 
                                               help='Add a new reaction to the library',
                                               description='Add a new reaction SMIRKS to the reaction library with optional parent finding.')
    add_reaction_parser.add_argument('--name', type=str, required=True, help="Name of the new reaction.")
    add_reaction_parser.add_argument('--smirks', type=str, required=True, help="SMIRKS string for the reaction.")
    add_reaction_parser.add_argument('--find_parent', action='store_true', 
                        help="If True, treat as a child reaction and find parent based on similarity.")
    add_reaction_parser.add_argument('--fp_type', type=str, default='maccs_rxn_fp',
                        choices=['maccs_rxn_fp', 'morgan_rxn_fp'],
                        help="Fingerprint type for similarity calculation.")
    add_reaction_parser.add_argument('--threshold', type=float, default=0.2,
                        help="Similarity threshold for finding parent reaction.")
    add_reaction_parser.add_argument('--similarity_metric', type=str, default='jaccard',
                        choices=['jaccard', 'cosine'],
                        help="Similarity metric for finding parent reaction.")
    
    run_ts_parser = subparsers.add_parser('run-ts',
                                         help='Run standalone Thompson Sampling iterations',
                                         description='Run TS sampling iterations independently using a TS config file. Input CSV must contain exactly one row.')
    run_ts_parser.add_argument('--ts_config', type=str, required=True, help="Path to TS configuration JSON file.")
    run_ts_parser.add_argument('-i', '--input', type=str, required=True, help="Input CSV file path (must contain exactly one row).")
    run_ts_parser.add_argument('-t', '--templates', type=str, required=True, help="Absolute path to directory containing template PDB file(s).")
    run_ts_parser.add_argument('--hits_path', type=str, required=True, help="Absolute path to hits SDF file for placements.")
    run_ts_parser.add_argument('-o', '--output', type=str, required=True, help="Output directory for TS results.")
    
    run_rws_parser = subparsers.add_parser('run-rws',
                                         help='Run standalone Roulette Wheel Selection iterations',
                                         description='Run RWS sampling iterations independently using a RWS config file. Input CSV must contain exactly one row.')
    run_rws_parser.add_argument('--rws_config', type=str, required=True, help="Path to RWS configuration JSON file.")
    run_rws_parser.add_argument('-i', '--input', type=str, required=False, default=None,
                        help="Input CSV file path (must contain exactly one row). Can also be set in config as 'input_csv'.")
    run_rws_parser.add_argument('-t', '--templates', type=str, required=False, default=None,
                        help="Path to directory containing template PDB file(s). Can also be set in config as 'templates'.")
    run_rws_parser.add_argument('--hits_path', type=str, required=False, default=None,
                        help="Path to hits SDF file for placements. Can also be set in config as 'hits_path'.")
    run_rws_parser.add_argument('-o', '--output', type=str, required=False, default=None,
                        help="Output directory for RWS results. Can also be set in config as 'output'.")
    run_rws_parser.add_argument('--resume', action='store_true',
                        help="Resume from checkpoint if present in output dir; do not clear output directory.")

    run_tabular_ts_parser = subparsers.add_parser(
        'run-tabular-ts',
        help='Run standalone tabular Thompson Sampling iterations (lookup-only)',
        description=(
            'Run tabular TS (true argmax Thompson Sampling, Normal-Normal conjugate updates) '
            'from a JSON config file.  Only DatabaseLookupEvaluator is supported; '
            'no Fragmenstein pose placement is performed.'
        ),
    )
    run_tabular_ts_parser.add_argument(
        '--ts_config', type=str, required=True,
        help="Path to tabular-TS configuration JSON file.",
    )
    run_tabular_ts_parser.add_argument(
        '-o', '--output', type=str, required=False, default=None,
        help="Output directory override (can also be set in config as 'output').",
    )

    run_size_baseline_parser = subparsers.add_parser(
        'run-size-baseline',
        help='Run deterministic size-ordered baseline (Syndirella 1.0)',
        description=(
            'Run the Syndirella 1.0 size-baseline: sort r1/r2 reagents by heavy-atom count, '
            'iterate the top-left corner of the product matrix up to target_depth_pct of all '
            'products, and look up scores via DatabaseLookupEvaluator.'
        ),
    )
    run_size_baseline_parser.add_argument(
        '--config', type=str, required=True,
        help="Path to size-baseline configuration JSON file.",
    )
    run_size_baseline_parser.add_argument(
        '-o', '--output', type=str, required=False, default=None,
        help="Output directory override (can also be set in config as 'output').",
    )

    run_surrogate_parser = subparsers.add_parser('run-surrogate-al',
                                        help='Run standalone Surrogate Active Learning pipeline',
                                        description='Run Surrogate AL sampling iterations independently using a config file.')
    run_surrogate_parser.add_argument('--config', type=str, required=True, help="Path to surrogate_al configuration JSON file.")

    report_order_parser = subparsers.add_parser('report-full-enum-order',
                                        help='Report tile↔placement chunk mapping from a full-enumeration reactant order JSON',
                                        description='Read full_enum_reactant_order.json and report which tiles (i,j) correspond to each placement chunk index; optionally validate and list existing chunk files.')
    report_order_parser.add_argument('--json', type=str, required=True,
                        help='Path to full_enum_reactant_order.json (e.g. from a full-enumeration run output dir).')
    report_order_parser.add_argument('--placement-chunk-size', type=int, required=True,
                        help='Placement chunk size used when running placement (e.g. 5000).')
    report_order_parser.add_argument('--validate', action='store_true',
                        help='Validate the JSON is consistent and exit with non-zero if not.')
    report_order_parser.add_argument('--smiles', action='store_true',
                        help='Include sample r1/r2 SMILES for the first tile in each placement chunk (can be long).')
    report_order_parser.add_argument('--output-dir', type=str, default=None,
                        help='If set, scan only the top level of this chunk dir for placements_chunk_*.pkl.gz and report how many chunks exist (for resume context).')

    return parser


def show_command_help(command_name: str):
    """Show detailed help for a specific command."""
    syndirella_base_path = os.path.dirname(importlib.util.find_spec('syndirella').origin)
    parser = config_parser(syndirella_base_path)
    
    # Get the subparser for the command
    subparsers = [action for action in parser._actions if isinstance(action, argparse._SubParsersAction)]
    if subparsers:
        subparser_action = subparsers[0]
        if command_name in subparser_action.choices:
            subparser_action.choices[command_name].print_help()
        else:
            print(f"Unknown command: {command_name}")
            print("Available commands:")
            for choice in subparser_action.choices:
                print(f"  {choice}")
    else:
        print("No subcommands found")


def setup_aizynthfinder():
    """Setup AiZynthFinder data and configuration."""
    try:
        from syndirella.aizynth.AiZynthManager import AiZynthManager
        
        # Create a temporary manager to trigger setup
        manager = AiZynthManager(auto_setup=True)
        config_path = manager.config_file
        logging.info(f"AiZynthFinder setup complete. Config: {config_path}")
        logging.info("Note: This environment variable is set for the current session only.")
        logging.info("To make it permanent, add this line to your shell profile (~/.bashrc, ~/.zshrc, etc.):")
        logging.info(f'export AIZYNTH_CONFIG_FILE="{config_path}"')

        
    except Exception as e:
        logging.error(f"Error setting up AiZynthFinder: {e}")
        logging.error("Please install AiZynthFinder and run 'download_public_data' manually.")
        sys.exit(1)


def run_pipeline(settings: Dict[str, Any], pipeline):
    logging.info('Running the pipeline...')
    pipeline.run_pipeline(settings)
    logging.info('Pipeline execution completed successfully.')


def run_justretroquery(settings: Dict[str, Any], justretroquery):
    logging.info('Running justretroquery...')
    justretroquery.run_justretroquery(settings)
    logging.info('Justretroquery execution completed successfully.')


def run_ts_command(settings: Dict[str, Any]):
    """Run the standalone TS command."""
    from syndirella.utils import check_inputs
    from syndirella.sampling_methods.ts_rws.ts_runner import run_ts_standalone
    import json
    
    # Validate CSV has exactly one row
    row = check_inputs.check_single_row_csv(settings['input'])
    
    # Extract scaffold from smiles column
    scaffold_smiles = row['smiles']
    
    # Extract hits using existing function
    hits_names = check_inputs.get_exact_hit_names(row, settings['hits_path'])
    
    # Get template path using existing function
    template_name = row.get('template', None)
    if not template_name:
        logging.error("CSV must contain 'template' column.")
        raise ValueError("CSV must contain 'template' column.")
    template_path = check_inputs.get_template_path(settings['templates'], template_name)
    check_inputs.check_apo_template(template_path)
    
    # Load TS config
    ts_config_path = settings['ts_config']
    if not os.path.exists(ts_config_path):
        logging.error(f"TS config file not found: {ts_config_path}")
        raise FileNotFoundError(f"TS config file not found: {ts_config_path}")
    
    with open(ts_config_path, 'r') as f:
        ts_config = json.load(f)
    
    # Validate it's a TS config (has num_ts_iterations, not max_products_to_evaluate)
    if 'max_products_to_evaluate' in ts_config and 'num_ts_iterations' not in ts_config:
        logging.error(f"Config file appears to be an RWS config (has 'max_products_to_evaluate'), not a TS config. Use 'run-rws' command instead.")
        raise ValueError("Config file is an RWS config, not a TS config")
    
    # Run TS standalone
    run_ts_standalone(
        scaffold_smiles=scaffold_smiles,
        hits_names=hits_names,
        template_path=template_path,
        hits_path=settings['hits_path'],
        output_dir=settings['output'],
        ts_config=ts_config,
        input_csv_row=row  # Pass the CSV row to extract base reactants
    )


def run_rws_command(settings: Dict[str, Any]):
    """Run the standalone RWS command."""
    from syndirella.utils import check_inputs
    from syndirella.sampling_methods.ts_rws.rws_runner import run_rws_standalone
    import json
    from pathlib import Path

    # Load RWS config first so we can use input_csv, templates, hits_path from config if not on CLI
    rws_config_path = settings['rws_config']
    if not os.path.exists(rws_config_path):
        logging.error(f"RWS config file not found: {rws_config_path}")
        raise FileNotFoundError(f"RWS config file not found: {rws_config_path}")

    with open(rws_config_path, 'r') as f:
        rws_config = json.load(f)

    config_dir = Path(rws_config_path).resolve().parent

    # Resolve input, templates, hits_path: CLI overrides config; resolve relative paths from config file dir
    def resolve_path(value, name):
        if value is None or value == "":
            return None
        p = Path(value)
        if not p.is_absolute():
            p = (config_dir / p).resolve()
        return str(p)

    input_path = settings.get('input') or rws_config.get('input_csv') or rws_config.get('input')
    input_path = resolve_path(input_path, 'input')
    templates_path = settings.get('templates') or rws_config.get('templates')
    templates_path = resolve_path(templates_path, 'templates')
    hits_path = settings.get('hits_path') or rws_config.get('hits_path')
    hits_path = resolve_path(hits_path, 'hits_path')

    # Lookup-only evaluators (e.g. DatabaseLookupEvaluator) score from a parquet
    # table and never invoke Fragmenstein, so input_csv / templates / hits_path
    # are not required.  scaffold_smiles can be supplied directly in the config.
    _evaluator_cls = rws_config.get('evaluator_class_name', '')
    _is_lookup_only = _evaluator_cls in ('DatabaseLookupEvaluator', 'DatabaseLookup')

    row = None
    scaffold_smiles = None
    hits_names = []
    template_path = None

    if input_path:
        # Full CSV-based path: extract scaffold, hits, template from the CSV row.
        row = check_inputs.check_single_row_csv(input_path)
        scaffold_smiles = row['smiles']
        if hits_path:
            hits_names = check_inputs.get_exact_hit_names(row, hits_path)
        if not _is_lookup_only:
            if not hits_path:
                logging.error("Hits path is required. Set --hits_path or 'hits_path' in the RWS config file.")
                raise ValueError("Hits path is required")
            if not templates_path:
                logging.error("Templates path is required. Set --templates or 'templates' in the RWS config file.")
                raise ValueError("Templates path is required")
            template_name = row.get('template', None)
            if not template_name:
                logging.error("CSV must contain 'template' column.")
                raise ValueError("CSV must contain 'template' column.")
            template_path = check_inputs.get_template_path(templates_path, template_name)
            check_inputs.check_apo_template(template_path)
            check_inputs.validate_template_path_is_file(template_path)
    elif _is_lookup_only:
        # Lookup-only mode: no Fragmenstein paths needed.
        # scaffold_smiles may be at the top level OR inside each series entry.
        scaffold_smiles = rws_config.get('scaffold_smiles')
        series_list = rws_config.get('series', [])
        _all_series_have_scaffold = (
            isinstance(series_list, list)
            and len(series_list) > 0
            and all(bool(s.get('scaffold_smiles')) for s in series_list)
        )
        if not scaffold_smiles and not _all_series_have_scaffold:
            logging.error(
                "Lookup-only evaluator with no input CSV: set 'scaffold_smiles' inside each "
                "series entry in the RWS config file (or provide --input CSV)."
            )
            raise ValueError(
                "scaffold_smiles is required per series entry (or at the top level) in the RWS "
                "config when no input CSV is provided with a lookup-only evaluator"
            )
        hits_path = None
        templates_path = None
    else:
        logging.error("Input CSV path is required. Set --input or 'input_csv' in the RWS config file.")
        raise ValueError("Input CSV path is required")

    output_dir = settings.get('output') or rws_config.get('output')
    if not output_dir:
        logging.error("Output directory is required. Set --output or 'output' in the RWS config file.")
        raise ValueError("Output directory is required")
    output_dir = resolve_path(output_dir, 'output')

    # Validate it's an RWS config (has max_products_to_evaluate, not num_ts_iterations)
    if 'num_ts_iterations' in rws_config and 'max_products_to_evaluate' not in rws_config:
        logging.error(f"Config file appears to be a TS config (has 'num_ts_iterations'), not an RWS config. Use 'run-ts' command instead.")
        raise ValueError("Config file is a TS config, not an RWS config")

    if 'max_products_to_evaluate' not in rws_config:
        logging.warning("Config file does not have 'max_products_to_evaluate' key. Assuming it's an RWS config based on command.")

    # Run RWS standalone
    run_rws_standalone(
        scaffold_smiles=scaffold_smiles,
        hits_names=hits_names,
        template_path=template_path,
        hits_path=hits_path,
        output_dir=output_dir,
        rws_config=rws_config,
        input_csv_row=row,
        resume=settings.get('resume', False),
    )


def run_size_baseline_command(settings: Dict[str, Any]) -> None:
    """Run the standalone size-baseline (Syndirella 1.0) command."""
    import json
    from syndirella.sampling_methods.size_baseline_runner import run_size_baseline_standalone
    from pathlib import Path

    config_path = settings['config']
    if not os.path.exists(config_path):
        logging.error("Size-baseline config file not found: %s", config_path)
        raise FileNotFoundError(f"Size-baseline config file not found: {config_path}")

    with open(config_path, 'r') as f:
        config = json.load(f)

    config_dir = Path(config_path).resolve().parent

    output_dir = settings.get('output') or config.get('output')
    if not output_dir:
        logging.error(
            "Output directory is required. Set --output or 'output' in the config."
        )
        raise ValueError("Output directory is required")

    if not Path(output_dir).is_absolute():
        output_dir = str((config_dir / output_dir).resolve())

    run_size_baseline_standalone(config=config, output_dir=output_dir)


def run_tabular_ts_command(settings: Dict[str, Any]) -> None:
    """Run the standalone tabular Thompson Sampling command."""
    import json
    from syndirella.sampling_methods.ts_rws.tabular_ts_runner import run_tabular_ts_standalone
    from pathlib import Path

    ts_config_path = settings['ts_config']
    if not os.path.exists(ts_config_path):
        logging.error("Tabular-TS config file not found: %s", ts_config_path)
        raise FileNotFoundError(f"Tabular-TS config file not found: {ts_config_path}")

    with open(ts_config_path, 'r') as f:
        ts_config = json.load(f)

    config_dir = Path(ts_config_path).resolve().parent

    # CLI --output overrides config
    output_dir = settings.get('output') or ts_config.get('output')
    if not output_dir:
        logging.error(
            "Output directory is required. Set --output or 'output' in the tabular-TS config."
        )
        raise ValueError("Output directory is required")

    # Resolve relative paths from config file dir
    if not Path(output_dir).is_absolute():
        output_dir = str((config_dir / output_dir).resolve())

    run_tabular_ts_standalone(ts_config=ts_config, output_dir=output_dir)


def main():
    setup_logging()
    
    # Find syndirella package location more robustly
    try:
        # First try the standard approach
        spec = importlib.util.find_spec('syndirella')
        if spec and spec.origin:
            syndirella_base_path = os.path.dirname(spec.origin)
        else:
            # Fallback: use the package's __file__ attribute
            import syndirella
            syndirella_base_path = os.path.dirname(syndirella.__file__)
    except Exception:
        # Final fallback: assume we're in the project directory
        # This works when running from the project root
        current_dir = os.path.dirname(os.path.abspath(__file__))
        if os.path.basename(current_dir) == 'syndirella':
            syndirella_base_path = current_dir
        else:
            # Look for syndirella directory in the current working directory
            cwd = os.getcwd()
            potential_path = os.path.join(cwd, 'syndirella')
            if os.path.exists(potential_path):
                syndirella_base_path = potential_path
            else:
                raise RuntimeError("Could not determine syndirella package location")

    # Check if user wants help for a specific command
    if len(sys.argv) > 1 and sys.argv[1] in ['-h', '--help'] and len(sys.argv) > 2:
        show_command_help(sys.argv[2])
        return

    parser = config_parser(syndirella_base_path)
    args = parser.parse_args()

    # Handle setup-aizynth command
    if hasattr(args, 'command') and args.command == 'setup-aizynth':
        setup_aizynthfinder()
        return

    if args.command == 'add-reaction':
        try:
            from syndirella.route.SmirksLibraryManager import SmirksLibraryManager
            
            constants_dir = os.path.join(syndirella_base_path, 'constants')
            smirks_path = os.path.join(constants_dir, 'RXN_SMIRKS_CONSTANTS.json')
            uspto_path = os.path.join(constants_dir, 'uspto_template_lookup.json')
            
            manager = SmirksLibraryManager(smirks_path, uspto_path)
            
            result = manager.add_reaction_to_library(
                name=args.name,
                smirks=args.smirks,
                find_parent=args.find_parent,
                fp_type=args.fp_type,
                threshold=args.threshold,
                similarity_metric=args.similarity_metric
            )
            logging.info(f"Successfully added reaction: {result}")
            sys.exit(0)
        except Exception as e:
            tb = traceback.format_exc()
            logging.error(f"An error occurred while adding reaction: {tb}")
            sys.exit(1)
    
    elif args.command == 'run-ts':
        settings = vars(args)
        try:
            run_ts_command(settings)
            logging.info('TS command execution completed successfully.')
            sys.exit(0)
        except Exception as e:
            tb = traceback.format_exc()
            logging.error(f"An error occurred during TS command execution: {tb}")
            sys.exit(1)
    elif args.command == 'run-rws':
        settings = vars(args)
        try:
            run_rws_command(settings)
            logging.info('RWS command execution completed successfully.')
            sys.exit(0)
        except Exception as e:
            tb = traceback.format_exc()
            logging.error(f"An error occurred during RWS command execution: {tb}")
            sys.exit(1)

    elif args.command == 'run-tabular-ts':
        settings = vars(args)
        try:
            run_tabular_ts_command(settings)
            logging.info('Tabular TS command execution completed successfully.')
            sys.exit(0)
        except Exception as e:
            tb = traceback.format_exc()
            logging.error(f"An error occurred during tabular TS execution: {tb}")
            sys.exit(1)

    elif args.command == 'run-size-baseline':
        settings = vars(args)
        try:
            run_size_baseline_command(settings)
            logging.info('Size-baseline command execution completed successfully.')
            sys.exit(0)
        except Exception as e:
            tb = traceback.format_exc()
            logging.error(f"An error occurred during size-baseline execution: {tb}")
            sys.exit(1)

    elif args.command == 'run-surrogate-al':
        try:
            from syndirella.sampling_methods.surrogate_al.loop import run_surrogate_al_pipeline
            run_surrogate_al_pipeline(args.config)
            logging.info('Surrogate AL command execution completed successfully.')
            sys.exit(0)
        except Exception as e:
            tb = traceback.format_exc()
            logging.error(f"An error occurred during Surrogate AL execution: {tb}")
            sys.exit(1)

    elif args.command == 'report-full-enum-order':
        try:
            from syndirella.utils.full_enum_order import (
                load_full_enum_reactant_order,
                validate_order_consistent,
                report_placement_chunk_tiles,
                report_existing_chunks_in_dir,
            )
            order = load_full_enum_reactant_order(args.json)
            if args.validate:
                ok, errors = validate_order_consistent(order)
                if not ok:
                    for e in errors:
                        logging.error(e)
                    sys.exit(1)
                logging.info("Validation passed: order file is consistent.")
            if args.output_dir:
                n_files, indices = report_existing_chunks_in_dir(args.output_dir)
                logging.info(f"Existing placement chunks in {args.output_dir}: {n_files} files, indices: {indices}")
            report = report_placement_chunk_tiles(
                order,
                args.placement_chunk_size,
                include_r1_r2_smiles=args.smiles,
            )
            print(report)
            sys.exit(0)
        except FileNotFoundError as e:
            logging.error(str(e))
            sys.exit(1)
        except Exception as e:
            tb = traceback.format_exc()
            logging.error(f"An error occurred: {tb}")
            sys.exit(1)

    if not hasattr(args, 'command') or args.command is None:
        settings = vars(args)
        validate_api_credentials(settings)

        if settings['just_retro']:
            justretroquery = load_pipeline_module(syndirella_base_path, 'justretroquery.py')
            try:
                run_justretroquery(settings, justretroquery)
                sys.exit(0)
            except Exception as e:
                tb = traceback.format_exc()
                logging.error(f"An error occurred during justretroquery execution: {tb}")
                sys.exit(1)

        pipeline = load_pipeline_module(syndirella_base_path, 'pipeline.py')

        if settings['profile']:
            try:
                profiler = cProfile.Profile()
                profiler.enable()
                run_pipeline(settings, pipeline)
                profiler.disable()
                profiler.print_stats(sort='time')
                print('\n\n')
                profiler.print_stats(sort='cumtime')
                sys.exit(0)
            except Exception as e:
                tb = traceback.format_exc()
                logging.error(f"An error occurred during pipeline execution: {tb}")
                sys.exit(1)

        try:
            run_pipeline(settings, pipeline)
        except Exception as e:
            tb = traceback.format_exc()
            logging.error(f"An error occurred during pipeline execution: {tb}")
            sys.exit(1)

    elif args.command == 'run':
        settings = vars(args)
        validate_api_credentials(settings)

        if settings['just_retro']:
            justretroquery = load_pipeline_module(syndirella_base_path, 'justretroquery.py')
            try:
                run_justretroquery(settings, justretroquery)
                sys.exit(0)
            except Exception as e:
                tb = traceback.format_exc()
                logging.error(f"An error occurred during justretroquery execution: {tb}")
                sys.exit(1)

        pipeline = load_pipeline_module(syndirella_base_path, 'pipeline.py')

        if settings['profile']:
            try:
                profiler = cProfile.Profile()
                profiler.enable()
                run_pipeline(settings, pipeline)
                profiler.disable()
                profiler.print_stats(sort='time')
                print('\n\n')
                profiler.print_stats(sort='cumtime')
                sys.exit(0)
            except Exception as e:
                tb = traceback.format_exc()
                logging.error(f"An error occurred during pipeline execution: {tb}")
                sys.exit(1)

        try:
            run_pipeline(settings, pipeline)
        except Exception as e:
            tb = traceback.format_exc()
            logging.error(f"An error occurred during pipeline execution: {tb}")
            sys.exit(1)


if __name__ == '__main__':
    main()
