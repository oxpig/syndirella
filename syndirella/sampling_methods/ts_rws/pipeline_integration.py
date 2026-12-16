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
    using the specified method (TS, RWS, or cooling_rws).
    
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
        method: 'ts', 'rws', or 'cooling_rws'
        num_iterations: Number of iterations to run
        num_warmup: Number of warmup iterations
        scaffold_placements: Dictionary of scaffold placements
        score_metric: Metric to use for scoring ('∆G_bound', '∆∆G', etc.)
        score_function: Function to apply to scores ('min', 'max', 'mean', etc.)
        
    Returns:
        DataFrame with results
    """
    try:
        from syndirella.sampling_methods.ts_rws.ts_main import run_ts_pipeline
        from syndirella.sampling_methods.ts_rws.rws_main import run_rws_pipeline
        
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
        elif method.lower() in ('rws', 'cooling_rws'):
            # Extract RWS-specific parameters from config if available
            scaling = 1
            max_products_to_evaluate = 10000
            min_cpds_per_core = 50
            stop = 6000
            nprocesses = 1
            run_config_dict = dict(ts_config_dict) if ts_config_dict else {}
            
            # Get from ts_config_dict if available (passed via pipeline)
            if run_config_dict:
                scaling = run_config_dict.get('scaling', scaling)
                max_products_to_evaluate = run_config_dict.get('max_products_to_evaluate', max_products_to_evaluate)
                min_cpds_per_core = run_config_dict.get('min_cpds_per_core', min_cpds_per_core)
                stop = run_config_dict.get('stop', stop)
                nprocesses = run_config_dict.get('nprocesses', nprocesses)

            if method.lower() == 'cooling_rws':
                sampling_cfg = run_config_dict.get('sampling', {})
                if not isinstance(sampling_cfg, dict):
                    sampling_cfg = {}
                sampling_cfg.setdefault('method', 'cooling_rws')
                run_config_dict['sampling'] = sampling_cfg
                run_config_dict.setdefault('sampling_method', 'cooling_rws')
            
            results_df, _ = run_rws_pipeline(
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
                score_metric=score_metric,
                score_function=score_function,
                evaluator_class_name=evaluator_class_name,
                evaluator_arg=evaluator_arg,
                reagent_file_list=reagent_file_list,
                scaling=scaling,
                max_products_to_evaluate=max_products_to_evaluate,
                min_cpds_per_core=min_cpds_per_core,
                stop=stop,
                nprocesses=nprocesses,
                ts_config_dict=run_config_dict,
            )
        else:
            raise ValueError(f"Unknown method: {method}. Must be 'ts', 'rws', or 'cooling_rws'.")
        
        return results_df
        
    except ImportError as e:
        logger.error(f"Could not import TS/RWS modules: {e}")
        raise
    except Exception as e:
        logger.error(f"TS/RWS pipeline failed: {e}")
        raise
