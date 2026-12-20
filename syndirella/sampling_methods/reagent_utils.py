#!/usr/bin/env python3
"""
RWS utility functions for reading reagents.
Ported from TS_2025/src/rws_utils.py, adapted to support both .smi files and DataFrames.
"""

import gzip
import pickle
import logging
from typing import Dict, List, Optional, Union

import pandas as pd
from rdkit import Chem

from syndirella.sampling_methods.reagent import Reagent

logger = logging.getLogger(__name__)


def create_reagents(filename: str, num_to_select: Optional[int] = None) -> List[Reagent]:
    """
    Creates a list of Reagents from a file.
    
    Supports both .smi files (TS_2025 format) and .pkl.gz files (syndirella DataFrame format).
    
    Args:
        filename: Path to reagent file (.smi or .pkl.gz)
        num_to_select: For dev purposes; the number of molecules to return
        
    Returns:
        List of Reagent objects
    """
    reagent_list = []
    
    # Check if it's a DataFrame file (.pkl.gz) or SMILES file (.smi)
    if filename.endswith('.pkl.gz') or filename.endswith('.pkl'):
        # Load DataFrame format (syndirella format)
        try:
            with gzip.open(filename, 'rb') if filename.endswith('.gz') else open(filename, 'rb') as f:
                df = pickle.load(f)
            
            # Find the SMILES column (could be r1_smiles, r2_smiles, etc. or just smiles)
            smiles_col = None
            for col in df.columns:
                if 'smiles' in col.lower():
                    smiles_col = col
                    break
            
            if smiles_col is None:
                raise ValueError(f"No SMILES column found in {filename}")
            
            # Create reagents from DataFrame
            for idx, row in df.iterrows():
                smiles = row[smiles_col]
                if pd.isna(smiles) or not smiles:
                    continue
                # Use index or name if available as reagent_name
                reagent_name = row.get('name', f"reagent-{idx}")
                reagent = Reagent(reagent_name=str(reagent_name), smiles=str(smiles))
                reagent_list.append(reagent)
                
                if num_to_select is not None and len(reagent_list) >= num_to_select:
                    break
        except Exception as e:
            raise ValueError(f"Error loading DataFrame from {filename}: {e}")
    else:
        # Load SMILES file format (TS_2025 format)
        try:
            with open(filename, "r") as f:
                for line in f.readlines():
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) >= 2:
                        smiles = parts[0]
                        reagent_name = parts[1]
                    elif len(parts) == 1:
                        # If only one part, use it as SMILES and generate name
                        smiles = parts[0]
                        reagent_name = f"reagent-{len(reagent_list)}"
                    else:
                        continue
                    reagent = Reagent(reagent_name=reagent_name, smiles=smiles)
                    reagent_list.append(reagent)
                    
                    if num_to_select is not None and len(reagent_list) >= num_to_select:
                        break
        except Exception as e:
            raise ValueError(f"Error loading SMILES file {filename}: {e}")
    
    return reagent_list


def create_reagents_from_list(smiles_list: List[str], 
                              reagent_names: Optional[List[str]] = None) -> List[Reagent]:
    """
    Creates a list of Reagents from a list of SMILES strings.
    
    Args:
        smiles_list: List of SMILES strings
        reagent_names: Optional list of reagent names (if None, generates names)
        
    Returns:
        List of Reagent objects
    """
    reagent_list = []
    for idx, smiles in enumerate(smiles_list):
        if not smiles or pd.isna(smiles):
            continue
        reagent_name = reagent_names[idx] if reagent_names and idx < len(reagent_names) else f"reagent-{idx}"
        reagent = Reagent(reagent_name=reagent_name, smiles=str(smiles))
        reagent_list.append(reagent)
    return reagent_list


def read_reagents(reagent_file_list: List[str], 
                  num_to_select: Optional[int] = None) -> List[List[Reagent]]:
    """
    Read reagents from file list or DataFrame lists.
    
    Supports both:
    - List of file paths (.smi or .pkl.gz files)
    - List of lists of SMILES strings (for direct use with syndirella)
    
    Args:
        reagent_file_list: List of filenames or list of lists of SMILES strings
        num_to_select: Select how many reagents to read (mostly a development function)
        
    Returns:
        List of lists of Reagent objects, one list per reactant position
    """
    reagents = []
    
    # Check if first element is a string (file path) or list (SMILES list)
    if reagent_file_list and isinstance(reagent_file_list[0], str):
        # File paths
        for reagent_filename in reagent_file_list:
            reagent_list = create_reagents(filename=reagent_filename, num_to_select=num_to_select)
            reagents.append(reagent_list)
    elif reagent_file_list and isinstance(reagent_file_list[0], (list, tuple)):
        # List of lists of SMILES strings
        for smiles_list in reagent_file_list:
            reagent_list = create_reagents_from_list(smiles_list)
            if num_to_select is not None and len(reagent_list) > num_to_select:
                reagent_list = reagent_list[:num_to_select]
            reagents.append(reagent_list)
    else:
        raise ValueError("reagent_file_list must be a list of file paths or a list of lists of SMILES strings")
    
    return reagents


def _reaction_match_column(df, prefix: str) -> Optional[str]:
    """
    The column recording how many times this position's reaction template
    matches each reagent, e.g. 'r2_Amide_Schotten-Baumann_with_amine_num_matches'.

    Only columns for THIS position count: an r1 frame also carries the r2 flag.
    Returns None when the frame does not carry exactly one such column, in which
    case the caller keeps every reagent rather than guess.
    """
    candidates = [
        c for c in getattr(df, "columns", [])
        if c.startswith(f"{prefix}_") and c.endswith("_num_matches")
    ]
    return candidates[0] if len(candidates) == 1 else None


def _drop_unreactive_reagents(df, prefix: str):
    """
    Drop reagents the reaction template cannot act on.

    The database search returns analogues by similarity, so a good share of them
    do not carry the group the reaction needs. The library already computes and
    stores that as <prefix>_<reaction>_num_matches, but sampling used to read
    only <prefix>_smiles and so spent picks on reagents that can never form a
    product. On the EV-A71 2A validation series 1,411 of 2,278 r2 reagents had
    num_matches == 0, and across 2,642 attempts not one of them ever yielded a
    product: the stored count is an exact predictor, not a heuristic.

    Dropping them also makes the product space honest. That series' space is
    35 x 867 = 30,345 reactive combinations, not 35 x 2,278 = 79,730, so a
    budget quoted as a fraction of the space was measured against a denominator
    2.6x too large.

    Returns (frame, n_before, n_after); the frame is unchanged when the library
    carries no usable count column.
    """
    n_before = len(df)
    column = _reaction_match_column(df, prefix)
    if column is None:
        logger.info(
            "Library analogues for %s carry no reaction-match count; keeping all "
            "%d reagent(s). Sampling may spend picks on reagents the reaction "
            "cannot act on.", prefix, n_before,
        )
        return df, n_before, n_before

    counts = pd.to_numeric(df[column], errors="coerce").fillna(0)
    reactive = df[counts > 0]
    n_after = len(reactive)
    if n_after < n_before:
        logger.info(
            "%s: keeping %d of %d reagent(s) that the reaction can act on "
            "(%d dropped with %s == 0; they cannot form a product).",
            prefix, n_after, n_before, n_before - n_after, column,
        )
    else:
        logger.info("%s: all %d reagent(s) can take part in the reaction.",
                    prefix, n_before)
    return reactive, n_before, n_after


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
    nominal_counts: List[int] = []
    for prefix in sorted(frames.keys()):
        entry = frames[prefix]
        df = entry[0] if isinstance(entry, tuple) else entry
        column = f"{prefix}_smiles"
        if df is None or column not in getattr(df, "columns", []):
            logger.warning("Library analogues for %s have no %s column.", prefix, column)
            return None
        # Reagents the reaction cannot act on can never form a product, so
        # they must not reach the sampler or the space-size arithmetic.
        reactive_df, n_before, n_after = _drop_unreactive_reagents(df, prefix)
        nominal_counts.append(n_before)
        smiles = reactive_df[column].dropna().astype(str).unique().tolist()
        if not smiles:
            if n_before:
                logger.warning(
                    "Library analogues for %s have %d reagent(s) but none that "
                    "the reaction can act on; sampling has nothing to explore.",
                    prefix, n_before,
                )
            else:
                logger.warning("Library analogues for %s are empty.", prefix)
            return None
        reagent_lists.append(smiles)

    if len(reagent_lists) != 2:
        logger.warning(
            "Reactant-space sampling expects 2 reactant positions, library has %d.",
            len(reagent_lists),
        )
        return None

    # State both sizes once, so a budget given as a fraction of "the space" is
    # never ambiguous about which space it is a fraction of.
    reactive_space = 1
    for lst in reagent_lists:
        reactive_space *= len(lst)
    nominal_space = 1
    for n in nominal_counts:
        nominal_space *= n
    if nominal_space != reactive_space:
        logger.info(
            "Reactive product space: %d combination(s) (%s), down from %d before "
            "unreactive reagents were dropped. --budget is a fraction of the "
            "reactive space.",
            reactive_space,
            " x ".join(str(len(lst)) for lst in reagent_lists),
            nominal_space,
        )
    else:
        logger.info(
            "Product space: %d combination(s) (%s).",
            reactive_space, " x ".join(str(len(lst)) for lst in reagent_lists),
        )
    return reagent_lists


def get_base_reactant_mols_from_library(library) -> Dict[int, Chem.Mol]:
    """The library's original reactants, 1-indexed as create_minimal_library expects."""
    reactants = getattr(getattr(library, "reaction", None), "reactants", None) or []
    return {i + 1: mol for i, mol in enumerate(reactants) if mol is not None}
