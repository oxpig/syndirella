#!/usr/bin/env python3
"""
RWS utility functions for reading reagents.
Ported from TS_2025/src/rws_utils.py, adapted to support both .smi files and DataFrames.
"""

import gzip
import pickle
from typing import List, Optional, Union

import pandas as pd

from syndirella.sampling_methods.ts_rws.rws_reagent import Reagent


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

