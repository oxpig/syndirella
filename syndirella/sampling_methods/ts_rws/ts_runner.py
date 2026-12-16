#!/usr/bin/env python3
"""
TS Runner module for standalone TS sampling.

This module provides functions to run TS sampling independently from the main pipeline,
using a TS config file and minimal Library/Reaction mocks.
"""

import logging
import os
import shutil
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdChemReactions import ReactionFromSmarts

import syndirella.utils.fairy as fairy
from syndirella.route.Library import Library
from syndirella.route.Reaction import Reaction
from syndirella.route.SMARTSHandler import SMARTSHandler
from syndirella.constants import DatabaseSearchTool, DEFAULT_DATABASE_SEARCH_TOOL

logger = logging.getLogger(__name__)


class CustomSMARTSHandler(SMARTSHandler):
    """
    Custom SMARTSHandler that includes a custom reaction SMARTS.
    """
    
    def __init__(self, reaction_name: str, reaction_smarts: str):
        """
        Create SMARTSHandler with a custom reaction.
        
        Args:
            reaction_name: Name of the reaction
            reaction_smarts: SMARTS string for the reaction
        """
        # Call parent init to load standard reactions
        super().__init__()
        
        # Add our custom reaction
        self.reaction_smarts[reaction_name] = ReactionFromSmarts(reaction_smarts)
        
        # Parse SMARTS to populate reactant/product dicts
        reactants_part, products_part = reaction_smarts.split(">>")
        try:
            react1, react2 = reactants_part.split(".")
        except ValueError:
            react1, react2 = reactants_part, None
        
        self.reactant1_dict[reaction_name] = react1
        self.reactant2_dict[reaction_name] = react2
        self.product_smarts[reaction_name] = products_part
        self.n_reactants_per_reaction[reaction_name] = 1 if react2 is None else 2
        
        # Create patterns using instance method
        # from_SMARTS_to_patterns returns tuple of (key, mol) tuples
        # Since super().__init__() was called, pattern_* attributes already exist as tuples
        # We need to extend them with the new reaction patterns
        new_pattern_products = self.from_SMARTS_to_patterns({reaction_name: products_part})
        self.pattern_products = tuple(list(self.pattern_products) + list(new_pattern_products))
        
        new_pattern_reactant1 = self.from_SMARTS_to_patterns({reaction_name: react1})
        self.pattern_reactant1 = tuple(list(self.pattern_reactant1) + list(new_pattern_reactant1))
        
        if react2:
            new_pattern_reactant2 = self.from_SMARTS_to_patterns({reaction_name: react2})
            self.pattern_reactant2 = tuple(list(self.pattern_reactant2) + list(new_pattern_reactant2))


def create_minimal_reaction(reaction_smarts: str,
                            scaffold_smiles: str,
                            reaction_name: str = "TS_Reaction",
                            route_uuid: str = None,
                            base_reactant_mols: Optional[Dict[int, Chem.Mol]] = None) -> Reaction:
    """
    Create a Reaction object for TS standalone mode.
    
    Args:
        reaction_smarts: Reaction SMARTS string
        scaffold_smiles: Scaffold SMILES string
        reaction_name: Name of reaction
        route_uuid: Route UUID
        
    Returns:
        Reaction object
    """
    # Create scaffold molecule
    scaffold_mol = Chem.MolFromSmiles(scaffold_smiles)
    if scaffold_mol is None:
        raise ValueError(f"Invalid scaffold SMILES: {scaffold_smiles}")
    
    # Parse SMARTS to get reactant SMILES patterns
    reactants_part, products_part = reaction_smarts.split(">>")
    reactant_parts = reactants_part.split(".")
    
    # Create dummy reactant molecules from SMARTS patterns
    # For TS standalone mode, we don't need real reactant molecules since:
    # 1. Reagents are already ordered correctly from reagent_file_list
    # 2. We only need reaction_pattern, scaffold, and reaction_name from Reaction
    # 3. The actual product generation uses reaction_pattern.RunReactants() with real reagents
    # 4. Attachment finding is now lazy-loaded, so it won't run unless needed
    reactant_mols = []
    for reactant_smarts in reactant_parts:
        # Try to create molecule from SMARTS pattern
        reactant_mol = Chem.MolFromSmarts(reactant_smarts)
        if reactant_mol is None:
            # If SMARTS doesn't create a valid molecule, use scaffold as fallback
            reactant_mol = Chem.Mol(scaffold_mol)
        reactant_mols.append(reactant_mol)
    
    # Create custom SMARTSHandler with our reaction
    smarts_handler = CustomSMARTSHandler(reaction_name, reaction_smarts)
    
    # Create Reaction object
    # For TS standalone mode, we need:
    # 1. reaction_pattern - to run the reaction and generate products (via reaction.RunReactants())
    # 2. scaffold - for atom difference calculations
    # 3. reaction_name - for metadata/file naming
    # 4. matched_smarts_index_to_reactant - needed for ordering analogues (populated from reagent files)
    reaction = Reaction(
        scaffold=scaffold_mol,
        reactants=reactant_mols,
        reaction_name=reaction_name,
        smarts_handler=smarts_handler,
        route_uuid=route_uuid or str(uuid.uuid4())
    )
    
    # Populate matched_smarts_index_to_reactant directly from base_reactant_mols if available
    # Extract reactant index from reagent file columns (r1 -> 1, r2 -> 2)
    if base_reactant_mols:
        matched_smarts_index_to_reactant = {}
        for reactant_index, base_mol in base_reactant_mols.items():
            # Get the SMARTS pattern for this reactant index
            if reactant_index == 1:
                smarts_pattern = smarts_handler.reactant1_dict.get(reaction_name)
            elif reactant_index == 2:
                smarts_pattern = smarts_handler.reactant2_dict.get(reaction_name)
            else:
                logger.warning(f"Unsupported reactant index: {reactant_index}")
                continue
            
            if smarts_pattern is None:
                logger.warning(f"No SMARTS pattern found for reactant index {reactant_index} in reaction {reaction_name}")
                continue
            
            # Find matching atoms in base_mol for the SMARTS pattern
            smarts_mol = Chem.MolFromSmarts(smarts_pattern)
            if smarts_mol is None:
                logger.warning(f"Could not parse SMARTS pattern: {smarts_pattern}")
                continue
            
            matches = base_mol.GetSubstructMatches(smarts_mol)
            if len(matches) == 0:
                # This is expected - base reactants from CSV may not match SMARTS exactly
                # The reagents were already filtered by boolean columns, so this is just for atom_diff calculation
                logger.debug(f"No matches found for SMARTS pattern {smarts_pattern} in base reactant {reactant_index} (this is expected if base reactant doesn't match SMARTS exactly)")
                # Use empty list as fallback - still create entry so order_analogues can access it
                matched_atoms = []
            else:
                matched_atoms = list(matches[0])  # Use first match
            
            # Store: (reactant_mol, matched_atom_indices, smarts_pattern)
            matched_smarts_index_to_reactant[reactant_index] = (base_mol, matched_atoms, smarts_pattern)
        
        # Set the matched_smarts_index_to_reactant directly
        reaction.matched_smarts_index_to_reactant = matched_smarts_index_to_reactant
        logger.debug(f"Populated matched_smarts_index_to_reactant for indices: {sorted(matched_smarts_index_to_reactant.keys())}")
        
        # Ensure all reactant indices that will be used have entries
        # Check how many reactants are in the reaction
        n_reactants = smarts_handler.n_reactants_per_reaction.get(reaction_name, 1)
        for idx in range(1, n_reactants + 1):
            if idx not in matched_smarts_index_to_reactant:
                logger.warning(f"Missing base_reactant_mols entry for reactant {idx}. Creating fallback entry.")
                # Create a fallback entry using the scaffold as the base reactant
                matched_smarts_index_to_reactant[idx] = (scaffold_mol, [], None)
    else:
        # Fallback: trigger lazy loading if base_reactant_mols not provided
        logger.debug("base_reactant_mols not provided, triggering lazy loading of matched_smarts_index_to_reactant")
        _ = reaction.matched_smarts_index_to_reactant
    
    return reaction


def create_minimal_library(reagent_lists: List[List[str]],
                           reaction_smarts: str,
                           scaffold_smiles: str,
                           output_dir: str,
                           route_uuid: str,
                           atom_diff_min: int = 0,
                           atom_diff_max: int = 10,
                           reaction_name: str = "TS_Reaction",
                           base_reactant_mols: Optional[Dict[int, Chem.Mol]] = None) -> Library:
    """
    Create a minimal Library object populated with reagents for TS standalone mode.
    
    Args:
        reagent_lists: List of reagent lists, one per reactant position
        reaction_smarts: Reaction SMARTS string
        scaffold_smiles: Scaffold SMILES string
        output_dir: Output directory
        route_uuid: Route UUID
        atom_diff_min: Minimum atom difference
        atom_diff_max: Maximum atom difference
        reaction_name: Name of reaction
        base_reactant_mols: Optional dict mapping reactant index to base molecule.
                          If None, will be extracted from reagent_lists (first SMILES per list).
        
    Returns:
        Library object with populated analogues_dataframes
    """
    """
    Create a minimal Library object populated with reagents for TS standalone mode.
    
    Args:
        reagent_lists: List of reagent lists, one per reactant position
        reaction_smarts: Reaction SMARTS string
        scaffold_smiles: Scaffold SMILES string
        output_dir: Output directory
        route_uuid: Route UUID
        atom_diff_min: Minimum atom difference
        atom_diff_max: Maximum atom difference
        reaction_name: Name of reaction
        
    Returns:
        Library object with populated analogues_dataframes
    """
    # Generate ID from scaffold
    scaffold_mol = Chem.MolFromSmiles(scaffold_smiles)
    if scaffold_mol is None:
        raise ValueError(f"Invalid scaffold SMILES: {scaffold_smiles}")
    
    library_id = fairy.generate_inchi_ID(scaffold_smiles, isomeric=False)
    
    # Extract base reactant molecules from reagent_lists if not provided
    # Use the first SMILES from each reagent list to create base molecules
    if base_reactant_mols is None or len(base_reactant_mols) == 0:
        base_reactant_mols = {}
        for i, reagent_list in enumerate(reagent_lists):
            if len(reagent_list) > 0:
                reactant_index = i + 1  # 1-based index (r1, r2, etc.)
                first_smiles = reagent_list[0]
                base_mol = Chem.MolFromSmiles(first_smiles)
                if base_mol is not None:
                    base_reactant_mols[reactant_index] = base_mol
                    logger.debug(f"Extracted base reactant molecule for r{reactant_index} from first SMILES: {first_smiles}")
    
    # Ensure base_reactant_mols has entries for all reactant positions that will be used
    # This is critical for order_analogues() which accesses matched_smarts_index_to_reactant[reactant_index]
    scaffold_mol = Chem.MolFromSmiles(scaffold_smiles)
    if scaffold_mol is None:
        raise ValueError(f"Invalid scaffold SMILES: {scaffold_smiles}")
    
    # Determine how many reactants are expected based on reagent_lists
    for i, reagent_list in enumerate(reagent_lists):
        reactant_index = i + 1  # 1-based index
        if reactant_index not in base_reactant_mols:
            logger.warning(f"No base_reactant_mols entry for reactant {reactant_index}. Using scaffold as fallback.")
            base_reactant_mols[reactant_index] = scaffold_mol
    
    # Create reaction (will use base_reactant_mols to populate matched_smarts_index_to_reactant)
    reaction = create_minimal_reaction(
        reaction_smarts=reaction_smarts,
        scaffold_smiles=scaffold_smiles,
        reaction_name=reaction_name,
        route_uuid=route_uuid,
        base_reactant_mols=base_reactant_mols
    )
    
    # Verify that matched_smarts_index_to_reactant has entries for all reactant indices
    # This is critical for order_analogues() which accesses matched_smarts_index_to_reactant[reactant_index][0]
    if hasattr(reaction, 'matched_smarts_index_to_reactant') and reaction.matched_smarts_index_to_reactant:
        for i, reagent_list in enumerate(reagent_lists):
            reactant_index = i + 1
            if reactant_index not in reaction.matched_smarts_index_to_reactant:
                logger.warning(f"matched_smarts_index_to_reactant missing entry for reactant {reactant_index}. Creating fallback.")
                reaction.matched_smarts_index_to_reactant[reactant_index] = (scaffold_mol, [], None)
    else:
        # If matched_smarts_index_to_reactant is empty or None, populate it with fallback entries
        logger.warning("matched_smarts_index_to_reactant is empty. Creating fallback entries.")
        if not hasattr(reaction, 'matched_smarts_index_to_reactant') or reaction.matched_smarts_index_to_reactant is None:
            reaction.matched_smarts_index_to_reactant = {}
        for i, reagent_list in enumerate(reagent_lists):
            reactant_index = i + 1
            reaction.matched_smarts_index_to_reactant[reactant_index] = (scaffold_mol, [], None)
    
    # Create Library object
    library = Library(
        reaction=reaction,
        output_dir=output_dir,
        id=library_id,
        num_steps=1,
        current_step=1,
        filter=False,
        route_uuid=route_uuid,
        atom_diff_min=atom_diff_min,
        atom_diff_max=atom_diff_max,
        db_search_tool=DEFAULT_DATABASE_SEARCH_TOOL,
        elab_single_reactant=False,
        elab_single_reactant_int=None,
        reference_db=None
    )
    
    # Populate analogues_dataframes with reagents
    # Format: Dict[str, Tuple[pd.DataFrame, Tuple[str, str]]]
    # Key is reactant prefix (r1, r2, etc.)
    # Value is tuple of (DataFrame, (column1, column2))
    library.analogues_dataframes = {}
    
    for i, reagents in enumerate(reagent_lists, start=1):
        prefix = f"r{i}"
        
        # Create DataFrame with reagent SMILES
        reagent_mols = []
        valid_reagents = []
        for smi in reagents:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                reagent_mols.append(mol)
                valid_reagents.append(smi)
        
        if len(valid_reagents) == 0:
            logger.warning(f"No valid reagents found for {prefix}, creating empty DataFrame")
            # Create empty DataFrame to maintain structure
            df = pd.DataFrame(columns=[f"{prefix}_smiles", f"{prefix}_mol", 
                                      f"{prefix}_{reaction_name}", 
                                      f"{prefix}_{reaction_name}_num_matches",
                                      f"{prefix}_is_previous_product"])
            other_prefix = f"r{2 if i == 1 else 1}" if len(reagent_lists) > 1 else None
            analogue_columns = (
                f"{prefix}_{reaction_name}",
                f"{other_prefix}_{reaction_name}" if other_prefix else f"{prefix}_{reaction_name}"
            )
            library.analogues_dataframes[prefix] = (df, analogue_columns)
            continue
        
        # Create DataFrame similar to what Library.process_analogues() creates
        df = pd.DataFrame({
            f"{prefix}_smiles": valid_reagents,
            f"{prefix}_mol": reagent_mols,
            f"{prefix}_{reaction_name}": [True] * len(reagent_mols),  # All match
            f"{prefix}_{reaction_name}_num_matches": [1] * len(reagent_mols),
            f"{prefix}_is_previous_product": [False] * len(reagent_mols),
            'flag': [None] * len(reagent_mols)  # Add flag column (None since already filtered)
        })
        
        # Pre-calculate num_atom_diff to avoid redundant calculation in order_analogues
        if reactant_index in base_reactant_mols:
            base_reactant = base_reactant_mols[reactant_index]
            # Calculate num_atom_diff using absolute difference (same as order_analogues)
            df[f'{prefix}_num_atom_diff'] = df[f"{prefix}_mol"].apply(
                lambda mol: mol.GetNumAtoms() - base_reactant.GetNumAtoms()
            )
            # Sort by num_atom_diff (same as order_analogues does)
            df = df.sort_values(by=[f'{prefix}_num_atom_diff'])
            logger.debug(f"Pre-calculated num_atom_diff for {prefix} ({len(df)} reagents)")
        else:
            logger.warning(f"No base_reactant_mols for {prefix}, num_atom_diff will be calculated later")
        
        # Add column for other reactant (if exists)
        other_prefix = None
        if len(reagent_lists) > 1:
            other_prefix = f"r{2 if i == 1 else 1}"
            df[f"{other_prefix}_{reaction_name}"] = [False] * len(reagent_mols)
        
        # Create column tuple (matching what Library expects)
        analogue_columns = (
            f"{prefix}_{reaction_name}",
            f"{other_prefix}_{reaction_name}" if other_prefix else f"{prefix}_{reaction_name}"
        )
        
        library.analogues_dataframes[prefix] = (df, analogue_columns)
    
    return library


def filter_reagents_for_ts(reagent_dataframes: Dict[int, pd.DataFrame],
                           base_reactant_mols: Dict[int, Chem.Mol],
                           reaction_name: str,
                           atom_diff_min: int,
                           output_dir: str) -> List[List[str]]:
    """
    Filter reagents using boolean columns from reagent files and atom_diff_min filtering.
    
    Filters based on:
    - Keep rows where rX_rxn_name is TRUE (matches SMARTS for this reactant)
    - Discard rows where r(other_index)_rxn_name is TRUE (contains SMARTS of other reactant)
    - Filter by atom_diff_min (>= min)
    
    Args:
        reagent_dataframes: Dict mapping reactant index to DataFrame with reagent data
        base_reactant_mols: Dict mapping reactant index to base reactant molecule
        reaction_name: Name of reaction (e.g., 'Amidation')
        atom_diff_min: Minimum atom difference (filter >= min)
        output_dir: Output directory to save filtered CSV files
        
    Returns:
        Filtered reagent lists (List[List[str]])
    """
    import syndirella.utils.fairy as fairy
    
    logger.info("=" * 60)
    logger.info("Filtering reagents for TS sampling")
    logger.info("=" * 60)
    
    filtered_reagent_lists = []
    all_filtered_data = []  # For saving to CSV
    
    # Get all reactant indices
    reactant_indices = sorted(reagent_dataframes.keys())
    
    for reactant_index in reactant_indices:
        prefix = f"r{reactant_index}"
        df = reagent_dataframes[reactant_index].copy()
        
        initial_count = len(df)
        logger.info(f"Filtering {initial_count} reagents for {prefix}...")
        
        # Get base reactant molecule
        base_reactant_mol = base_reactant_mols.get(reactant_index)
        if base_reactant_mol is None:
            logger.warning(f"No base reactant molecule found for reactant index {reactant_index}")
            filtered_reagent_lists.append([])
            continue
        
        # Find boolean columns for this reactant and other reactant
        rX_col = f"r{reactant_index}_{reaction_name}"
        other_indices = [idx for idx in reactant_indices if idx != reactant_index]
        
        # Step 1: Filter by boolean columns
        # Keep rows where rX_rxn_name is TRUE
        if rX_col not in df.columns:
            logger.warning(f"Boolean column {rX_col} not found in DataFrame for {prefix}")
            filtered_reagent_lists.append([])
            continue
        
        # Filter: keep only rows where rX_rxn_name is TRUE
        df = df[df[rX_col] == True].copy()
        boolean_kept = len(df)  # Save count after boolean filter
        boolean_filtered = initial_count - boolean_kept
        boolean_pct = round((boolean_filtered / initial_count * 100), 2) if initial_count > 0 else 0
        logger.info(f"  {prefix}: {boolean_kept}/{initial_count} reagents have {rX_col}=TRUE ({boolean_filtered} filtered out, {boolean_pct}%)")
        
        # Discard rows where other reactant's boolean is TRUE
        for other_idx in other_indices:
            other_col = f"r{other_idx}_{reaction_name}"
            if other_col in df.columns:
                before_other_filter = len(df)
                df = df[df[other_col] != True].copy()
                other_filtered = before_other_filter - len(df)
                if other_filtered > 0:
                    logger.info(f"  {prefix}: Removed {other_filtered} reagents with {other_col}=TRUE (selectivity filter)")
        
        # Step 2: Get SMILES column name
        smiles_col = f"r{reactant_index}_smiles"
        if smiles_col not in df.columns:
            logger.warning(f"SMILES column {smiles_col} not found in DataFrame for {prefix}")
            filtered_reagent_lists.append([])
            continue
        
        # Step 3: Convert SMILES to molecules and filter out None
        valid_mask = df[smiles_col].notna()
        df = df[valid_mask].copy()
        invalid_count = initial_count - len(df) - boolean_filtered
        invalid_pct = round((invalid_count / initial_count * 100), 2) if initial_count > 0 else 0
        logger.info(f"  {prefix}: {len(df)} valid SMILES ({invalid_count} invalid, {invalid_pct}%)")
        
        # Convert to molecules for chirality removal and deduplication
        reagent_mols = []
        valid_indices = []
        for idx, row in df.iterrows():
            smiles = row[smiles_col]
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                reagent_mols.append(mol)
                valid_indices.append(idx)
        
        # Step 4: Remove chirality
        before_chirality = len(reagent_mols)
        reagent_mols = fairy.remove_chirality(reagent_mols)
        after_chirality = len(reagent_mols)
        logger.info(f"  {prefix}: Removed chirality from {after_chirality} molecules")
        
        # Step 5: Remove duplicate molecules
        before_dedup = len(reagent_mols)
        reagent_mols = fairy.remove_repeat_mols(reagent_mols)
        after_dedup = len(reagent_mols)
        dup_count = before_dedup - after_dedup
        dup_pct = round((dup_count / before_dedup * 100), 2) if before_dedup > 0 else 0
        logger.info(f"  {prefix}: {after_dedup} unique molecules after removing {dup_count} duplicates ({dup_pct}%)")
        
        # Step 6: Filter by atom_diff_min
        filtered_reagents = []
        filtered_smiles = []
        filtered_atom_diffs = []
        atom_diff_filtered = 0
        
        for mol in reagent_mols:
            # Calculate atom difference
            atom_diff = mol.GetNumAtoms() - base_reactant_mol.GetNumAtoms()
            
            # Filter by atom_diff_min only (>= min, not <= max)
            if atom_diff < atom_diff_min:
                atom_diff_filtered += 1
                continue  # Below minimum
            
            # Convert back to SMILES (canonicalized, chirality removed)
            smiles = Chem.MolToSmiles(mol)
            filtered_reagents.append(smiles)
            filtered_smiles.append(smiles)
            filtered_atom_diffs.append(atom_diff)
        
        filtered_reagent_lists.append(filtered_reagents)
        
        # Calculate statistics
        final_count = len(filtered_reagents)
        total_filtered = initial_count - final_count
        total_filtered_pct = round((total_filtered / initial_count * 100), 2) if initial_count > 0 else 0
        atom_diff_pct = round((atom_diff_filtered / after_dedup * 100), 2) if after_dedup > 0 else 0
        
        logger.info(f"  {prefix}: Filtering statistics:")
        logger.info(f"    - Initial reagents: {initial_count}")
        logger.info(f"    - Boolean filter (kept {rX_col}=TRUE): {boolean_kept} kept, {boolean_filtered} filtered out ({boolean_pct}%)")
        logger.info(f"    - Invalid SMILES: {invalid_count} ({invalid_pct}%)")
        logger.info(f"    - Duplicates removed: {dup_count} ({dup_pct}%)")
        logger.info(f"    - Atom diff < {atom_diff_min}: {atom_diff_filtered} ({atom_diff_pct}%)")
        logger.info(f"    - Final filtered reagents: {final_count} ({round((final_count / initial_count * 100), 2)}%)")
        logger.info(f"    - Total filtered out: {total_filtered} ({total_filtered_pct}%)")
        
        # Store data for CSV
        all_filtered_data.append({
            'reactant_position': prefix,
            'smiles': filtered_smiles,
            'atom_diff': filtered_atom_diffs
        })
    
    # Save filtered reagents to CSV
    csv_path = os.path.join(output_dir, 'filtered_reagents.csv')
    csv_rows = []
    for data in all_filtered_data:
        for smiles, atom_diff in zip(data['smiles'], data['atom_diff']):
            csv_rows.append({
                'reactant_position': data['reactant_position'],
                'smiles': smiles,
                'atom_diff': atom_diff
            })
    
    if csv_rows:
        filtered_df = pd.DataFrame(csv_rows)
        filtered_df.to_csv(csv_path, index=False)
        logger.info(f"Saved {len(csv_rows)} filtered reagents to {csv_path}")
    else:
        logger.warning("No filtered reagents to save")
    
    logger.info("=" * 60)
    return filtered_reagent_lists


def run_ts_standalone(scaffold_smiles: str,
                     hits_names: List[str],
                     template_path: str,
                     hits_path: str,
                     output_dir: str,
                     ts_config: Dict[str, Any],
                     input_csv_row: pd.Series = None) -> None:
    """
    Run TS sampling standalone using TS config.
    
    Args:
        scaffold_smiles: Scaffold SMILES string
        hits_names: List of hit names
        template_path: Path to template PDB file
        hits_path: Path to hits SDF file
        output_dir: Output directory
        ts_config: TS configuration dictionary
    """
    logger.info("=" * 60)
    logger.info("Running Standalone TS Sampling")
    logger.info("=" * 60)
    
    # Extract config parameters
    reagent_file_list = ts_config.get('reagent_file_list', [])
    reaction_smarts = ts_config.get('reaction_smarts')
    
    # Support both old format (num_warmup_trials + num_ts_iterations) and new format (max_total_placements)
    max_total_placements = ts_config.get('max_total_placements', None)
    
    if max_total_placements is not None:
        # New format: calculate iterations based on max_total_placements
        # Still need num_warmup_trials to determine warmup iterations
        num_warmup_trials = ts_config.get('num_warmup_trials', 3)
        logger.info(f"Using max_total_placements={max_total_placements} with num_warmup_trials={num_warmup_trials}")
        # num_iterations will be calculated after we know reagent counts
        num_iterations = None  # Will be calculated later
        num_warmup = num_warmup_trials
    else:
        # Old format: use explicit num_warmup_trials and num_ts_iterations
        num_iterations = ts_config.get('num_ts_iterations', 1000)
        num_warmup = ts_config.get('num_warmup_trials', 5)
        logger.info(f"Using legacy format: num_warmup_trials={num_warmup}, num_ts_iterations={num_iterations}")
    
    ts_mode = ts_config.get('ts_mode', 'maximize')
    max_reagents_per_set = ts_config.get('max_reagents_per_set', None)  # For test mode: limit reagents per set
    cleanup_old_poses = ts_config.get('cleanup_old_poses', False)  # Enable periodic pose cleanup
    max_poses_to_keep = ts_config.get('max_poses_to_keep', None)  # Max total poses to keep (None = unlimited)
    keep_recent_runs = ts_config.get('keep_recent_runs', 1)  # Number of recent runs to keep (default: keep only current run)
    n_cores = ts_config.get('n_cores', None)  # Number of cores for Fragmenstein parallelization (default: 8)  # Extract ts_mode from config
    evaluation_batch_size = ts_config.get('evaluation_batch_size', 200)  # Batch size for pose evaluation (default: 200)
    evaluator_class_name = ts_config.get('evaluator_class_name')
    evaluator_arg = ts_config.get('evaluator_arg', {})
    reaction_name = ts_config.get('reaction_name', 'TS_Reaction')
    atom_diff_min = ts_config.get('atom_diff_min', 0)
    atom_diff_max = ts_config.get('atom_diff_max', 10)
    expand_isomers = ts_config.get('fragmenstein_expand_isomers', False)
    use_fragmenstein_interactions = ts_config.get('fragmenstein_use_interactions', False)
    
    if not reaction_smarts:
        raise ValueError("TS config must contain 'reaction_smarts'")
    
    if not reagent_file_list:
        raise ValueError("TS config must contain 'reagent_file_list'")
    
    # Extract base reactants from input CSV
    base_reactant_mols = {}
    if input_csv_row is not None:
        # Read base reactants from input CSV columns
        if 'reactant_step1' in input_csv_row and pd.notna(input_csv_row['reactant_step1']):
            r1_smiles = str(input_csv_row['reactant_step1']).strip()
            if r1_smiles:
                r1_mol = Chem.MolFromSmiles(r1_smiles)
                if r1_mol is not None:
                    base_reactant_mols[1] = r1_mol
                    logger.info(f"Loaded base reactant for r1 from input CSV: {r1_smiles}")
                else:
                    logger.warning(f"Invalid SMILES for reactant_step1: {r1_smiles}")
        
        if 'reactant2_step1' in input_csv_row and pd.notna(input_csv_row['reactant2_step1']):
            r2_smiles = str(input_csv_row['reactant2_step1']).strip()
            if r2_smiles:
                r2_mol = Chem.MolFromSmiles(r2_smiles)
                if r2_mol is not None:
                    base_reactant_mols[2] = r2_mol
                    logger.info(f"Loaded base reactant for r2 from input CSV: {r2_smiles}")
                else:
                    logger.warning(f"Invalid SMILES for reactant2_step1: {r2_smiles}")
    
    if len(base_reactant_mols) == 0:
        logger.warning("No base reactants found in input CSV. Will attempt to extract from reagent files.")
    
    # Load reagents from files
    # Import here to avoid circular import
    from syndirella.sampling_methods.ts_rws.ts_main import _load_reagents_from_files
    logger.info(f"Loading reagents from {len(reagent_file_list)} file(s)")
    result = _load_reagents_from_files(reagent_file_list, reaction_name)
    
    if result is None:
        raise ValueError("Failed to load reagents from reagent_file_list")
    
    reagent_dataframes, _ = result  # base_reactant_mols already extracted from CSV
    
    if reagent_dataframes is None or len(reagent_dataframes) == 0:
        raise ValueError("Failed to load reagents from reagent_file_list")
    
    logger.info(f"Loaded reagent DataFrames for reactant indices: {sorted(reagent_dataframes.keys())}")
    for idx, df in reagent_dataframes.items():
        logger.info(f"  Reactant set r{idx}: {len(df)} reagents")
    
    # Generate route UUID
    route_uuid = str(uuid.uuid4())
    
    # Create output directory structure
    # Clear existing output directory to ensure clean run
    if os.path.exists(output_dir):
        logger.info(f"Clearing existing output directory: {output_dir}")
        try:
            # Remove all contents but keep the directory
            for item in os.listdir(output_dir):
                item_path = os.path.join(output_dir, item)
                if os.path.isdir(item_path):
                    shutil.rmtree(item_path)
                else:
                    os.remove(item_path)
            logger.info(f"Cleared {output_dir}")
        except Exception as e:
            logger.warning(f"Could not fully clear output directory {output_dir}: {e}")
            logger.warning("Continuing anyway - old files may remain")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Filter reagents early (boolean columns + atom_diff_min only)
    # This replicates SlipperSynthesizer filtering but without atom_diff_max
    filtered_reagent_lists = filter_reagents_for_ts(
        reagent_dataframes=reagent_dataframes,
        base_reactant_mols=base_reactant_mols,
        reaction_name=reaction_name,
        atom_diff_min=atom_diff_min,
        output_dir=output_dir
    )
    
    # Use filtered reagents for TS sampling
    reagent_lists = filtered_reagent_lists
    
    logger.info(f"Using {len(reagent_lists)} filtered reactant sets for TS sampling")
    for i, reagents in enumerate(reagent_lists):
        logger.info(f"  Reactant set {i+1}: {len(reagents)} reagents")
    
    # If max_total_placements is set, calculate num_iterations now that we know reagent counts
    if max_total_placements is not None:
        # Calculate warmup iterations
        total_warmup_iterations = sum(len(reagent_lists[i]) * num_warmup for i in range(len(reagent_lists)))
        
        # Calculate main iterations needed to reach max_total_placements
        num_iterations = max_total_placements - total_warmup_iterations
        
        if num_iterations < 0:
            logger.warning(f"max_total_placements ({max_total_placements}) is less than warmup iterations ({total_warmup_iterations})")
            logger.warning(f"Setting num_iterations to 0 (warmup will exceed target)")
            num_iterations = 0
        else:
            logger.info(f"Calculated iterations for max_total_placements={max_total_placements}:")
            logger.info(f"  Warmup iterations: {total_warmup_iterations}")
            logger.info(f"  Main iterations: {num_iterations}")
            logger.info(f"  Total: {total_warmup_iterations + num_iterations}")
    
    # Create minimal library (will be recreated per iteration with selected reagents)
    # For now, we'll pass the reagent_lists to run_ts_pipeline
    # and let it create libraries per iteration
    
    # Extract template name from input CSV for reference pose lookup
    template_name = None
    if input_csv_row is not None and 'template' in input_csv_row:
        template_name = input_csv_row['template']
        logger.info(f"Template name from input CSV: {template_name}")
    
    # Add template_name to evaluator_arg if evaluator is being used
    if evaluator_class_name and evaluator_arg is not None and template_name:
        evaluator_arg = evaluator_arg.copy()  # Don't modify original
        evaluator_arg['template_name'] = template_name
        logger.info(f"Added template_name '{template_name}' to evaluator_arg")
    
    # Run TS pipeline
    # Import here to avoid circular import
    from syndirella.sampling_methods.ts_rws.ts_main import run_ts_pipeline
    
    logger.info(f"Starting TS pipeline with {num_iterations} main iterations and {num_warmup} warmup trials per reagent")
    
    # Create a dummy library for the initial call
    # The actual library will be created per iteration in run_ts_pipeline
    dummy_library = create_minimal_library(
        reagent_lists=reagent_lists,
        reaction_smarts=reaction_smarts,
        scaffold_smiles=scaffold_smiles,
        output_dir=output_dir,
        route_uuid=route_uuid,
        atom_diff_min=atom_diff_min,
        atom_diff_max=atom_diff_max,
        reaction_name=reaction_name,
        base_reactant_mols=base_reactant_mols
    )
    
    # Get results filename from config and add timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Add timestamp to filenames (before extension)
    base_results_filename = ts_config.get('results_filename', 'ts_results.csv')
    base_log_filename = ts_config.get('log_filename', 'ts_logs.txt')
    
    # Split filename and extension, add timestamp
    if '.' in base_results_filename:
        results_name, results_ext = base_results_filename.rsplit('.', 1)
        results_filename = f"{results_name}_{timestamp}.{results_ext}"
    else:
        results_filename = f"{base_results_filename}_{timestamp}"
    
    if '.' in base_log_filename:
        log_name, log_ext = base_log_filename.rsplit('.', 1)
        log_filename = f"{log_name}_{timestamp}.{log_ext}"
    else:
        log_filename = f"{base_log_filename}_{timestamp}"
    
    logger.info(f"Using timestamped filenames: {results_filename}, {log_filename}")
    
    # Run TS pipeline
    # Pass filtered reagent lists to use instead of loading unfiltered ones
    # Results are saved incrementally during the run
    results_df = run_ts_pipeline(
        library=dummy_library,
        reaction_smarts=reaction_smarts,
        scaffold=scaffold_smiles,
        template_path=template_path,
        expand_isomers=expand_isomers,
        use_fragmenstein_interactions=use_fragmenstein_interactions,
        ts_config_dict=ts_config,
        hits_path=hits_path,
        hits_names=hits_names,
        output_dir=output_dir,
        route_uuid=route_uuid,
        atom_diff_min=atom_diff_min,
        atom_diff_max=atom_diff_max,
        num_iterations=num_iterations,
        num_warmup=num_warmup,
        scaffold_placements=None,
        score_metric='∆G_bound',  # Not used if evaluator provided
        score_function='min',  # Not used if evaluator provided
        evaluator_class_name=evaluator_class_name,
        evaluator_arg=evaluator_arg,
        reagent_file_list=reagent_file_list,
        reaction_name=reaction_name,
        base_reactant_mols=base_reactant_mols,
        ts_mode=ts_mode,  # Pass ts_mode to pipeline
        filtered_reagent_lists=reagent_lists,  # Pass filtered reagent lists
        results_filename=results_filename,  # Pass results filename for incremental saving
        max_reagents_per_set=max_reagents_per_set,  # Pass max reagents per set for test mode
        cleanup_old_poses=cleanup_old_poses,  # Enable pose cleanup
        max_poses_to_keep=max_poses_to_keep,  # Max poses to keep
        keep_recent_runs=keep_recent_runs,  # Number of recent runs to keep
        n_cores=n_cores,  # Number of cores for Fragmenstein parallelization
        evaluation_batch_size=evaluation_batch_size  # Batch size for pose evaluation
    )
    
    # Final save (results should already be saved incrementally, but ensure final state is saved)
    results_path = os.path.join(output_dir, results_filename)
    if not results_df.empty:
        results_df.to_csv(results_path, index=False)
        logger.info(f"Final results saved to {results_path} ({len(results_df)} rows)")
    else:
        logger.warning("No results to save")
    
    logger.info("=" * 60)
    logger.info("TS Sampling Complete")
    logger.info("=" * 60)

