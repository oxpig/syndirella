#!/usr/bin/env python3
"""
Minimal Library/Reaction construction for reactant-space sampling.

Builds the lightweight Library, Reaction and SMARTSHandler objects that the
Thompson-sampling engine in ts_main.py needs in order to enumerate and place
products without going through the full retrosynthesis pipeline.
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
        self.reaction_smirks_str[reaction_name] = reaction_smarts
        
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
