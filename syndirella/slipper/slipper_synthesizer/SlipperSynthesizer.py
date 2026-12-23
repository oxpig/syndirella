#!venv/bin/env python3
"""
slipper_synthesizer/CobblersWorkshop.py

This module contains the SlipperSynthesizer class.
"""
import json
import logging
import os
import time
from typing import (List, Dict, Tuple, Optional, Any)

import pandas as pd
from rdkit import DataStructs, Chem
from rdkit.Chem import rdFMCS
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

import syndirella.utils.fairy as fairy
from syndirella.utils.error import *
from syndirella.route.Library import Library
from syndirella.slipper.slipper_synthesizer.Labeler import Labeler


class SlipperSynthesizer:
    """
    This class is used to perform the whole process of finding products of the analogues of reactants.
    Since the final elaborated products are 'slippers' in this analogy, the SlipperSynthesizer
    is where these slippers are made.

    This is supposed to be instantiated for each step in the route.
    """

    def __init__(self,
                 library: Library,
                 output_dir: str,
                 atom_ids_expansion: dict = None,
                 additional_info: dict = None,
                 substructure_check_products: bool = False,
                 skip_filtering: bool = False,
                 skip_stereoisomer_enumeration: bool = False,
                 max_products: Optional[int] = 10000,
                 full_enum_reactant_chunk_size: Optional[int] = None,
                 write_final_csv: bool = True):
        self.route_uuid: str = library.route_uuid
        self.library = library
        self.output_dir = output_dir
        self.substructure_check_products = substructure_check_products
        self.analogues_dataframes_to_react: Dict[str, pd.DataFrame] = {}
        self.analogue_columns: List[str] = None
        self.products: pd.DataFrame = None
        self.reactant_combinations: pd.DataFrame = None
        self.final_products_pkl_path: str = None
        self.final_products_csv_path: str = None
        self.atom_ids_expansion: dict = atom_ids_expansion
        self.additional_info = additional_info
        self.current_step: int = library.current_step
        self.num_steps: int = library.num_steps
        self.logger = logging.getLogger(f"{__name__}")

        self.atom_diff_min: int = self.library.atom_diff_min
        self.atom_diff_max: int = self.library.atom_diff_max
        self.skip_filtering: bool = skip_filtering
        # For TS mode: only use first stereoisomer instead of enumerating all
        self.use_first_stereoisomer_only: bool = skip_filtering  # If skipping filtering, also use first stereoisomer only
        # Skip metadata addition in TS mode (not needed, saves computation)
        self.skip_metadata: bool = skip_filtering  # If skipping filtering (TS mode), also skip metadata
        # Skip stereoisomer enumeration - let Fragmenstein handle it
        self.skip_stereoisomer_enumeration: bool = skip_stereoisomer_enumeration
        # When None, do not cut reactants (full enumeration)
        self.max_products: Optional[int] = max_products
        self.full_enum_reactant_chunk_size: int = (
            full_enum_reactant_chunk_size if full_enum_reactant_chunk_size is not None else 100000
        )
        self.write_final_csv: bool = write_final_csv

        # variables for output
        self.num_unique_products: int = 0
        self.num_products_enumstereo: int = 0

    def get_products(self) -> pd.DataFrame:
        """
        This function is used to find the products of the analogues of reactants. It is the main function that is
        called.
        """
        # Check if products already exist
        if self.check_product_pkl_exists():
            self.load_products()
            return self.products
        # Filter analogues and cut if too many
        self.filter_analogues()
        if len(self.analogues_dataframes_to_react) == 1:
            self.products = self.get_products_from_single_reactant()
            return self.products
        # Avoid materializing full cartesian combinations in full-enumeration mode.
        if self.max_products is None:
            self.reactant_combinations = None
        else:
            # Get cartesian combination of all analogues
            self.reactant_combinations = self.combine_analogues()
        # Find products by applying reaction
        self.products: pd.DataFrame = self.find_products_from_reactants()
        return self.products

    def _products_pkl_path(self) -> Optional[str]:
        """
        Return path to an existing products pkl if any (tries .pkl.gz then .pkl).
        For final step, looks in output_dir and then output_dir/extra.
        For internal steps, looks only in output_dir/extra.
        """
        base_name = (f"{self.library.id}_{self.library.route_uuid}_{self.library.reaction.reaction_name}_products_"
                     f"{self.library.current_step}of{self.library.num_steps}")
        if self.library.num_steps != self.library.current_step:
            dirs_to_try = [os.path.join(self.output_dir, 'extra')]
        else:
            dirs_to_try = [self.output_dir, os.path.join(self.output_dir, 'extra')]
        for d in dirs_to_try:
            for ext in ('.pkl.gz', '.pkl'):
                path = os.path.join(d, base_name + ext)
                if os.path.exists(path):
                    return path
        return None

    def check_product_pkl_exists(self):
        """
        This function checks if the products pkl already exists and if so it loads it.
        """
        path = self._products_pkl_path()
        if path is not None:
            self.logger.info(f"Products already exist at {path}. Loading from file...")
            return True
        return False

    def load_products(self):
        """
        This function loads the products from the cached pkl file.
        """
        path = self._products_pkl_path()
        if path is None:
            raise FileNotFoundError("Products pkl not found; _products_pkl_path() returned None.")
        self.products = pd.read_pickle(path)
        # Check if any 'Unnamed' columns and remove them
        unnamed_columns = [col for col in self.products.columns if 'Unnamed' in col]
        if len(unnamed_columns) > 0:
            self.products.drop(unnamed_columns, axis=1, inplace=True)
        self.logger.info(f"Loaded {len(self.products)} products.")

    def filter_analogues(self):
        """
        This function is used to go through the analogue dataframes, passing them to filter_analogues_on_smarts and
        also ordering by metrics.

        Finally it filters the analogues by number, making sure there aren't too many for an obscene number of products.
        
        If skip_filtering is True, only copies the dataframes without filtering (reagents already filtered).
        """
        if self.skip_filtering:
            self.logger.info(
            "Sampling mode: keeping all reagents; the atom-difference window "
            "is not applied to reagents or to products."
        )
            for key, value in self.library.analogues_dataframes.items():
                reactant_prefix = key
                df: pd.DataFrame = value[0].copy()
                analogue_columns: Tuple[str, str] = value[1]
                self.analogue_columns = [column for column in analogue_columns]
                # Skip ordering if num_atom_diff already calculated (pre-ordered reagents)
                if f'{reactant_prefix}_num_atom_diff' not in df.columns:
                    # Still need to order analogues to calculate num_atom_diff for later use
                    df = self.order_analogues(df, reactant_prefix)
                else:
                    self.logger.debug(f"Skipping ordering for {reactant_prefix} - num_atom_diff already calculated")
                self.analogues_dataframes_to_react[key] = df
            # Skip filter_analogues_by_size since reagents are already filtered
            return
        
        # Normal filtering path
        for key, value in self.library.analogues_dataframes.items():
            reactant_prefix = key
            df: pd.DataFrame = value[0]
            analogue_columns: Tuple[str, str] = value[1]
            self.analogue_columns = [column for column in analogue_columns]
            df = self.filter_analogues_on_smarts(df, analogue_columns, reactant_prefix)
            df = self.order_analogues(df, reactant_prefix)
            self.analogues_dataframes_to_react[key] = df
        # Filters analogue df by size, shortens if necessary
        self.filter_analogues_by_size()

    def order_analogues(self, df: pd.DataFrame, reactant_prefix: str) -> pd.DataFrame:
        """
        This function is used to order the analogues dataframes by num atom diff to scaffold reactant of scaffold compound,
        number of reactant matches found, and lead time.
        """
        self.logger.info(f"Ordering analogues of {reactant_prefix} before finding products...")
        # Add num_atom_diff to scaffold reactant, which is the first reactant
        smarts_index: int = int(reactant_prefix[-1])
        # matched_smarts_index_to_reactant should always be available from the Reaction object
        # It's computed when Reaction is initialized or accessed via lazy loading
        base_reactant: Chem.Mol = self.library.reaction.matched_smarts_index_to_reactant[smarts_index][0]
        df.loc[:, f'{reactant_prefix}_num_atom_diff'] = (
            df[f"{reactant_prefix}_mol"].apply(lambda x: self.calc_num_atom_diff_absolute(base_reactant, x)))
        # get columns to sort by
        ordered_columns = [f'{reactant_prefix}_num_atom_diff', 'num_matches']
        matching_columns = []
        # Iterate over each substring in the order of preference
        for substring in ordered_columns:
            # Find and append columns that contain the current substring
            matching_columns.extend([col for col in df.columns if substring in col])
        # sort column order
        df = df.sort_values(by=matching_columns, ascending=[True, True])
        df.reset_index(drop=True, inplace=True)
        return df

    def filter_analogues_on_smarts(self, df: pd.DataFrame, analogue_columns: Tuple[str, str], reactant_prefix: str) \
            -> pd.DataFrame:
        """
        This function is used to filter the analogues of reactants dataframes to make sure each analogue contains the
        SMARTS pattern of the original reactant. If the SMARTS pattern of the other reactant is found as well, it is flagged.
        """
        self.logger.info('Filtering analogues of reactants on SMARTS...')
        orig_df = df.copy()
        # add flag to rows with both 'r1' and 'r2' true
        df.loc[df[analogue_columns[0]] & df[
            analogue_columns[1]], 'flag'] = 'selectivity_issue_contains_reaction_atoms_of_both_reactants'
        # only keep rows with original analogue_prefix true
        orig_r_column = [col for col in analogue_columns if reactant_prefix in col][0]
        df = df[df[orig_r_column]]
        df.reset_index(drop=True, inplace=True)
        num_filtered = len(orig_df) - len(df)
        percent_diff = round((num_filtered / len(orig_df)) * 100, 2)
        self.logger.info(f'Filtered {num_filtered} rows ({percent_diff}%) from {reactant_prefix} dataframe.')
        if len(df) == 0:
            self.logger.critical(f"All reactants were filtered for {reactant_prefix}. No products will be found.")
            raise NoReactants(message=f"All reactants were filtered for {reactant_prefix}. No products will be found.",
                              route_uuid=self.route_uuid,
                              mol=self.library.reaction.scaffold)
        return df

    def filter_analogues_by_size(self):
        """
        This function is used to filter the analogues dataframes by length. Need to make sure the final combination 
        is less than 10,000.

        If longer than 10,000, will just take the head with length of the square root of 10,000 (100).
        """
        # before anything cut analogues based on min and max num_atom_diff values
        for key, df in self.analogues_dataframes_to_react.items():
            self.logger.info(f'{key}: Filtering reactants for by number of atoms difference to original reactant.'
                             f' Keeping only those with {self.atom_diff_min} <= num_atom_diff <= {self.atom_diff_max}.')
            new_df = df[(df[f'{key}_num_atom_diff'] >= self.atom_diff_min) &
                        (df[f'{key}_num_atom_diff'] <= self.atom_diff_max)]
            self.analogues_dataframes_to_react[key] = new_df
            percent = round(((len(new_df) / len(df)) * 100), 2)
            self.logger.info(f'Kept {len(new_df)} ({percent}%) valid products out of {len(df)} '
                             f'reactants.')
        if self.max_products is None:
            self.logger.info("max_products is None; skipping reactant cutting (full enumeration).")
            return
        if len(self.analogues_dataframes_to_react) < 2:
            if len(list(self.analogues_dataframes_to_react.values())[0]) > self.max_products:
                self.logger.info(f"Too many analogues for {list(self.analogues_dataframes_to_react.keys())[0]}.")
                self.analogues_dataframes_to_react[list(self.analogues_dataframes_to_react.keys())[0]] = (
                    self.analogues_dataframes_to_react[list(self.analogues_dataframes_to_react.keys())[0]].head(self.max_products))
            return
        max_allowed_size = self.max_products
        lengths: List[int] = [len(df) for df in self.analogues_dataframes_to_react.values()]
        product_of_lengths = lengths[0] * lengths[1]
        if product_of_lengths <= max_allowed_size:
            return  # No need to filter
        max_length_each = int(max_allowed_size ** 0.5)  # Taking the square root will give an approximation
        if lengths[0] > max_length_each and lengths[1] <= max_length_each:
            # Cut the first dataframe
            analogue_prefix = list(self.analogues_dataframes_to_react.keys())[0]
            self.logger.info(f"Too many analogues for {analogue_prefix}.")
            analogue_df = self.analogues_dataframes_to_react[analogue_prefix]
            shortened_analogue_df = self.cut_analogues(analogue_df, max_length_each, analogue_prefix)
            self.analogues_dataframes_to_react[analogue_prefix] = shortened_analogue_df
        elif lengths[1] > max_length_each and lengths[0] <= max_length_each:
            # Cut the second dataframe
            analogue_prefix = list(self.analogues_dataframes_to_react.keys())[1]
            self.logger.info(f"Too many analogues for {analogue_prefix}.")
            analogue_df = self.analogues_dataframes_to_react[analogue_prefix]
            shortened_analogue_df = self.cut_analogues(analogue_df, max_length_each, analogue_prefix)
            self.analogues_dataframes_to_react[analogue_prefix] = shortened_analogue_df
        else:
            # Cut both dataframes to max_length_each
            self.logger.info(f"Too many analogues for both reactants.")
            for key in self.analogues_dataframes_to_react.keys():
                self.analogues_dataframes_to_react[key] = self.cut_analogues(
                    self.analogues_dataframes_to_react[key],
                    max_length_each, key)

    def cut_analogues(self, df: pd.DataFrame, max_length_each: int, analogue_prefix: int) -> pd.DataFrame:
        """
        This function is used to cut the analogues dataframes to max_length_each by just taking the head.
        """
        self.logger.info(f"Cutting {len(df) - max_length_each} analogues from "
                         f"{analogue_prefix} dataframe.")
        return df.head(max_length_each)

    def cluster_analogues(self, df: pd.DataFrame, max_length_each: int, analogue_prefix: int) -> pd.DataFrame:
        """
        This function is used to cluster the analogues dataframes to max_length_each by k-means clustering.
        The number of clusters is the number max length each. Might be too much...
        """
        self.logger.info(f"K-means clustering and sampling {len(df) - max_length_each} analogues from "
                         f"r{analogue_prefix} dataframe.")
        # cluster
        df = self.cluster_analogues_on_fingerprint(df)
        # sample
        df = self.sample_analogues(df, max_length_each)
        return df

    # Combine 'flag' columns
    def combine_flags(self, row) -> Tuple[str] | None:
        flags = []
        if pd.notna(row['flag_x']):
            flags.append(row['flag_x'])
        if pd.notna(row['flag_y']):
            flags.append(row['flag_y'])
        flags = tuple(flags)  # make sure it's hashable
        return flags if flags else None

    def combine_analogues(self):
        """
        This function is used to combine the analogues of reactants into 1 dataframe that the products are found from.
        """
        if len(self.analogues_dataframes_to_react) < 2:
            return list(self.analogues_dataframes_to_react.values())[0]
        # Get all the analogues dataframes
        r1 = self.analogues_dataframes_to_react['r1'].copy()
        r2 = self.analogues_dataframes_to_react['r2'].copy()
        combinations = pd.MultiIndex.from_product([r1.index, r2.index], names=['r1', 'r2']).to_frame(index=False)
        # before merging drop analogue_columns
        r1.drop(self.analogue_columns, axis=1, inplace=True, errors='ignore')
        r2.drop(self.analogue_columns, axis=1, inplace=True, errors='ignore')
        # merge indicies with original dataframes
        combinations = combinations.merge(r1, left_on='r1', right_index=True)
        combinations = combinations.merge(r2, left_on='r2', right_index=True)
        # drop extra columns
        combinations.drop(['r1', 'r2'], axis=1, inplace=True)
        combinations.reset_index(drop=True, inplace=True)
        # add flag (if it exists in either dataframe)
        if 'flag' in r1.columns and 'flag' in r2.columns:
            combinations['flag']: Tuple[str] | None = combinations.apply(self.combine_flags, axis=1)
        elif 'flag' in r1.columns:
            combinations['flag'] = combinations['flag_x']
        elif 'flag' in r2.columns:
            combinations['flag'] = combinations['flag_y']
        else:
            # No flag column in either dataframe (e.g., when skip_filtering=True in TS mode)
            combinations['flag'] = None
        # Drop intermediate 'flag_x' and 'flag_y' columns if they exist
        combinations.drop(['flag_x', 'flag_y'], axis=1, inplace=True, errors='ignore')
        # make sure there are no repeats
        combinations.drop_duplicates(inplace=True)
        return combinations

    def _get_full_enum_r1_r2_and_tiles(
        self,
    ) -> Optional[Tuple[pd.DataFrame, pd.DataFrame, int, List[Tuple[int, int]]]]:
        """
        Build r1/r2 (with analogue columns dropped) and the tile order for full-enumeration.
        Returns (r1, r2, tile_size, tiles_sorted) or None if not two reactants.
        """
        if len(self.analogues_dataframes_to_react) < 2:
            return None
        r1 = self.analogues_dataframes_to_react['r1'].copy()
        r2 = self.analogues_dataframes_to_react['r2'].copy()
        r1.drop(self.analogue_columns, axis=1, inplace=True, errors='ignore')
        r2.drop(self.analogue_columns, axis=1, inplace=True, errors='ignore')
        tile_size = max(1, int(self.full_enum_reactant_chunk_size))
        n_r1 = len(r1)
        n_r2 = len(r2)
        n_i = (n_r1 + tile_size - 1) // tile_size
        n_j = (n_r2 + tile_size - 1) // tile_size
        tiles = [(i, j) for i in range(n_i) for j in range(n_j)]
        tiles.sort(key=lambda ij: (ij[0] + ij[1], ij[0]))
        return (r1, r2, tile_size, tiles)

    def _write_full_enum_reactant_order_json(
        self,
        r1: pd.DataFrame,
        r2: pd.DataFrame,
        tile_size: int,
        tiles: List[Tuple[int, int]],
    ) -> None:
        """Write full_enum_reactant_order.json with the absolute order used for full enumeration.
        This file is for audit/interpretation and mapping placement chunks back to (r1, r2) tiles.
        Resume is not driven by this JSON: product generation is skipped when the final products
        PKL already exists; placement resume uses existing placements_chunk_*.pkl.gz to skip
        already-placed chunks. Re-running with the same r1/r2 inputs reproduces the same order.
        """
        def _row_order(df: pd.DataFrame) -> List[Dict[str, Any]]:
            out: List[Dict[str, Any]] = []
            smiles_col = next((c for c in df.columns if 'smiles' in c.lower()), None)
            for idx in df.index:
                row: Dict[str, Any] = {"index": int(idx)}
                if smiles_col is not None and smiles_col in df.columns:
                    val = df.loc[idx, smiles_col]
                    row["smiles"] = val if pd.isna(val) else str(val)
                out.append(row)
            return out

        order = {
            "tile_size": tile_size,
            "r1_count": len(r1),
            "r2_count": len(r2),
            "r1_order": _row_order(r1),
            "r2_order": _row_order(r2),
            "tile_order": [[int(i), int(j)] for i, j in tiles],
        }
        base_name = (
            f"{self.library.id}_{self.library.route_uuid}_{self.library.reaction.reaction_name}"
        )
        path = os.path.join(self.output_dir, f"{base_name}_full_enum_reactant_order.json")
        os.makedirs(self.output_dir, exist_ok=True)
        with open(path, "w") as f:
            json.dump(order, f, indent=2)
        self.logger.info(f"[full-enumeration] Wrote reactant order to {path}")

    def _iter_reactant_combinations(
        self,
        r1: Optional[pd.DataFrame] = None,
        r2: Optional[pd.DataFrame] = None,
        tile_size: Optional[int] = None,
        tiles: Optional[List[Tuple[int, int]]] = None,
    ):
        """
        Yield reactant combinations in tiles (tile_size x tile_size) to avoid materializing
        full cartesian products in memory. Tiles are emitted in diagonal order (i+j, then i)
        so that if the job stops after N chunks, both r1 and r2 are covered more equally
        instead of exhausting one reactant first.
        """
        if len(self.analogues_dataframes_to_react) < 2:
            yield list(self.analogues_dataframes_to_react.values())[0]
            return
        if r1 is None or r2 is None or tile_size is None or tiles is None:
            info = self._get_full_enum_r1_r2_and_tiles()
            if info is None:
                return
            r1, r2, tile_size, tiles = info
        for i, j in tiles:
            r1_chunk = r1.iloc[i * tile_size:(i + 1) * tile_size]
            r2_chunk = r2.iloc[j * tile_size:(j + 1) * tile_size]
            combinations = pd.MultiIndex.from_product([r1_chunk.index, r2_chunk.index], names=['r1', 'r2']).to_frame(index=False)
            combinations = combinations.merge(r1_chunk, left_on='r1', right_index=True)
            combinations = combinations.merge(r2_chunk, left_on='r2', right_index=True)
            combinations.drop(['r1', 'r2'], axis=1, inplace=True)
            combinations.reset_index(drop=True, inplace=True)
            if 'flag' in r1_chunk.columns and 'flag' in r2_chunk.columns:
                pairs = zip(combinations['flag_x'].tolist(), combinations['flag_y'].tolist())
                combinations['flag'] = [
                    tuple(v for v in (fx, fy) if pd.notna(v)) or None
                    for fx, fy in pairs
                ]
            elif 'flag' in r1_chunk.columns:
                combinations['flag'] = combinations['flag_x']
            elif 'flag' in r2_chunk.columns:
                combinations['flag'] = combinations['flag_y']
            else:
                combinations['flag'] = None
            combinations.drop(['flag_x', 'flag_y'], axis=1, inplace=True, errors='ignore')
            combinations.drop_duplicates(inplace=True)
            yield combinations

    def find_products_from_reactants(self) -> pd.DataFrame:
        """
        This function is used to find the products of the reactant combinations.
        """
        # Full-enumeration path: process reactant combinations in batches
        if self.max_products is None and len(self.analogues_dataframes_to_react) >= 2:
            info = self._get_full_enum_r1_r2_and_tiles()
            if info is not None:
                r1, r2, tile_size, tiles = info
                self._write_full_enum_reactant_order_json(r1, r2, tile_size, tiles)
                comb_iter = self._iter_reactant_combinations(r1=r1, r2=r2, tile_size=tile_size, tiles=tiles)
            else:
                comb_iter = self._iter_reactant_combinations()
            batch_products: List[pd.DataFrame] = []
            start_time = time.time()
            for batch_i, combinations in enumerate(comb_iter, start=1):
                self.logger.info(
                    f"[full-enumeration] Processing reactant batch {batch_i} with {len(combinations)} combinations"
                )
                products_i: pd.DataFrame = combinations.apply(self.apply_reaction, axis=1)
                try:
                    products_i = products_i.explode('combined').reset_index(drop=True)
                    new_columns = pd.DataFrame(products_i['combined'].tolist(), columns=['smiles', 'num_atom_diff'],
                                               index=products_i.index)
                    products_i[['smiles', 'num_atom_diff']] = new_columns
                    products_i.drop('combined', axis=1, inplace=True)
                except ValueError as e:
                    self.logger.critical(e.args[0])
                    raise ProductFormationError(message=e.args[0],
                                                mol=self.library.reaction.scaffold,
                                                route_uuid=self.route_uuid)
                products_i = self.filter_products(products_i)
                batch_products.append(products_i)
            products = pd.concat(batch_products, ignore_index=True) if batch_products else pd.DataFrame()
            if 'combined' in products.columns:
                products = products.drop(columns=['combined'])
            products = products.drop_duplicates(ignore_index=True)
            self.logger.info(
                f"[full-enumeration] Batched product generation completed in "
                f"{time.time() - start_time:.1f}s with {len(products)} unique products"
            )
        else:
            # Apply reaction to reactant combinations
            products: pd.DataFrame = self.reactant_combinations.apply(self.apply_reaction, axis=1)
            try:
                products = products.explode('combined').reset_index(drop=True)  # multiple products from one combination
                new_columns = pd.DataFrame(products['combined'].tolist(), columns=['smiles', 'num_atom_diff'],
                                           index=products.index)
                products[['smiles', 'num_atom_diff']] = new_columns
                products.drop('combined', axis=1, inplace=True)
            except ValueError as e:
                self.logger.critical(e.args[0])
                raise ProductFormationError(message=e.args[0],
                                            mol=self.library.reaction.scaffold,
                                            route_uuid=self.route_uuid)
        # Filter products
        products = self.filter_products(products)
        # Add metadata
        products = self.add_metadata(products)
        # Enumerate stereoisomers.
        all_products = self.enumerate_stereoisomers(products)
        if self.num_steps == self.current_step:
            self.logger.info(f"Found {len(set(list(all_products['name'])))} unique products.")
        return all_products

    def get_products_from_single_reactant(self) -> pd.DataFrame:
        """
        This function gets the products from a single reactant (like deprotections).
        """
        reactant = list(self.analogues_dataframes_to_react.values())[0]
        products: pd.DataFrame = reactant.apply(self.apply_reaction_single, axis=1)
        try:
            products = products.explode('combined').reset_index(drop=True)
            # Attempt to split the 'combined' column
            new_columns = pd.DataFrame(products['combined'].tolist(), columns=['smiles', 'num_atom_diff'],
                                       index=products.index)
            products[['smiles', 'num_atom_diff']] = new_columns
            products.drop('combined', axis=1, inplace=True)
        except ValueError as e:
            self.logger.critical(e.args[0])
            raise ProductFormationError(message=e.args[0],
                                        mol=self.library.reaction.scaffold,
                                        route_uuid=self.route_uuid)
        # Filter products
        products = self.filter_products(products)
        # Add metadata (skip in TS mode)
        if not self.skip_metadata:
            products = self.add_metadata(products)
        else:
            # Still need 'name' column for TS mode - create simple names
            if 'name' not in products.columns:
                products['name'] = products.apply(
                    lambda row: f"{row.get('smiles', 'unknown')[:20]}", axis=1
                )
        # Enumerate stereoisomers.
        all_products = self.enumerate_stereoisomers(products)
        self.logger.info(f"Found {len(set(list(all_products['name'])))} unique products.")
        return all_products

    def _should_calc_difference(self) -> bool:
        """Only calculate atom difference on the final route step."""
        return self.library.current_step == self.library.num_steps

    def _flags_to_list(self, flag_value) -> List[str]:
        """Normalize stored flag representations into a mutable list."""
        if isinstance(flag_value, list):
            return list(flag_value)
        if isinstance(flag_value, tuple):
            return list(flag_value)
        if isinstance(flag_value, str):
            return [flag_value]
        if pd.isna(flag_value):
            return []
        return []

    def _collect_unique_sanitized_products(self,
                                           products,
                                           calc_difference: bool) -> List[Tuple[str, int | None]]:
        """Flatten RDKit reaction outcomes and keep unique, sanitizable products."""
        unique_products: List[Tuple[str, int | None]] = []
        seen_smiles = set()
        base = self.library.reaction.scaffold
        for product_set in products:
            for product in product_set:
                if not self.can_be_sanitized(product):
                    continue

                if self.substructure_check_products and not product.HasSubstructMatch(
                        self.library.reaction.scaffold, useChirality=False
                ):
                    continue

                product_smiles = Chem.MolToSmiles(product, isomericSmiles=False)
                if product_smiles in seen_smiles: # only keep unique products based on SMILES (fast)
                    continue
                seen_smiles.add(product_smiles)
                if calc_difference:
                    num_atom_diff = self.calc_num_atom_diff_absolute(base, product)
                else:
                    num_atom_diff = None
                unique_products.append((product_smiles, num_atom_diff))
        return unique_products

    def _set_reaction_outputs(self, row, products, flags: List[str], calc_difference: bool) -> pd.Series:
        if len(products) == 0:
            self.logger.info("No products found.")
            row['flag'] = flags if flags else None
            row['combined'] = [(None, None)]
            return row

        unique_products = self._collect_unique_sanitized_products(products, calc_difference)
        if len(unique_products) > 1 and 'one_of_multiple_products' not in flags:
            flags.append('one_of_multiple_products')

        row['flag'] = flags if flags else None
        row['combined'] = unique_products if unique_products else [(None, None)]
        return row

    def apply_reaction_single(self, row) -> pd.Series:
        """
        For mono-molecular reactions:
        This function applies the original reaction to each row of the reactant combinations dataframe. Can return
        multiple products.
        """
        calc_difference = self._should_calc_difference()
        reaction: Chem.rdChemReactions = self.library.reaction.reaction_pattern
        r1: str = row['r1_mol']
        products = reaction.RunReactants((r1,))
        flags = self._flags_to_list(row.get('flag'))
        return self._set_reaction_outputs(row, products, flags, calc_difference)

    def apply_reaction(self, row) -> pd.Series:
        """
        For bimolecular reactions:
        This function applies the original reaction to each row of the reactant combinations dataframe. Checks to return
        only products that are sanitized.
        """
        calc_difference = self._should_calc_difference()
        reaction: Chem.rdChemReactions = self.library.reaction.reaction_pattern
        r1: str = row['r1_mol']
        r2: str = row['r2_mol']
        flags = self._flags_to_list(row.get('flag'))
        products = reaction.RunReactants((r1, r2))
        return self._set_reaction_outputs(row, products, flags, calc_difference)

    def can_be_sanitized(self, mol: Chem.Mol) -> bool:
        if type(mol) != Chem.Mol:
            self.logger.error(f"Expected a Chem.Mol object, got {type(mol)}.")  # Make sure it's a Chem.Mol object
        try:
            Chem.SanitizeMol(mol)
            return True
        except:
            return False

    def calc_num_atom_diff_mcs(self, base: Chem.Mol, product: Chem.Mol) -> int:
        """
        This function is used to calculate the number of atoms added to scaffold
        by finding the maximum common substructure (MCS) and then finding the difference in length.
        """
        mcs = rdFMCS.FindMCS([base, product])
        mcs_mol = Chem.MolFromSmarts(mcs.smartsString)
        mcs_atoms = mcs_mol.GetNumAtoms()
        new_mol_atoms = product.GetNumAtoms()
        difference = new_mol_atoms - mcs_atoms
        return difference

    def calc_num_atom_diff_absolute(self, base: Chem.Mol, product: Chem.Mol) -> int:
        """
        This function calculates the absolute number of atoms difference between the scaffold and scaffold.
        """
        difference = product.GetNumAtoms() - base.GetNumAtoms()
        return difference

    def filter_products(self, products: pd.DataFrame) -> pd.DataFrame:
        """
        This function is used to filter the products dataframe to remove any rows with None values. Also
        removes duplicates.
        """
        products.dropna(subset=['smiles'], inplace=True, axis=0, how='any')
        # Convert 'flag' column to tuple ot be hashable (if it exists)
        if 'flag' in products.columns:
            products['flag'] = products['flag'].apply(lambda x: tuple(x) if isinstance(x, list) else x)
        else:
            # Add 'flag' column if it doesn't exist (e.g., when skip_filtering=True in TS mode)
            products['flag'] = None
        filt_products = products.drop_duplicates(ignore_index=True)
        if self.library.current_step == self.library.num_steps:  # only filter if final step
            if self.skip_filtering:
                # Sampling mode: the atom-difference window is NOT applied at all.
                # The window exists to keep hand-run elaborations growing outward
                # from the scaffold. A sampler exploring reactant space must not
                # have its budget spent on products the window would discard:
                # note num_atom_diff is signed (product - scaffold), so the
                # default atom_diff_min of 0 used to cut every product smaller
                # than the scaffold. In one run that was 174 of 200 picks.
                _would_cut = int(
                    (
                        (filt_products['num_atom_diff'] < self.atom_diff_min)
                        | (filt_products['num_atom_diff'] > self.atom_diff_max)
                    ).sum()
                ) if 'num_atom_diff' in filt_products.columns else 0
                self.logger.info(
                    'Sampling mode: keeping all %d product(s) regardless of atom '
                    'difference to scaffold (--atom_diff_min/--atom_diff_max are '
                    'not applied; %d would have been cut).',
                    len(filt_products), _would_cut,
                )
            else:
                # Normal mode: filter by both min and max
                self.logger.info(f'Cutting products with number of atoms difference greater than {self.atom_diff_max} and '
                                 f'below {self.atom_diff_min} to scaffold.')
                filt_products = filt_products[(filt_products['num_atom_diff'] >= self.atom_diff_min) &
                                              (filt_products['num_atom_diff'] <= self.atom_diff_max)]
                self._print_diff(orig_df=products, input_df=filt_products, verb='Kept')
            # reorder by num_atom_diff if calculated
            if 'num_atom_diff' in filt_products.columns:
                filt_products.sort_values(by=['num_atom_diff'], inplace=True)
        if len(filt_products) == 0:
            self.logger.critical("No products found.")
            raise ProductFormationError(message=f"All products filtered for step {self.library.current_step}.",
                                        route_uuid=self.route_uuid,
                                        mol=self.library.reaction.scaffold)
        filt_products.reset_index(drop=True, inplace=True)
        return filt_products

    def _print_diff(self,
                    orig_df: pd.DataFrame,
                    input_df: pd.DataFrame,
                    verb: str = None):
        """
        This function is used to print the difference between the original number of analogues and the number of
        valid analogues.
        """
        if len(orig_df) == 0:
            if len(input_df) > 0:
                self.logger.warning(f"Original dataframe is empty but input has {len(input_df)} rows.")
            else:
                self.logger.info(f'{verb} 0 valid products (original was also empty).')
            return
        
        if len(input_df) > len(orig_df):
            self.logger.error("Problem with finding unique analogues. There are more than were in the original list of "
                              "analogues.")
        percent = round(((len(input_df) / len(orig_df)) * 100), 2)
        self.logger.info(f'{verb} {len(input_df)} ({percent}%) valid products out of {len(orig_df)} '
                         f'products.')

    def calculate_fingerprints(self, products):
        """Calculate morgan fingerprints for each molecule."""
        products['mol'] = products['smiles'].apply(lambda x: Chem.MolFromSmiles(x) if pd.notnull(x) else None)
        products['fp'] = products['mol'].apply(
            lambda x: fairy.get_morgan_fingerprint(x) if x is not None else None)
        return products

    def find_similarity_groups(self, products: pd.DataFrame) -> (pd.DataFrame, int):
        """
        This is an intensive function to find all the similarity groups of the products. Could definitely be optimized.
        """
        if 'group_id' not in products.columns:
            products['group_id'] = -1  # Initialize all to -1 to indicate no group yet
        fps = products['fp'].tolist()
        n = len(fps)
        # Calculate the fingerprint for the library's reaction scaffold
        product_fp = fairy.get_morgan_fingerprint(self.library.reaction.scaffold)
        groups = {}
        existing_group_ids = set(products['group_id'])
        group_id = max(existing_group_ids) + 1 if existing_group_ids else 0
        base_group_id = -1  # Initialize with a value to indicate not found
        for i in range(n):
            if fps[i] is None:
                continue
            # Check similarity with the reaction scaffold
            similarity_to_product = DataStructs.FingerprintSimilarity(fps[i], product_fp)
            if similarity_to_product == 1:
                # This is a match; assign it to a group with the reaction scaffold
                if base_group_id == -1:  # If not already assigned
                    while group_id in existing_group_ids:
                        group_id += 1
                    base_group_id = group_id
                    existing_group_ids.add(group_id)
                    group_id += 1
                groups[i] = base_group_id
            for j in range(i + 1, n):
                if fps[j] is None:
                    continue
                similarity = DataStructs.FingerprintSimilarity(fps[i], fps[j])
                if similarity == 1:
                    if i not in groups and j not in groups:
                        while group_id in existing_group_ids:
                            group_id += 1
                        groups[i] = groups[j] = group_id
                        existing_group_ids.add(group_id)
                        group_id += 1
                    elif i in groups and j not in groups:
                        groups[j] = groups[i]
                    elif i not in groups and j in groups:
                        groups[i] = groups[j]
        # Assign group IDs to products based on similarity groups
        for idx, group_id in groups.items():
            products.at[idx, 'group_id'] = group_id
        # For rows without a group, assign a new unique group ID
        ungrouped_indices = products[products['group_id'] == -1].index
        for idx in ungrouped_indices:
            while group_id in existing_group_ids:
                group_id += 1
            products.at[idx, 'group_id'] = group_id
            existing_group_ids.add(group_id)
            group_id += 1
        return products, base_group_id

    def assign_names_based_on_groups(self, products: pd.DataFrame, library_id: str, base_group_id: int) -> pd.DataFrame:
        """Assign names to products based on their group ID, ensuring duplicates have the same name."""
        base_name = f"{library_id}-{self.route_uuid}-scaffold"
        unique_groups = products['group_id'].unique()
        # Assign names based on group ID
        for group in unique_groups:
            if group == -1:  # Handle molecules without a group
                continue
            if group == base_group_id:
                products.loc[products['group_id'] == group, 'name'] = base_name
                continue
            group_members = products[products['group_id'] == group]
            if not group_members.empty:
                first_name = group_members.iloc[0]['name'] \
                    if pd.notnull(group_members.iloc[0]['name']) \
                    else f"{library_id}-{self.route_uuid}-{int(group)}"
                products.loc[products['group_id'] == group, 'name'] = first_name
        return products

    def add_metadata(self, products: pd.DataFrame) -> pd.DataFrame:
        self.logger.info('Adding metadata to products...')
        start_time = time.time()
        # Full enumeration fast path: deterministic O(n) naming by InChIKey
        if self.max_products is None:
            scaffold_key = fairy.generate_inchi_ID(mol=self.library.reaction.scaffold, isomeric=False)
            names: List[str] = []
            for idx, smiles in enumerate(products['smiles'].tolist()):
                mol = Chem.MolFromSmiles(smiles) if pd.notnull(smiles) else None
                inchi_key = fairy.generate_inchi_ID(mol=mol, isomeric=False) if mol is not None else None
                if isinstance(inchi_key, MolError) or not inchi_key:
                    inchi_key = f"INVALID-{idx}"
                if inchi_key == scaffold_key:
                    names.append(f"{self.library.id}-{self.route_uuid}-scaffold")
                else:
                    names.append(f"{self.library.id}-{self.route_uuid}-{inchi_key}")
            products['name'] = names
            self.logger.info(
                f"[full-enumeration] Metadata naming completed in {time.time() - start_time:.1f}s "
                f"for {len(products)} products using O(n) InChIKey identity."
            )
        else:
            # non-full-enum path retains historical similarity grouping behavior
            products['name'] = None  # Add a name column
            products = self.calculate_fingerprints(products)
            products, base_group_id = self.find_similarity_groups(products)
            products = self.assign_names_based_on_groups(products, self.library.id, base_group_id)
            products.drop(['mol', 'fp', 'group_id'], axis=1, inplace=True)
        # Add other metadata
        products['reaction'] = self.library.reaction.reaction_name
        products['step'] = self.library.current_step
        products['total_steps'] = self.library.num_steps
        products['scaffold'] = f"{self.library.id}-scaffold"
        products['route_uuid'] = self.route_uuid
        products['single_reactant_elab'] = True if self.library.elab_single_reactant_int is not None else False
        # Add additional info
        if self.additional_info:
            for key, value in self.additional_info.items():
                products[key] = value
        return products

    def enumerate_stereoisomers(self, products: pd.DataFrame) -> pd.DataFrame:
        """
        This function is used to enumerate the stereoisomers of the products.
        If use_first_stereoisomer_only is True, only the first stereoisomer is used (for TS mode).
        If skip_stereoisomer_enumeration is True, skip enumeration entirely (let Fragmenstein handle it).
        """
        # First check if internal step, if yes, don't enumerate stereoisomers
        if self.library.num_steps != self.library.current_step:
            return products
        
        # Skip stereoisomer enumeration - let Fragmenstein handle it via expand_isomers
        if self.skip_stereoisomer_enumeration:
            self.logger.info("Skipping stereoisomer enumeration - Fragmenstein will handle it via expand_isomers")
            self.num_unique_products = len(set(list(products['name'])))  # unique products before stereoisomer enumeration
            self.num_products_enumstereo = self.num_unique_products  # same as unique since no enumeration
            # Add 'stereoisomer' column if missing
            if 'stereoisomer' not in products.columns:
                products['stereoisomer'] = None
            return products
        
        if self.use_first_stereoisomer_only:
            self.logger.info("TS mode: Using first stereoisomer only (no enumeration)...")
            self.num_unique_products = len(set(list(products['name'])))  # unique products before stereoisomer enumeration
            new_rows = []
            for index, row in products.iterrows():
                try:
                    stereoisomers = self.find_stereoisomers(row['smiles'])
                    if len(stereoisomers) > 0:
                        # Only use the first stereoisomer
                        iso = stereoisomers[0]
                        new_row = row.copy()
                        new_row['smiles'] = iso
                        new_row['name'] = f"{row['name']}-A"  # Append A to indicate first stereoisomer
                        new_row['stereoisomer'] = 'A'
                        new_rows.append(new_row)
                    else:
                        # Fallback: use original SMILES if no stereoisomers found
                        new_row = row.copy()
                        new_row['stereoisomer'] = 'A'
                        new_rows.append(new_row)
                except:
                    self.logger.warning(f"Could not find stereoisomers for {row['smiles']}. Using original SMILES.")
                    new_row = row.copy()
                    new_row['stereoisomer'] = 'A'
                    new_rows.append(new_row)
            new_df = pd.DataFrame(new_rows)
            # remove NaNs
            new_df = new_df.dropna(subset=['smiles'])
            new_df.reset_index(drop=True, inplace=True)
            self.num_products_enumstereo = len(
                set(list(new_df['name'])))  # number of products (same as unique since only first stereoisomer)
            return new_df
        
        # Normal enumeration path (enumerate all stereoisomers)
        self.logger.info("Enumerating stereoisomers since this is the final step...")
        self.num_unique_products = len(set(list(products['name'])))  # unique products before stereoisomer enumeration
        new_rows = []
        for index, row in products.iterrows():
            try:
                stereoisomers = self.find_stereoisomers(row['smiles'])
                for i, iso in enumerate(stereoisomers):
                    new_row = row.copy()
                    new_row['smiles'] = iso
                    new_row['name'] = f"{row['name']}-{chr(65 + i)}"  # Appending A, B, C, etc., to the name
                    new_row['stereoisomer'] = chr(65 + i)
                    new_rows.append(new_row)
            except:
                self.logger.critical(f"Could not enumerate stereoisomers for {row['smiles']}.")
                raise ProductFormationError(message=f"Could not enumerate stereoisomers for {row['smiles']}.",
                                            mol=self.library.reaction.scaffold,
                                            route_uuid=self.route_uuid)
        new_df = pd.DataFrame(new_rows)
        # remove NaNs
        new_df = new_df.dropna(subset=['smiles'])
        new_df.reset_index(drop=True, inplace=True)
        self.num_products_enumstereo = len(
            set(list(new_df['name'])))  # number of products after stereoisomer enumeration
        return new_df

    def find_stereoisomers(self, smiles: str) -> List[Chem.Mol]:
        # This function should return a list of stereoisomers for the given SMILES string.
        mol = Chem.MolFromSmiles(smiles)
        # Generate all stereoisomers
        try:
            opts = StereoEnumerationOptions(unique=True)
            isomers = list(EnumerateStereoisomers(mol, options=opts))
            isomer_list = [Chem.MolToSmiles(isomer, isomericSmiles=True) for isomer in isomers]
        except RuntimeError:
            self.logger.warning(f"Could not enumerate stereoisomers for {smiles}. Keeping original SMILES.")
            isomer_list = [smiles]
        return isomer_list

    def save_products(self):
        """
        This function is used to save the products dataframe as a .pkl file.
        """
        pkl_name = (f"{self.library.id}_{self.library.route_uuid}_{self.library.reaction.reaction_name}_products_"
                    f"{self.library.current_step}of{self.library.num_steps}.pkl.gz")
        csv_name = (f"{self.library.id}_{self.library.route_uuid}_{self.library.reaction.reaction_name}_products_"
                    f"{self.library.current_step}of{self.library.num_steps}.csv")
        if self.library.num_steps != self.library.current_step:
            self.logger.info(
                "Since these products are not the final products they will be saved in the /extra folder. \n")
            self.logger.info(f"Saving products to {self.output_dir}/extra/{pkl_name} \n")
            os.makedirs(f"{self.output_dir}/extra/", exist_ok=True)
            self.products.to_pickle(f"{self.output_dir}/extra/{pkl_name}")
        else:
            self.final_products_pkl_path: str = f"{self.output_dir}/{pkl_name}"
            self.final_products_csv_path: str = f"{self.output_dir}/{csv_name}"
            self.logger.info(f"Saving final products to {self.final_products_pkl_path} \n")
            os.makedirs(f"{self.output_dir}", exist_ok=True)
            self.products.to_pickle(self.final_products_pkl_path)
            if self.write_final_csv:
                self.logger.info(f"Saving final products to {self.final_products_csv_path} \n")
                self.products.to_csv(self.final_products_csv_path, index=False)
            else:
                self.logger.info("Skipping final products CSV write (write_final_csv=False).")

    def label_products(self):
        """
        This function makes a new instance of the Labeler class and calls the label_products function.
        """
        labeler = Labeler(self.products, self.atom_ids_expansion, self.library)
        self.products = labeler.label_products()
