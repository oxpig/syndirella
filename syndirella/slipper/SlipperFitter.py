#!venv/bin/env python3
"""
slipper_fitter/CobblersWorkshop.py

This module contains the SlipperFitter class.
"""
import datetime
import gc
import glob
import json
import logging
import os
import re
import tempfile
import time
from typing import (List, Dict, Tuple, Optional)

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import warnings
# Suppress fragmenstein warnings that appear during normal operation
warnings.filterwarnings("ignore", message="PyRosetta is not installed. A mock object is loaded. Any Igor calls will fail.")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="fragmenstein.igor.pyrosetta_import")
warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API")

from fragmenstein import Laboratory, Wictor, Victor, Igor
from fragmenstein.laboratory.validator import place_input_validator

from rdkit import Chem

import syndirella.utils.fairy as fairy
import syndirella.slipper._placement_data as placement_data
from syndirella.utils.error import *
from syndirella.slipper import intra_geometry, flatness


class SlipperFitter:
    """
    This class is instantiated to place all the products in the template using hits_path
    """

    def __init__(self,
                 template_path: str,
                 hits_path: str,
                 hits_names: List[str],
                 output_dir: str,
                 id: str | None = None,
                 route_uuid: str | None = None,
                 scaffold_placements: Dict[Chem.Mol, str | None] = None,
                 skip_pose_filtering: bool = False,
                 expand_isomers: bool = False,
                 use_fragmenstein_interactions: bool = False,
                 use_pyrosetta: bool = False):
        self.template_path: str = template_path
        self.hits_path: str = hits_path
        self.hits_names: List[str] = hits_names
        self.output_dir: str = output_dir
        self.id: str | None = id
        self.route_uuid: str | None = route_uuid
        self.scaffold_placements: Dict[Chem.Mol, str | None] = scaffold_placements
        self.skip_pose_filtering: bool = skip_pose_filtering
        self.expand_isomers: bool = expand_isomers
        self.use_fragmenstein_interactions: bool = use_fragmenstein_interactions
        self.use_pyrosetta: bool = use_pyrosetta

        self.atom_diff_min: int = 0
        self.atom_diff_max: int = 10
        # When True (e.g. for RWS), merge_placements keeps minimized_mol for saving in .pkl.gz
        self.keep_mol_in_merge: bool = False

        self.final_products_csv_path: str | None = None
        self.final_products_pkl_path: str | None = None
        self.batch_num: int | None = None
        self.final_products: pd.DataFrame | None = None
        self.placements: pd.DataFrame | None = None
        self.merged_placements: pd.DataFrame | None = None
        self.output_path = None
        # Placements variables set
        # Victor (PyRosetta) is not safe with multiprocessing — force single-core
        self.n_cores: int = 1 if use_pyrosetta else 8
        self.timeout: int = 240
        self.logger = logging.getLogger(f"{__name__}")

        # variables for output
        self.num_placed: int | None = None
        self.num_successful: int | None = None
        # Chunked placement: when set, place in chunks and write to disk
        self.placement_chunk_size: Optional[int] = None
        self.placement_chunk_paths: Optional[List[str]] = None
        # Resume: use existing placement chunk files, place only remaining chunks
        self.placement_resume: bool = False
        # Chunk memory controls
        self.placement_reinit_lab_every_n_chunks: int = 1
        self.placement_force_gc: bool = True
        self.placement_cleanup_temp_each_chunk: bool = True

    def fit_products(self):
        """
        Main entry to the SlipperFitter class. This function is used to fit the products to the final library.
        """
        self.logger.info('Fitting products, warning: it is expected that the scaffold compound has already passed '
                         'minimisation and intramolecular checks.')
        input_df: pd.DataFrame = self.prep_products()
        if self.placement_chunk_size is not None and len(input_df) > self.placement_chunk_size:
            return self._fit_products_chunked(input_df)
        placements = self.place_products(input_df)
        if self.skip_pose_filtering:
            self.logger.info('Skipping intramolecular geometry checks (skip_pose_filtering=True)')
            # Still add intra_geometry_pass column but set to True for all (no filtering)
            placements['intra_geometry_pass'] = True
            self.placements = placements
        else:
            self.placements = self.check_intra_geometry(placements)
        self.format_placements()
        self.merged_placements = self.merge_placements()
        return self.merged_placements

    def check_scaffold(self,
                       scaffold: Chem.Mol,
                       scaffold_name: str,
                       scaffold_place_num: int,
                       assert_intra_geom_flatness: bool = True) -> Tuple[str | None, pd.DataFrame | None]:
        """
        Checks if the scaffold can be minimised (no specific stereoisomer) and passes intermolecular checks.
        Returns (path to .minimised.mol, placements DataFrame from Fragmenstein) on success, (None, None) on failure.
        """
        input_df: pd.DataFrame = self._prep_scaffold_input_df(scaffold=scaffold, scaffold_name=scaffold_name)

        assert all(v for v in input_df["hits"].values), input_df

        id = fairy.generate_inchi_ID(Chem.MolToSmiles(scaffold, isomericSmiles=False))
        output_path: str = os.path.join(self.output_dir, f'{id}-scaffold-check')
        try:
            lab: Laboratory = self.setup_Fragmenstein(output_path)
            for attempt in range(1, scaffold_place_num + 1):
                scaffold_placed: Chem.Mol
                placements_df: pd.DataFrame
                scaffold_placed, placements_df = self._place_scaffold(lab, input_df)
                if scaffold_placed is not None:
                    paths = [os.path.join(output_path, 'output', scaffold_name, f'{scaffold_name}.minimised.mol'),
                             os.path.join(output_path, scaffold_name,
                                          f'{scaffold_name}.minimised.mol')]  # could be two output paths...
                    path_exists = [os.path.exists(path) for path in paths]
                    if not any(path_exists):
                        self.logger.info(f'Scaffold could not be minimised. Attempt {attempt} of {scaffold_place_num}.')
                        continue

                    if not assert_intra_geom_flatness:
                        return (paths[0] if path_exists[0] else paths[1], placements_df)

                    geometries: Dict = intra_geometry.check_geometry(scaffold_placed,
                                                                     threshold_clash=0.4)  # increasing threshold for internal clash
                    flat_results: Dict = flatness.check_flatness(scaffold_placed)
                
                    if self._check_intra_geom_flatness_results(geometries=geometries, flat_results=flat_results):
                        self.logger.info(f'Scaffold minimised and passed intramolecular checks.')
                        return (paths[0] if path_exists[0] else paths[1], placements_df)
                    else:
                        self.logger.info(
                            f'Scaffold could not pass intramolecular checks. Attempt {attempt} of {scaffold_place_num}.')
                        # Still return placements_df so it is included in fragmenstein_placements.csv
                        return (None, placements_df)
                else:
                    self.logger.info(f'Scaffold could not be minimised. Attempt {attempt} of {scaffold_place_num}.')
            return (None, None)
        finally:
            self._cleanup_plip_temp_pdb_files()

    def _check_intra_geom_flatness_results(self,
                                           geometries: Dict,
                                           flat_results: Dict) -> bool:
        """
        This function checks the intramolecular geometry and flatness results and returns True if all are True.
        """
        if not geometries['results']['bond_lengths_within_bounds']:
            # self.logger.info('Mol could not pass bond length checks.')
            return False
        if not geometries['results']['bond_angles_within_bounds']:
            # self.logger.info('Mol could not pass bond angle checks.')
            return False
        if not geometries['results']['no_internal_clash']:
            # self.logger.info('Mol could not pass internal clash checks.')
            return False
        if not flat_results['results']['flatness_passes']:
            # self.logger.info('Mol could not pass flatness checks.')
            return False
        return True

    def _prep_scaffold_input_df(self,
                                scaffold: Chem.Mol,
                                scaffold_name: str) -> pd.DataFrame:
        """
        Prepares input dataframe to Fragmenstein for the scaffold compound.
        """
        # When expand_isomers=True, remove stereochemistry from SMILES
        if self.expand_isomers:
            original_smiles = Chem.MolToSmiles(scaffold)
            scaffold_smiles = Chem.MolToSmiles(scaffold, isomericSmiles=False)
            self.logger.info(f"[expand_isomers] Converting scaffold SMILES: {original_smiles} -> {scaffold_smiles}")
        else:
            scaffold_smiles = Chem.MolToSmiles(scaffold)
        scaffold_df: pd.DataFrame = pd.DataFrame({'name': [scaffold_name],
                                                  'smiles': [scaffold_smiles]})
        scaffold_df = self.add_hits(scaffold_df)
        scaffold_df = scaffold_df.astype({'name': str, 'smiles': str})
        return scaffold_df

    def _get_scaffold(self, input_df: pd.DataFrame) -> Chem.Mol:
        """
        Get scaffold compound as mol object from the input_df.
        """
        # get flat scaffold smiles
        scaffold_smiles: str = input_df.loc['scaffold' in input_df['name'], 'smiles'].values[0]
        scaffold_mol: Chem.Mol = Chem.MolFromSmiles(scaffold_smiles)
        return scaffold_mol

    def prep_products(self) -> pd.DataFrame:
        """
        This function is used to prepare the inputs for Fragmenstein.
        """
        # input_df is a copy of final_products but removing duplicates of names and other metadata from synthesizer step
        input_df: pd.DataFrame = self._prepare_input_df()
        input_df = self.add_hits(input_df)
        # add typing to columns
        input_df = input_df.astype({'name': str, 'smiles': str})
        # Check if there are any duplicates in the input_df
        if input_df.duplicated(subset='name').any():
            self.logger.critical('There are duplicates of names in the scaffold dataframe to place.')
            raise PlacementError(message='There are duplicates of names in the scaffold dataframe to place.',
                                 inchi=self.id,
                                 route_uuid=self.route_uuid)
        return input_df

    def _prepare_input_df(self) -> pd.DataFrame:
        """
        Creates the input dataframe for the placements. Will remove duplicates of names and other metadata from
        synthesizer step.
        """
        final_products: pd.DataFrame = self.final_products.copy(deep=True)
        final_products = final_products.drop_duplicates(subset='name')  # drop duplicates of names first
        self.logger.info(
            f"Total number of products with enumerated stereoisomers (unique name) found before cutting: {len(final_products)}")
        # cut rows with number of atoms difference greater than atom_diff_max
        if self.skip_pose_filtering:
            # Sampling mode: the atom-difference window is NOT applied at all.
            # See SlipperSynthesizer.filter_products for why -- num_atom_diff is
            # signed, so atom_diff_min=0 silently discarded every product
            # smaller than the scaffold and spent sampling budget doing it.
            _would_cut = int(
                (
                    (final_products['num_atom_diff'] < self.atom_diff_min)
                    | (final_products['num_atom_diff'] > self.atom_diff_max)
                ).sum()
            ) if 'num_atom_diff' in final_products.columns else 0
            self.logger.info(
                'Sampling mode: placing all %d product(s) regardless of atom '
                'difference to scaffold (--atom_diff_min/--atom_diff_max are '
                'not applied; %d would have been cut).',
                len(final_products), _would_cut,
            )
            input_df = final_products
        else:
            # Normal mode: filter by both min and max
            self.logger.info(f'Cutting products with number of atoms difference greater than {self.atom_diff_max} and '
                             f'below {self.atom_diff_min} to scaffold.')
            input_df = final_products[
                (final_products['num_atom_diff'] <= self.atom_diff_max) &
                (final_products['num_atom_diff'] >= self.atom_diff_min)]
            self._print_diff(orig_df=final_products, input_df=input_df, verb='Kept')
        # drop columns that are not needed
        input_df = input_df[['name', 'smiles']]
        # When expand_isomers=True, remove stereochemistry from SMILES
        if self.expand_isomers:
            self.logger.info(f'[expand_isomers] Removing stereochemistry from {len(input_df)} product SMILES')
            flattened_smiles: List[str] = []
            converted_count = 0
            unchanged_count = 0
            failed_rows: List[int] = []
            for idx, smiles in enumerate(input_df['smiles'].tolist()):
                if not smiles:
                    failed_rows.append(idx)
                    flattened_smiles.append(smiles)
                    continue
                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    failed_rows.append(idx)
                    flattened_smiles.append(smiles)
                    continue
                flat_smiles = Chem.MolToSmiles(mol, isomericSmiles=False)
                flattened_smiles.append(flat_smiles)
                if flat_smiles == smiles:
                    unchanged_count += 1
                else:
                    converted_count += 1
            if failed_rows:
                self.logger.critical(
                    f"[expand_isomers] Failed to flatten {len(failed_rows)} SMILES before placement."
                )
                raise PlacementError(
                    message=f"Failed to flatten {len(failed_rows)} SMILES before placement.",
                    inchi=self.id,
                    route_uuid=self.route_uuid
                )
            input_df = input_df.copy()
            input_df['smiles'] = flattened_smiles
            self.logger.info(
                f"[expand_isomers] Completed SMILES conversion for {len(input_df)} products "
                f"(converted={converted_count}, unchanged={unchanged_count}, failed=0)"
            )
            self.logger.info(
                "[expand_isomers] Passing flat (non-isomeric) SMILES to Fragmenstein; stereoisomers will be expanded during placement."
            )
        # place number in batch (no cap when batch_num is None, e.g. place_full_enumeration)
        if self.batch_num is not None and len(input_df) > self.batch_num:
            self.logger.info(f'Even after cutting products, the number of products is over {self.batch_num}.'
                             f' Only placing the top {self.batch_num} products.')
            input_df = input_df.iloc[:self.batch_num]
        # Skip _print_diff in TS mode since reagents are already filtered
        if not self.skip_pose_filtering:
            self._print_diff(final_products, input_df, verb='Placing')
        return input_df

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
                self.logger.info(f'{verb} 0 enumerated analogue stereoisomers (original was also empty).')
            return
        
        if len(input_df) > len(orig_df):
            self.logger.error("Problem with finding unique analogues. There are more than were in the original list of "
                              "analogues.")
        percent = round(((len(input_df) / len(orig_df)) * 100), 2)
        self.logger.info(f'{verb} {len(input_df)} ({percent}%) enumerated analogue stereoisomers out of {len(orig_df)} '
                         f'enumerated analogue stereoisomers.')

    def add_hits(self, input_df: pd.DataFrame) -> pd.DataFrame:
        """
        This function adds:
            hits_path as mol objects to input_df['hits']
        """
        # load hits_path either from mol or sdf
        if os.path.splitext(self.hits_path)[1] == '.mol':
            self.logger.info('Loading hits from a mol file.')
            hits: List[Chem.Mol] = [Chem.MolFromMolFile(self.hits_path.strip())]  # single hit
        else:
            with Chem.SDMolSupplier(self.hits_path.strip()) as sd:
                hits: List[Chem.Mol] = list(sd)  # many hits

        # only get hits that exactly match the hit_name in the hits_names
        filtered_hits = [hit for hit in hits for hit_name in self.hits_names if hit.GetProp('_Name') == hit_name]

        assert filtered_hits, f'Could not find hits. all hits: {[h.GetProp("_Name") for h in hits]}, looking for: {self.hits_names=}'

        input_df['hits'] = input_df.apply(lambda row: filtered_hits, axis=1)
        return input_df

    def _place_scaffold(self,
                        lab: Laboratory,
                        input_df: pd.DataFrame) -> Tuple[Chem.Mol, pd.DataFrame]:
        """
        Places the scaffold compound. Returns (minimized_mol, placements DataFrame from Fragmenstein).
        """
        placements: pd.DataFrame = lab.place(place_input_validator(input_df), n_cores=self.n_cores,
                                             timeout=self.timeout)
        try:
            scaffold: Chem.Mol = placements.at[0, 'minimized_mol']
        except KeyError:
            self.logger.critical('Scaffold could not be minimised.')
            raise ScaffoldPlacementError(message='Scaffold could not be minimised.',
                                         inchi=self.id,
                                         route_uuid=self.route_uuid)
        return scaffold, placements

    def place_products(self, input_df: pd.DataFrame) -> pd.DataFrame:
        """
        This function places products using Fragmenstein.
        """
        start_time = time.time()  # Start timing
        # Store the current working directory
        # original_dir = os.getcwd() # Fix this...
        try:
            # Set up Wictor - output directly to output_dir (no 'output' subdirectory)
            self.output_path: str = self.output_dir
            lab: Laboratory = self.setup_Fragmenstein(self.output_path)
            input_df.to_pickle(f"{self.output_dir}/fstein_input.pkl.gz")
            placements: pd.DataFrame = lab.place(place_input_validator(input_df),
                                                 n_cores=self.n_cores,
                                                 timeout=self.timeout)
            placements.to_pickle(f"{self.output_dir}/fstein_output.pkl.gz")
            
            # Clean up holo PDB files (not needed - only .mol files are read into HIPPO)
            self._cleanup_holo_pdb_files()
            # Clean up PLIP temp PDB files (plipfixed.from_stdin*.pdb) to free disk space
            self._cleanup_plip_temp_pdb_files()
        finally:
            # Change back to the original directory
            # os.chdir(original_dir)
            pass
        
        end_time = time.time()  # End timing
        elapsed_time = end_time - start_time  # Calculate elapsed time
        self.logger.info(f"Placing {len(input_df)} run time: {datetime.timedelta(seconds=elapsed_time)}")
        self.num_placed = len(input_df)
        return placements

    def _place_products_with_lab(self, input_df: pd.DataFrame, lab: Laboratory) -> pd.DataFrame:
        """Place a chunk using an already-set-up Laboratory (for chunked placement)."""
        input_df = self.add_hits(input_df)
        return lab.place(place_input_validator(input_df), n_cores=self.n_cores, timeout=self.timeout)

    def _fit_products_chunked(self, input_df: pd.DataFrame) -> pd.DataFrame:
        """Place products in chunks, saving each chunk to disk to avoid memory blow-up.
        When placement_resume is True, scans the top level of output_dir for
        placements_chunk_*.sdf and places only remaining chunks.
        """
        self.output_path = self.output_dir
        chunk_paths = []
        total_successful = 0
        chunk_size = self.placement_chunk_size
        n_chunks = (len(input_df) + chunk_size - 1) // chunk_size

        # Resume: detect existing chunk files and skip already-placed range
        start_index = 0
        if self.placement_resume:
            # Chunk-dir contract: only scan the top level of self.output_dir.
            pattern = os.path.join(self.output_dir, "placements_chunk_*.sdf")
            existing = glob.glob(pattern)
            # Sort by chunk index (e.g. placements_chunk_0002.sdf -> 2)
            def chunk_index(path: str) -> int:
                m = re.search(r"placements_chunk_(\d+)\.sdf$", os.path.basename(path))
                return int(m.group(1)) if m else -1
            chunk_paths = sorted((p for p in existing if chunk_index(p) >= 0), key=chunk_index)
            start_index = len(chunk_paths) * chunk_size
            if chunk_paths:
                self.logger.info(f"Resume: found {len(chunk_paths)} existing chunk(s), start_index={start_index}")
            if start_index >= len(input_df):
                self.logger.info("Resume: all chunks already present, skipping placement")
                self.placement_chunk_paths = chunk_paths
                self.placements = None
                self.merged_placements = None
                self.num_placed = len(input_df)
                self.num_successful = 0  # not loading existing chunks to count
                self._cleanup_holo_pdb_files()
                self._cleanup_plip_temp_pdb_files()
                return pd.DataFrame()

        self.logger.info(f"Chunked placement: {len(input_df)} products in {n_chunks} chunks of up to {chunk_size}")
        lab: Optional[Laboratory] = None
        for i in range(start_index, len(input_df), chunk_size):
            chunk_num = len(chunk_paths)
            should_reinit = (
                lab is None or
                (self.placement_reinit_lab_every_n_chunks > 0 and
                 chunk_num > 0 and
                 chunk_num % self.placement_reinit_lab_every_n_chunks == 0)
            )
            if should_reinit:
                if lab is not None:
                    del lab
                    if self.placement_force_gc:
                        gc.collect()
                lab = self.setup_Fragmenstein(self.output_path)
                self.logger.info(
                    f"Chunk {chunk_num + 1}/{n_chunks}: initialized Fragmenstein laboratory "
                    f"(reinit_every={self.placement_reinit_lab_every_n_chunks})"
                )
            chunk = input_df.iloc[i:i + chunk_size]
            start_time = time.time()
            self.logger.info(f"Placing chunk {chunk_num + 1}/{n_chunks} ({len(chunk)} products)")
            placements_chunk: Optional[pd.DataFrame] = None
            to_save: Optional[pd.DataFrame] = None
            chunk_mols: Optional[pd.DataFrame] = None
            try:
                placements_chunk = self._place_products_with_lab(chunk, lab)
                elapsed = time.time() - start_time
                self.logger.info(f"Chunk {chunk_num + 1} placement run time: {datetime.timedelta(seconds=elapsed)}")
                if not self.skip_pose_filtering:
                    placements_chunk = self.check_intra_geometry(placements_chunk)
                self.placements = placements_chunk
                self.format_placements()
                chunk_mols = self.placements[["name", "minimized_mol"]].drop_duplicates(subset="name")
                self.merged_placements = self.merge_placements()
                total_successful += self.num_successful or 0
                to_save = self.merged_placements.drop(columns=["minimized_mol", "unminimized_mol"], errors="ignore")
                chunk_path = self._write_chunk_sdf(chunk_df=to_save, chunk_num=chunk_num, chunk_mols=chunk_mols)
                chunk_paths.append(chunk_path)
                self.logger.info(f"Saved chunk {chunk_num + 1} to {chunk_path}")
                self._cleanup_chunk_fragmenstein_artifacts(to_save)
            finally:
                del placements_chunk
                del to_save
                del chunk_mols
                del chunk
                self._cleanup_after_chunk()
        self._cleanup_holo_pdb_files()
        self._cleanup_plip_temp_pdb_files()
        self.placement_chunk_paths = chunk_paths
        self.placements = None
        self.merged_placements = None
        self.num_placed = len(input_df)
        self.num_successful = total_successful
        self.logger.info(f"Chunked placement complete: {self.num_placed} placed, {self.num_successful} successful")
        return pd.DataFrame()

    @staticmethod
    def _to_sdf_property(value) -> str:
        if value is None:
            return ""
        try:
            if pd.isna(value):
                return ""
        except Exception:
            pass
        if isinstance(value, (dict, list, tuple)):
            return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        return str(value)

    def _infer_ref_pdb(self) -> str:
        template_name = os.path.basename(self.template_path)
        if template_name.lower().endswith(".pdb"):
            return template_name[:-4]
        return template_name

    def _write_chunk_sdf(self, chunk_df: pd.DataFrame, chunk_num: int, chunk_mols: pd.DataFrame) -> str:
        chunk_path = os.path.join(self.output_dir, f"placements_chunk_{chunk_num:04d}.sdf")
        merged = pd.merge(chunk_df, chunk_mols, on="name", how="left")

        tuple_cols = [c for c in merged.columns if isinstance(c, tuple)]
        data_cols = [c for c in merged.columns if c not in tuple_cols and c != "minimized_mol"]
        ref_pdb = self._infer_ref_pdb()

        writer = Chem.SDWriter(chunk_path)
        written = 0
        skipped = 0
        failed_samples: List[str] = []
        try:
            for idx, row in merged.iterrows():
                try:
                    mol = row.get("minimized_mol")
                    # Some merged rows can carry NaN/float placeholders instead of an RDKit Mol.
                    # Treat non-Mol-like objects as missing and try path_to_mol fallback.
                    if mol is not None and not hasattr(mol, "GetNumAtoms"):
                        mol = None
                    if mol is None:
                        path_to_mol = self._to_sdf_property(row.get("path_to_mol"))
                        if path_to_mol:
                            mol = Chem.MolFromMolFile(path_to_mol, removeHs=False, sanitize=True)
                            if mol is None:
                                mol = Chem.MolFromMolFile(path_to_mol, removeHs=False, sanitize=False)
                    if mol is None:
                        skipped += 1
                        continue
                    if mol.GetNumConformers() < 1:
                        skipped += 1
                        if len(failed_samples) < 10:
                            failed_samples.append(f"idx={idx} name={row.get('name')} reason=no_conformer")
                        continue

                    mol_out = Chem.Mol(mol)
                    for col in data_cols:
                        mol_out.SetProp(str(col), self._to_sdf_property(row.get(col)))

                    interactions_payload = {}
                    for col in tuple_cols:
                        value = row.get(col)
                        if value is None:
                            continue
                        try:
                            if pd.isna(value):
                                continue
                        except Exception:
                            pass
                        if value == 0:
                            continue
                        try:
                            interactions_payload[str(col)] = float(value)
                        except Exception:
                            interactions_payload[str(col)] = self._to_sdf_property(value)

                    if interactions_payload and not mol_out.HasProp("interactions_json"):
                        mol_out.SetProp("interactions_json", json.dumps(interactions_payload, separators=(",", ":")))
                    if interactions_payload and not mol_out.HasProp("n_interactions"):
                        mol_out.SetProp("n_interactions", str(len(interactions_payload)))
                    if not mol_out.HasProp("ref_pdb"):
                        mol_out.SetProp("ref_pdb", ref_pdb)
                    if mol_out.HasProp("outcome") and not mol_out.HasProp("fragmenstein_outcome"):
                        mol_out.SetProp("fragmenstein_outcome", mol_out.GetProp("outcome"))

                    name = self._to_sdf_property(row.get("name"))
                    if name:
                        mol_out.SetProp("_Name", name)
                    else:
                        mol_out.SetProp("_Name", f"chunk_{chunk_num}_row_{idx}")
                    mol_out.SetProp("chunk_index", str(chunk_num))

                    writer.write(mol_out)
                    written += 1
                except Exception as exc:
                    skipped += 1
                    if len(failed_samples) < 10:
                        failed_samples.append(
                            f"idx={idx} name={row.get('name')} reason={type(exc).__name__}:{str(exc)[:120]}"
                        )
                    continue
        finally:
            writer.close()

        if written == 0:
            raise PlacementError(
                message=f"Chunk {chunk_num} produced no minimised molecules to write to SDF.",
                inchi=self.id,
                route_uuid=self.route_uuid,
            )
        if skipped:
            self.logger.warning(
                f"Chunk {chunk_num}: skipped {skipped} rows while writing SDF checkpoint"
            )
        if failed_samples:
            self.logger.warning(
                f"Chunk {chunk_num}: sample skipped-row diagnostics: {failed_samples}"
            )

        marker_path = f"{chunk_path}.done"
        try:
            with open(marker_path, "w", encoding="utf-8") as marker:
                marker.write(f"written={written}\n")
                marker.write(f"skipped={skipped}\n")
                marker.write(f"created_at={datetime.datetime.now().isoformat()}\n")
        except Exception as exc:
            self.logger.debug(f"Could not write completion marker {marker_path}: {exc}")
        return chunk_path

    def _cleanup_chunk_fragmenstein_artifacts(self, chunk_df: pd.DataFrame):
        if "path_to_mol" not in chunk_df.columns:
            return

        raw_paths = chunk_df["path_to_mol"].dropna().tolist()
        mol_paths = sorted({str(p).strip() for p in raw_paths if str(p).strip()})
        if not mol_paths:
            return

        deleted_mol = 0
        deleted_json = 0
        candidate_dirs: set[str] = set()
        for mol_path in mol_paths:
            candidate_dirs.add(os.path.dirname(mol_path))
            if os.path.exists(mol_path):
                try:
                    os.remove(mol_path)
                    deleted_mol += 1
                except Exception as exc:
                    self.logger.debug(f"Could not delete mol artifact {mol_path}: {exc}")

            json_candidates = {
                mol_path.replace(".minimised.mol", ".minimised.json"),
                mol_path.replace(".mol", ".json"),
            }
            parent = os.path.dirname(mol_path)
            basename = os.path.basename(mol_path)
            if basename.endswith(".minimised.mol"):
                json_candidates.add(os.path.join(parent, basename.replace(".minimised.mol", ".minimised.json")))

            for json_path in json_candidates:
                if os.path.exists(json_path):
                    try:
                        os.remove(json_path)
                        deleted_json += 1
                    except Exception as exc:
                        self.logger.debug(f"Could not delete json artifact {json_path}: {exc}")

        deleted_dirs = 0
        for dir_path in sorted(candidate_dirs, key=len, reverse=True):
            if not dir_path or os.path.abspath(dir_path) == os.path.abspath(self.output_dir):
                continue
            if not os.path.isdir(dir_path):
                continue
            try:
                if not os.listdir(dir_path):
                    os.rmdir(dir_path)
                    deleted_dirs += 1
            except Exception as exc:
                self.logger.debug(f"Could not remove fragment directory {dir_path}: {exc}")

        if deleted_mol or deleted_json or deleted_dirs:
            self.logger.info(
                f"Deleted Fragmenstein artifacts for chunk: mol={deleted_mol}, json={deleted_json}, dirs={deleted_dirs}"
            )

    def _cleanup_after_chunk(self):
        """
        Aggressive memory reclamation between chunk iterations.
        """
        self.placements = None
        self.merged_placements = None
        if self.placement_cleanup_temp_each_chunk:
            self._cleanup_holo_pdb_files()
            self._cleanup_plip_temp_pdb_files()
        if self.placement_force_gc:
            gc.collect()

    def check_intra_geometry(self,
                             placements: pd.DataFrame) -> pd.DataFrame:
        """
        Checks the intramolecular geometry and flatness of double bonds and aromatic rings
        of each mol object using PoseBuster's implemented checks.

        Checks:
        Bond lengths
            The bond lengths in the input molecule are within 0.75 of the lower and 1.25 of the upper bounds determined by distance geometry
        Bond angles
        	The angles in the input molecule are within 0.75 of the lower and 1.25 of the upper bounds determined by distance geometry
        Planar aromatic rings
            All atoms in aromatic rings with 5 or 6 members are within 0.25 Å of the closest shared plane
        Planar double bonds
            The two carbons of aliphatic carbon–carbon double bonds and their four neighbours are within 0.25 Å of the closest shared plane
        Internal steric clash
            The interatomic distance between pairs of non-covalently bound atoms is above 0.7 of the lower bound determined by distance geometry
        """
        # get list of mol objects
        mols: List[Chem.Mol] = placements['minimized_mol'].tolist()
        if len(mols) != len(placements):
            self.logger.warning("There are missing mol objects in the placements.")
        intra_geometry_results: List[bool] = []
        flatness_results: List[bool] = []
        for mol in mols:
            if mol is None:
                intra_geometry_results.append(None)
                flatness_results.append(None)
            else:
                geometries: Dict = intra_geometry.check_geometry(mol,
                                                                 threshold_clash=0.4)  # increasing threshold for internal clash
                flat_results: Dict = flatness.check_flatness(mol)
                intra_geometry_results.append(
                    self._check_intra_geom_flatness_results(geometries=geometries, flat_results=flat_results))
        # get list of pass output from intra_geometry for each mol
        placements['intra_geometry_pass'] = intra_geometry_results
        return placements

    def setup_Fragmenstein(self,
                           output_path: str) -> Laboratory:
        """
        This function sets up Fragmenstein to run.
        """
        # make output directory
        os.makedirs(output_path, exist_ok=True)
        os.chdir(output_path)  # this does the trick
        if self.use_pyrosetta:
            # Use Victor (PyRosetta) for energy minimisation
            self.logger.info('[setup_Fragmenstein] Using Victor (PyRosetta) for placement.')
            Victor.work_path = output_path
            Victor.monster_throw_on_discard = True  # stop this merger if a fragment cannot be used.
            Victor.monster_joining_cutoff = 5  # Å
            Victor.quick_reanimation = False  # for the impatient
            Victor.error_to_catch = Exception  # stop the whole laboratory otherwise
            Victor.enable_stdout(logging.CRITICAL)
            Laboratory.Victor = Victor
        else:
            # Using Wictor to place just by RDKit minimisation
            self.logger.debug('[setup_Fragmenstein] Using Wictor (RDKit) for placement.')
            Wictor.work_path = output_path
            Wictor.monster_throw_on_discard = True  # stop this merger if a fragment cannot be used.
            Wictor.monster_joining_cutoff = 5  # Å
            Wictor.quick_reanimation = False  # for the impatient
            Wictor.error_to_catch = Exception  # stop the whole laboratory otherwise
            Wictor.enable_stdout(logging.CRITICAL)
            # Wictor.enable_logfile(os.path.join(self.output_path, f'fragmenstein.log'), logging.ERROR)
            Laboratory.Victor = Wictor
        Igor.init_pyrosetta()
        if '\n' in self.template_path or self.template_path.strip().startswith(('TITLE', 'REMARK', 'ATOM', 'EXPDTA')):
            self.logger.critical(
                "template_path looks like PDB file content instead of a file path. "
                "It must be a path to a .pdb file (e.g. /path/to/template_apo-desolv.pdb), not the file contents."
            )
            raise ValueError("template_path must be a file path, not PDB content")
        if not os.path.isfile(self.template_path):
            self.logger.critical(f"Template file does not exist or is not a file: {self.template_path}")
            raise FileNotFoundError(f"Template file does not exist or is not a file: {self.template_path}")
        # Pass the actual PDB text to Laboratory(pdbblock=...).
        # Newer Fragmenstein builds consistently expect pdbblock content rather than a filename.
        with open(self.template_path, encoding='utf-8') as fh:
            template_for_lab: str = fh.read()
        self.logger.debug(
            "[setup_Fragmenstein] Passing template PDB content to Laboratory(pdbblock=...)."
        )
        # Enable PLIP when using Fragmenstein interactions
        run_plip = self.use_fragmenstein_interactions
        if self.expand_isomers:
            self.logger.info(f"[expand_isomers] Setting expand_isomers=True in Laboratory()")
        if self.use_fragmenstein_interactions:
            self.logger.info(f"[use_fragmenstein_interactions] Setting run_plip=True in Laboratory() to enable PLIP interaction calculation")
        else:
            self.logger.debug(f"[use_fragmenstein_interactions] run_plip=False (using HIPPO interactions)")
        lab = Laboratory(pdbblock=template_for_lab,
                         covalent_resi=None,
                         run_plip=run_plip,
                         expand_isomers=self.expand_isomers)
        self.logger.debug(f"[Fragmenstein setup] Laboratory created with expand_isomers={self.expand_isomers}, run_plip={run_plip}")
        return lab

    def _extract_ddG_rmsd_from_json(self):
        """
        Extract ddG and RMSD values from Fragmenstein placements DataFrame first.
        Only read from JSON files if values are missing or NaN.
        This ensures evaluators have access to these values even when skip_pose_filtering=True.
        """
        
        # Initialize columns if they don't exist
        if '∆∆G' not in self.placements.columns:
            self.placements['∆∆G'] = np.nan
        if 'comRMSD' not in self.placements.columns:
            self.placements['comRMSD'] = np.nan
        if '∆G_bound' not in self.placements.columns:
            self.placements['∆G_bound'] = np.nan
        if '∆G_unbound' not in self.placements.columns:
            self.placements['∆G_unbound'] = np.nan
        
        # First, check if Fragmenstein already populated these values in the placements DataFrame
        # Fragmenstein's Laboratory.place() returns a DataFrame with these columns if available
        # Check for common column name variations
        ddg_cols = ['∆∆G', 'ddG', 'delta_delta_G', 'delta_delta_G_bound']
        rmsd_cols = ['comRMSD', 'RMSD', 'mRMSD', 'rmsd']
        bound_cols = ['∆G_bound', 'delta_G_bound', 'bound_energy', 'bound']
        unbound_cols = ['∆G_unbound', 'delta_G_unbound', 'unbound_energy', 'unbound']
        
        # Try to find and use existing values from Fragmenstein output
        for col in self.placements.columns:
            if col in ddg_cols and col != '∆∆G':
                # Copy values from alternative column name
                mask = self.placements['∆∆G'].isna() & self.placements[col].notna()
                self.placements.loc[mask, '∆∆G'] = self.placements.loc[mask, col]
            if col in rmsd_cols and col != 'comRMSD':
                # Copy values from alternative column name
                mask = self.placements['comRMSD'].isna() & self.placements[col].notna()
                self.placements.loc[mask, 'comRMSD'] = self.placements.loc[mask, col]
            if col in bound_cols and col != '∆G_bound':
                # Copy values from alternative column name
                mask = self.placements['∆G_bound'].isna() & self.placements[col].notna()
                self.placements.loc[mask, '∆G_bound'] = self.placements.loc[mask, col]
            if col in unbound_cols and col != '∆G_unbound':
                # Copy values from alternative column name
                mask = self.placements['∆G_unbound'].isna() & self.placements[col].notna()
                self.placements.loc[mask, '∆G_unbound'] = self.placements.loc[mask, col]
        
        # Check if columns still need population from JSON files
        needs_ddG = self.placements['∆∆G'].isna().any()
        needs_rmsd = self.placements['comRMSD'].isna().any()
        
        # Log how many rows need values
        rows_needing_ddG = self.placements['∆∆G'].isna().sum()
        rows_needing_rmsd = self.placements['comRMSD'].isna().sum()
        total_rows = len(self.placements)
        
        if not needs_ddG and not needs_rmsd:
            # All values already populated from Fragmenstein output
            self.logger.info(f'ddG and RMSD values already available from Fragmenstein placements DataFrame ({total_rows} rows)')
            return
        
        self.logger.info(f'Extracting ddG/RMSD from JSON files: {rows_needing_ddG}/{total_rows} rows need ddG, {rows_needing_rmsd}/{total_rows} rows need RMSD')
        self.logger.debug(f'output_path for JSON extraction: {self.output_path}, exists: {os.path.exists(self.output_path) if self.output_path else False}')
        
        # Extract from JSON files only for rows that are missing values
        from syndirella.slipper._placement_data import get_delta_delta_G, get_bound_unbound
        
        extracted_count = 0
        if self.output_path and os.path.exists(self.output_path):
            row_iter = tqdm(
                self.placements.iterrows(),
                total=len(self.placements),
                desc='ddG/RMSD JSON',
                unit='row',
                leave=False,
            )
            for idx, row in row_iter:
                # Skip if already has values (check per-row, not global needs_ddG/needs_rmsd)
                row_needs_ddG = pd.isna(row.get('∆∆G'))
                row_needs_rmsd = pd.isna(row.get('comRMSD'))
                row_needs_bound = pd.isna(row.get('∆G_bound'))
                row_needs_unbound = pd.isna(row.get('∆G_unbound'))
                
                if not row_needs_ddG and not row_needs_rmsd and not row_needs_bound and not row_needs_unbound:
                    continue  # Row already has all values
                
                # Try to find JSON file for this placement
                product_name = row.get('name', '')
                if not product_name:
                    continue
                
                # Look for JSON file in output directory
                # Fragmenstein creates subdirectories named after the product (or similar)
                json_paths = []
                if os.path.exists(self.output_path):
                    # Strategy 0: Use path_to_mol if available (most reliable)
                    # JSON file should be in the same directory as the .mol file
                    path_to_mol = row.get('path_to_mol', '')
                    if path_to_mol and isinstance(path_to_mol, str) and os.path.exists(path_to_mol):
                        mol_dir = os.path.dirname(path_to_mol)
                        mol_basename = os.path.basename(path_to_mol).replace('.mol', '').replace('.minimised', '')
                        # Try different JSON filename patterns
                        json_candidates = [
                            os.path.join(mol_dir, f'{mol_basename}.minimised.json'),
                            os.path.join(mol_dir, f'{os.path.basename(path_to_mol).replace(".mol", ".json")}'),
                            os.path.join(mol_dir, f'{product_name}.minimised.json'),
                        ]
                        for candidate in json_candidates:
                            if os.path.exists(candidate):
                                json_paths.append(candidate)
                                break
                    
                    # Strategy 1: Direct path match (most common case)
                    # Fragmenstein often creates: output_path/product_name/product_name.minimised.json
                    if not json_paths:
                        direct_path = os.path.join(self.output_path, product_name, f'{product_name}.minimised.json')
                        if os.path.exists(direct_path):
                            json_paths.append(direct_path)
                    
                    # # Strategy 2: Search all subdirectories for matching JSON files
                    # if not json_paths:
                    #     for item in os.listdir(self.output_path):
                    #         if item.startswith('.'):
                    #             continue
                    #         item_path = os.path.join(self.output_path, item)
                    #         if os.path.isdir(item_path):
                    #             # Check if subdirectory name contains product name or vice versa
                    #             if product_name in item or item in product_name:
                    #                 # Look for .minimised.json files in this subdirectory
                    #                 for file in os.listdir(item_path):
                    #                     if file.endswith('.minimised.json'):
                    #                         # Check if filename matches product name
                    #                         file_base = file.replace('.minimised.json', '')
                    #                         if product_name in file_base or file_base in product_name or file_base == item:
                    #                             json_paths.append(os.path.join(item_path, file))
                    #                             break
                    #                 if json_paths:
                    #                     break
                    
                    # # Strategy 3: Search for any JSON file with product name in filename
                    # if not json_paths:
                    #     for root, dirs, files in os.walk(self.output_path):
                    #         for file in files:
                    #             if file.endswith('.minimised.json') and product_name in file:
                    #                 json_paths.append(os.path.join(root, file))
                    #                 break
                    #         if json_paths:
                    #             break
                
                # Read JSON and extract values
                for json_path in json_paths:
                    try:
                        with open(json_path, 'r') as f:
                            data = json.load(f)
                            
                            # Extract ddG
                            # get_delta_delta_G() handles this JSON structure:
                            # - Tries: data["Energy"]["xyz_∆∆G"] (may not exist)
                            # - Falls back to: bound["total_score"] - unbound["total_score"]
                            if row_needs_ddG:
                                ddG = get_delta_delta_G(data)
                                if not np.isinf(ddG) and not np.isnan(ddG):
                                    self.placements.at[idx, '∆∆G'] = ddG
                            
                            # Extract RMSD
                            # Direct access to top-level "mRMSD" field
                            if row_needs_rmsd:
                                try:
                                    rmsd = data.get('mRMSD', np.nan)
                                    if not np.isnan(rmsd) and not np.isinf(rmsd):
                                        self.placements.at[idx, 'comRMSD'] = rmsd
                                except (KeyError, TypeError):
                                    pass
                            
                            # Extract bound/unbound energies
                            # get_bound_unbound() handles this JSON structure:
                            # - Tries: data["Energy"]["xyz_bound"] (may not exist)
                            # - Falls back to: data["Energy"]["bound"]["total_score"]
                            if row_needs_bound or row_needs_unbound:
                                bound, unbound = get_bound_unbound(data)
                                if row_needs_bound and not np.isinf(bound) and not np.isnan(bound):
                                    self.placements.at[idx, '∆G_bound'] = bound
                                if row_needs_unbound and not np.isinf(unbound) and not np.isnan(unbound):
                                    self.placements.at[idx, '∆G_unbound'] = unbound
                            
                            extracted_count += 1
                            break  # Found the JSON file, move to next row
                    except (FileNotFoundError, json.JSONDecodeError, KeyError) as e:
                        continue
        
        if extracted_count > 0:
            self.logger.info(f'Extracted ddG and RMSD from {extracted_count} JSON files')
        else:
            # Check if values are still missing after JSON extraction attempt
            still_missing_ddG = self.placements['∆∆G'].isna().sum()
            still_missing_rmsd = self.placements['comRMSD'].isna().sum()
            if still_missing_ddG > 0 or still_missing_rmsd > 0:
                self.logger.warning(f'Could not extract ddG/RMSD from JSON files for {still_missing_ddG} rows (ddG) and {still_missing_rmsd} rows (RMSD). Values will remain NaN.')
    
    def format_placements(self):
        """
        This function edits the placements by changing outcome column, adding paths to mol files, formatting scaffold
        placements and checking intramolecular geometry.
        """
        # First, add paths to mol files so we can use them for JSON extraction
        self.placements = self.add_paths_to_placements(self.placements)
        
        # Then extract ddG and RMSD from placements DataFrame first, then from JSON files if needed
        # This happens regardless of skip_pose_filtering - filtering flag only affects whether we filter by these values
        self._extract_ddG_rmsd_from_json()
        
        if self.skip_pose_filtering:
            # Skip ddG and RMSD filtering - mark all as acceptable
            self.logger.info('Skipping ddG and RMSD filtering (skip_pose_filtering=True)')
            self.placements['outcome'] = 'acceptable'
        else:
            # Normal filtering: only mark as acceptable if ddG < 0 and RMSD < 2
            # Ensure columns exist before filtering
            if '∆∆G' in self.placements.columns and 'comRMSD' in self.placements.columns:
                self.placements.loc[(self.placements['∆∆G'] < 0) & (self.placements['comRMSD'] < 2), 'outcome'] = 'acceptable'
            else:
                self.logger.warning('Cannot filter by ddG/RMSD: columns missing from placements DataFrame')
                self.placements['outcome'] = 'acceptable'
        
        # Only process unminimized_mol if column exists (it's dropped in merge_placements() anyway)
        if 'unminimized_mol' in self.placements.columns:
            self.placements['unminimized_mol'] = self.placements['unminimized_mol'].fillna(Chem.Mol())
        # If column doesn't exist, skip it - it will be dropped in merge_placements() anyway
        self.fix_intxns()
        # Extract Fragmenstein interactions if enabled
        if self.use_fragmenstein_interactions:
            self._extract_fragmenstein_interactions()
        self.placements = self.format_scaffold_placements(self.placements)
        
        if self.skip_pose_filtering:
            # Skip intra_geometry filtering - count all placements as successful
            num_success = len(self.placements)
            percent_success = 100.0
            self.logger.info(f'{num_success} ({percent_success}%) placements (all accepted, filtering skipped)')
        else:
            if self.placements.outcome.value_counts().get('acceptable') is None:
                num_success = 0
                percent_success = 0
            else:
                filtered_df = self.placements[self.placements['intra_geometry_pass'] == True]
                num_success = filtered_df['outcome'].value_counts().get('acceptable', 0)
                percent_success = round((self.placements.outcome.value_counts()['acceptable'] / len(self.placements) * 100)
                                        , 2)
            self.logger.info(f'{num_success} ({percent_success}%) successful placements '
                             f'where ∆∆G < 0 and RMSD < 2 Å and passed intramolecular geometry checks.')
        self.num_successful = num_success

    def fix_intxns(self):
        intxn_names: List[tuple] = [c for c in self.placements.columns if isinstance(c, tuple)]
        for intxn_name in intxn_names:
            self.placements[intxn_name] = self.placements[intxn_name].fillna(0).astype(int)
    
    def _extract_fragmenstein_interactions(self):
        """
        Extract interaction counts from Fragmenstein placements DataFrame.
        Fragmenstein stores interactions as tuple-named columns when PLIP is enabled.
        Counts unique interactions using the same format as UniqueInteractionsEvaluator:
        chain_residue_name_residue_number_interaction_type
        """
        if not self.use_fragmenstein_interactions:
            self.logger.debug("[use_fragmenstein_interactions] Skipping interaction extraction (use_fragmenstein_interactions=False)")
            return
        
        self.logger.info(f"[use_fragmenstein_interactions] Extracting interactions from Fragmenstein placements DataFrame ({len(self.placements)} rows)")
        
        # Find all tuple-named columns (these are interaction columns from PLIP)
        intxn_names: List[tuple] = [c for c in self.placements.columns if isinstance(c, tuple)]
        
        if not intxn_names:
            self.logger.warning("[use_fragmenstein_interactions] No interaction columns found in placements DataFrame. PLIP may not have run.")
            # Initialize n_interactions column with NaN
            if 'n_interactions' not in self.placements.columns:
                self.placements['n_interactions'] = np.nan
            self.logger.debug(f"[use_fragmenstein_interactions] Available columns: {list(self.placements.columns)[:10]}...")
            return
        
        self.logger.info(f"[use_fragmenstein_interactions] Found {len(intxn_names)} interaction columns in placements DataFrame")
        # Log first few interaction column names for debugging
        if len(intxn_names) > 0:
            sample_intxns = intxn_names[:5]
            self.logger.debug(f"[use_fragmenstein_interactions] Sample interaction columns: {sample_intxns}")
        
        # Initialize n_interactions column
        if 'n_interactions' not in self.placements.columns:
            self.placements['n_interactions'] = np.nan
        
        # For each row, count unique interactions
        row_iter = tqdm(
            self.placements.iterrows(),
            total=len(self.placements),
            desc='Fragmenstein interactions',
            unit='row',
            leave=False,
        )
        for idx, row in row_iter:
            unique_interactions = set()
            
            # Iterate over all interaction columns
            for intxn_name in intxn_names:
                # Check if this interaction is present (non-zero, non-NaN)
                value = row.get(intxn_name, 0)
                if pd.notna(value) and value != 0:
                    # The tuple format from Fragmenstein PLIP is typically:
                    # (chain, residue_name, residue_number, interaction_type)
                    # or similar. We'll try to extract these components.
                    try:
                        if len(intxn_name) >= 4:
                            chain = str(intxn_name[0]) if intxn_name[0] is not None else ''
                            residue_name = str(intxn_name[1]) if intxn_name[1] is not None else ''
                            residue_number = str(intxn_name[2]) if intxn_name[2] is not None else ''
                            interaction_type = str(intxn_name[3]) if intxn_name[3] is not None else ''
                            
                            # Create unique identifier matching UniqueInteractionsEvaluator format
                            interaction_id = f"{chain}_{residue_name}_{residue_number}_{interaction_type}"
                            unique_interactions.add(interaction_id)
                        elif len(intxn_name) == 3:
                            # Alternative format: (chain, residue, interaction_type)
                            chain = str(intxn_name[0]) if intxn_name[0] is not None else ''
                            residue = str(intxn_name[1]) if intxn_name[1] is not None else ''
                            interaction_type = str(intxn_name[2]) if intxn_name[2] is not None else ''
                            
                            # Try to split residue into name and number if possible
                            # Format might be "RES123" or "RES_123" or just "RES"
                            residue_parts = residue.split('_')
                            if len(residue_parts) >= 2:
                                residue_name = residue_parts[0]
                                residue_number = residue_parts[1]
                            else:
                                # Try to extract number from end of string
                                match = re.search(r'(\d+)$', residue)
                                if match:
                                    residue_number = match.group(1)
                                    residue_name = residue[:match.start()]
                                else:
                                    residue_name = residue
                                    residue_number = ''
                            
                            interaction_id = f"{chain}_{residue_name}_{residue_number}_{interaction_type}"
                            unique_interactions.add(interaction_id)
                        else:
                            # Fallback: use tuple as string
                            interaction_id = str(intxn_name)
                            unique_interactions.add(interaction_id)
                    except Exception as e:
                        self.logger.debug(f"Error processing interaction column {intxn_name}: {e}")
                        # Fallback: use tuple as string
                        interaction_id = str(intxn_name)
                        unique_interactions.add(interaction_id)
            
            # Store count of unique interactions
            count = len(unique_interactions)
            self.placements.at[idx, 'n_interactions'] = float(count) if count > 0 else 0.0
            
            # Log first few placements for debugging
            if idx < 3:
                product_name = row.get('name', 'unknown')
                self.logger.debug(f"[use_fragmenstein_interactions] Placement {idx} ({product_name}): {count} unique interactions")
                if count > 0:
                    sample_intxns = list(unique_interactions)[:3]
                    self.logger.debug(f"[use_fragmenstein_interactions]   Sample interactions: {sample_intxns}")
        
        # Log summary statistics
        n_interactions_col = self.placements['n_interactions']
        valid_counts = n_interactions_col.dropna()
        if len(valid_counts) > 0:
            self.logger.info(f"[use_fragmenstein_interactions] Extracted interaction counts: min={valid_counts.min():.0f}, max={valid_counts.max():.0f}, mean={valid_counts.mean():.2f}, median={valid_counts.median():.0f}")
            self.logger.info(f"[use_fragmenstein_interactions] {len(valid_counts)}/{len(self.placements)} placements have valid interaction counts")
        else:
            self.logger.warning(f"[use_fragmenstein_interactions] No valid interaction counts extracted for any placements")

    def format_scaffold_placements(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        This function checks if the scaffold placement was successful. If not, attempt to replace it with the scaffold
        placement performed for the scaffold check. If that placement failed, don't replace.
        """
        placed_scaffolds = df[df['name'].str.contains('scaffold')]
        for i, row in df.iterrows():
            if row['name'] in placed_scaffolds['name'].values:
                # replace with scaffold check placement if scaffold placement failed in this run
                # Skip checks if skip_pose_filtering is True
                should_replace = False
                if self.skip_pose_filtering:
                    # Only check if minimized_mol is None (placement actually failed)
                    if row['minimized_mol'] is None:
                        should_replace = True
                elif row['outcome'] != 'acceptable' or row['intra_geometry_pass'] is False or row['minimized_mol'] is None:
                    should_replace = True
                
                if should_replace:
                    self.logger.info(f'Placement for {row["name"]} was not successful.')
                    # match which scaffold was placed to final products
                    placed_name: str = row['name']
                    scaffold_mol: Chem.Mol = Chem.MolFromSmiles(row['smiles'])
                    scaffold_path = None
                    for scaffold_check_mol, scaffold_path in self.scaffold_placements.items():
                        if fairy.generate_inchi_ID(mol=scaffold_mol) == fairy.generate_inchi_ID(mol=scaffold_check_mol):
                            scaffold_path = scaffold_path
                            break
                    if scaffold_path is None:
                        self.logger.warning(
                            f'Correct scaffold for {placed_name} could not be found in scaffold-check directory. '
                            f'Keeping errored scaffold placement from current run.')
                        continue
                    # replace scaffold placement with scaffold check placement
                    ddG, comRMSD, bound, unbound = self.get_scaffold_check_values(scaffold_path)
                    df.at[i, '∆∆G'] = ddG
                    df.at[i, 'comRMSD'] = comRMSD
                    df.at[i, '∆G_bound'] = bound
                    df.at[i, '∆G_unbound'] = unbound
                    df.at[i, 'path_to_mol'] = scaffold_path
                    
                    if self.skip_pose_filtering:
                        # Skip geometry checks and ddG/RMSD filtering
                        df.at[i, 'outcome'] = 'acceptable'
                        df.at[i, 'intra_geometry_pass'] = True
                    else:
                        # Normal checks
                        mol = Chem.MolFromMolFile(scaffold_path)
                        geometries: Dict = intra_geometry.check_geometry(mol,
                                                                         threshold_clash=0.4)  # increasing threshold for internal clash
                        flat_results: Dict = flatness.check_flatness(mol)
                        if ddG < 0 and comRMSD < 2:
                            df.at[i, 'outcome'] = 'acceptable'
                        else:
                            df.at[i, 'outcome'] = None
                        df.at[i, 'intra_geometry_pass'] = self._check_intra_geom_flatness_results(geometries=geometries,
                                                                                                  flat_results=flat_results)
                    # remove values from other columns to not mislead stats
                    df.at[i, 'unminimized_mol'] = None
                    df.at[i, 'minimized_mol'] = None
                    df.at[i, 'error'] = None
                    df.at[i, 'runtime'] = None
                    df.at[i, 'LE'] = None
                    self.logger.info(f'Replaced scaffold placement for {placed_name} with scaffold check placement at'
                                     f'{scaffold_path}.')
        return df

    def get_scaffold_check_values(self, scaffold_path: str) -> Tuple[float, float, float, float]:
        """
        This function gets the ∆∆G, comRMSD, ∆G_bound and ∆G_unbound values from the placement done by scaffold check.
        """
        json_file_path = str.replace(scaffold_path, '.mol', '.json')
        if not os.path.exists(json_file_path):
            self.logger.error(f'Could not find json file for scaffold placement in {scaffold_path}.')
            raise PlacementError(message=f'Could not find json file for scaffold placement in {scaffold_path}.',
                                 inchi=self.id,
                                 route_uuid=self.route_uuid)
        with open(json_file_path, 'r') as file:
            data = json.load(file)
        comRMSD = data['mRMSD']
        ddG = placement_data.get_delta_delta_G(data)
        bound, unbound = placement_data.get_bound_unbound(data)
        return ddG, comRMSD, bound, unbound

    def add_paths_to_placements(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Adds the absolutes paths to the .mol files.
        Files are now saved directly in output_path or one-level product subdirectories.
        Uses simple name variants (_ and -) to resolve paths.
        """
        if self.output_path is None:
            self.logger.error(f'Output path not set for placements of {self.id}.')
            raise PlacementError(message=f'Output path not set for placements of {self.id}.',
                                 inchi=self.id,
                                 route_uuid=self.route_uuid)
        
        self.logger.debug(f'add_paths_to_placements: output_path={self.output_path}, exists={os.path.exists(self.output_path)}')
        if not os.path.exists(self.output_path):
            self.logger.warning(f'Output path does not exist: {self.output_path}')
        
        def find_mol_path(row):
            product_name = row.get('name', '')
            if not product_name:
                return None

            product_name = str(product_name)
            name_variants: List[str] = [product_name]
            dash_variant = product_name.replace('_', '-')
            underscore_variant = product_name.replace('-', '_')
            for variant in (dash_variant, underscore_variant):
                if variant not in name_variants:
                    name_variants.append(variant)
            
            standard_paths = []
            for variant in name_variants:
                standard_paths.extend(
                    [
                        os.path.join(self.output_path, f'{variant}.minimised.mol'),
                        os.path.join(self.output_path, variant, f'{variant}.minimised.mol'),
                        os.path.join(self.output_path, 'output', variant, f'{variant}.minimised.mol'),
                    ]
                )
            for path in standard_paths:
                if os.path.exists(path):
                    return path
            
            return None
        
        df['path_to_mol'] = df.apply(find_mol_path, axis=1)
        df['path_to_mol'] = df['path_to_mol'].apply(
            lambda p: os.path.abspath(p) if isinstance(p, str) and p else p
        )
        return df

    def merge_placements(self) -> pd.DataFrame:
        """
        This function merges the fragmenstein output with products csv.
        """
        # If expand_isomers was used, preserve the converted SMILES from placements
        # (the SMILES that was actually passed to Fragmenstein)
        fragmenstein_smiles = None
        if self.expand_isomers and 'smiles' in self.placements.columns:
            fragmenstein_smiles = self.placements[['name', 'smiles']].copy()
            fragmenstein_smiles = fragmenstein_smiles.rename(columns={'smiles': 'fragmenstein_smiles'})
            self.logger.debug(f"[expand_isomers] Preserving {len(fragmenstein_smiles)} converted SMILES from placements")
        
        # Define the columns to drop (keep minimized_mol when keep_mol_in_merge for RWS .pkl.gz)
        columns_to_drop = ['smiles', 'binary_hits', 'mode', 'disregarded', 'unmin_binary', 'min_binary',
                           'hit_binaries', 'hit_mols', 'hit_names']
        if not self.keep_mol_in_merge:
            columns_to_drop.extend(['unminimized_mol', 'minimized_mol'])
        columns_to_drop = [col for col in columns_to_drop if col in self.placements.columns]
        # Drop the columns if they exist
        self.placements = self.placements.drop(columns=columns_to_drop)
        # merge on name
        merged_placements = pd.merge(self.final_products, self.placements, on='name', how='left')
        
        # If expand_isomers was used, replace SMILES with the converted version that was passed to Fragmenstein
        if fragmenstein_smiles is not None:
            merged_placements = pd.merge(merged_placements, fragmenstein_smiles, on='name', how='left')
            # Use fragmenstein_smiles if available, otherwise keep original
            mask = merged_placements['fragmenstein_smiles'].notna()
            merged_placements.loc[mask, 'smiles'] = merged_placements.loc[mask, 'fragmenstein_smiles']
            merged_placements = merged_placements.drop(columns=['fragmenstein_smiles'])
            self.logger.info(f"[expand_isomers] Replaced SMILES with Fragmenstein-converted SMILES for {mask.sum()}/{len(merged_placements)} placements")
        
        return merged_placements

    def _cleanup_holo_pdb_files(self):
        """
        Delete .holo_minimised.pdb files after placement (only .mol files are needed for HIPPO).
        Fragmenstein creates these files but they're not used.
        """
        if self.output_path is None:
            return
        
        deleted_count = 0
        # Fragmenstein creates subdirectories for each product
        for item in os.listdir(self.output_path):
            item_path = os.path.join(self.output_path, item)
            if os.path.isdir(item_path):
                # Look for .holo_minimised.pdb files in subdirectories
                for file in os.listdir(item_path):
                    if file.endswith('.holo_minimised.pdb'):
                        pdb_path = os.path.join(item_path, file)
                        try:
                            os.remove(pdb_path)
                            deleted_count += 1
                        except Exception as e:
                            self.logger.warning(f"Could not delete holo PDB file {pdb_path}: {e}")
        
        if deleted_count > 0:
            self.logger.debug(f"Deleted {deleted_count} holo PDB files (not needed for HIPPO)")

    def _cleanup_plip_temp_pdb_files(self):
        """
        Delete .pdb files in the process temp dir (e.g. plipfixed.from_stdin*.pdb from PLIP).
        Fragmenstein/PLIP can write these under TMPDIR; they are not needed after placement.
        """
        deleted_count = 0
        total_bytes = 0
        dirs_to_clean = [tempfile.gettempdir()]
        pip_tmp = os.path.join(tempfile.gettempdir(), "pip_tmp")
        if os.path.isdir(pip_tmp):
            dirs_to_clean.append(pip_tmp)
        pattern = "*.pdb"
        for d in dirs_to_clean:
            try:
                for path in glob.glob(os.path.join(d, pattern)):
                    if os.path.isfile(path):
                        try:
                            total_bytes += os.path.getsize(path)
                            os.remove(path)
                            deleted_count += 1
                        except Exception as e:
                            self.logger.debug(f"Could not delete temp PDB file {path}: {e}")
            except Exception as e:
                self.logger.debug(f"Could not list/clean temp dir {d}: {e}")
        if deleted_count > 0:
            size_mb = total_bytes / (1024 * 1024)
            self.logger.info(f"Deleted {deleted_count} temp PDB file(s) (~{size_mb:.1f} MB)")

    def save_placements(self, id: str, route_uuid: str):
        """
        This function saves the placements as a .pkl.gz (not to a .csv to save space).
        When placement_chunk_paths is set (chunked mode), skips saving full placements (chunks already on disk).
        """
        if self.placement_chunk_paths:
            self.logger.info("Chunked placement: skipping full placements save (chunks already saved)")
            return
        # Ensure output directory exists
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.placements.to_pickle(os.path.join(self.output_dir,
                                               f'{id}_{route_uuid}_fragmenstein_placements.pkl.gz'))
        # get final name same as final products csv
        merged_placements_pkl_path = self.final_products_pkl_path.split('.')[0] + '_placements.pkl.gz'
        self.merged_placements.to_pickle(merged_placements_pkl_path)
