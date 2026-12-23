#!venv/bin/env python3
"""
syndirella.slipper.Slipper.py

This module contains the Slipper class. A slipper in this metaphor is the set of molecules that is the
scaffold of a reaction.
"""
import glob
import json
import logging
import os
import shutil
from typing import List, Dict, Optional

import pandas as pd
from rdkit import Chem
from rdkit.Chem import inchi

from syndirella.utils.error import NoScaffold, NoStructuredOutput
from syndirella.route.Library import Library
from syndirella.slipper.SlipperFitter import SlipperFitter
from syndirella.slipper._placement_data import get_placement_data
from syndirella.slipper.slipper_synthesizer.SlipperSynthesizer import SlipperSynthesizer


class Slipper:
    """
    This class is instantiated to represent all products for a step in a route.
    """

    def __init__(self,
                 *,
                 library: Library,
                 template: str = None,
                 hits_path: str = None,
                 hits_names: List[str] = None,
                 batch_num: int = None,
                 atoms_ids_expansion: dict = None,
                 additional_info: dict = None,
                 scaffold_placements: Dict[Chem.Mol, str | None] = None,
                 substructure_check_products: bool = False,
                 expand_isomers: bool = False,
                 use_fragmenstein_interactions: bool = False,
                 use_pyrosetta: bool = False,
                 n_cores: Optional[int] = None,
                 place_full_enumeration: bool = False,
                 placement_chunk_size: Optional[int] = None,
                 placement_resume: bool = False,
                 placement_reinit_lab_every_n_chunks: int = 1,
                 placement_force_gc: bool = True,
                 placement_cleanup_temp_each_chunk: bool = True,
                 full_enum_reactant_chunk_size: Optional[int] = None,
                 skip_final_products_csv: bool = False):
        self.products: pd.DataFrame = None
        self.library: Library = library
        self.route_uuid: str = library.route_uuid
        self.output_dir: str = library.output_dir
        self.final_products_pkl_path: str = None
        self.final_products_csv_path: str = None
        self.scaffold_placements: Dict[Chem.Mol, str | None] = scaffold_placements
        self.substructure_check_products: bool = substructure_check_products

        # need Fragmenstein information
        self.template: str = template  # path to pdb file
        self.hits_path: str = hits_path  # path to .sdf or .mol file
        self.hits_names: List[str] = hits_names  # name of fragments
        self.batch_num: int = batch_num
        self.atoms_ids_expansion: dict = atoms_ids_expansion
        self.placements: pd.DataFrame = None
        self.output_path: str = None
        self.additional_info: dict = additional_info
        self.expand_isomers: bool = expand_isomers
        self.use_fragmenstein_interactions: bool = use_fragmenstein_interactions
        self.use_pyrosetta: bool = use_pyrosetta
        self.n_cores: Optional[int] = n_cores
        self.place_full_enumeration: bool = place_full_enumeration
        self.placement_chunk_size: Optional[int] = placement_chunk_size
        self.placement_resume: bool = placement_resume
        self.placement_reinit_lab_every_n_chunks: int = placement_reinit_lab_every_n_chunks
        self.placement_force_gc: bool = placement_force_gc
        self.placement_cleanup_temp_each_chunk: bool = placement_cleanup_temp_each_chunk
        self.full_enum_reactant_chunk_size: Optional[int] = full_enum_reactant_chunk_size
        self.skip_final_products_csv: bool = skip_final_products_csv
        self.logger = logging.getLogger(f"{__name__}")

        # stats for output
        self.num_placed: int | None = None
        self.num_successful: int | None = None
        self.structured_output_path: str | None = None
        self.num_unique_products: int | None = None  # number of unique products not including stereoisomers found at the end of the route.
        self.num_products_enumstereo: int | None = None  # number of products after stereoisomer enumeration found at the end of the route.
        self.placement_chunk_paths: Optional[List[str]] = None  # when chunked placement, paths to chunk files

    def get_products(self) -> pd.DataFrame and str:
        """
        Main entry to the Slipper class. This function is used to get the products the self.library object.
        """
        max_products = None if self.place_full_enumeration else 10000
        slipper_synth = SlipperSynthesizer(self.library,
                                           self.output_dir,
                                           self.atoms_ids_expansion,
                                           self.additional_info,
                                           substructure_check_products=self.substructure_check_products,
                                           skip_stereoisomer_enumeration=self.expand_isomers,
                                           max_products=max_products,
                                           full_enum_reactant_chunk_size=self.full_enum_reactant_chunk_size,
                                           write_final_csv=not self.skip_final_products_csv)
        self.products: pd.DataFrame = slipper_synth.get_products()
        if self.atoms_ids_expansion is not None:
            slipper_synth.label_products()
        slipper_synth.save_products()
        self.final_products_pkl_path: str = slipper_synth.final_products_pkl_path
        self.final_products_csv_path: str = slipper_synth.final_products_csv_path

        # stats for output
        self.num_unique_products = slipper_synth.num_unique_products
        self.num_products_enumstereo = slipper_synth.num_products_enumstereo

        return self.products

    def place_products(self):
        """
        This function is used to place the products with Fragmenstein.
        """

        slipper_fitter = SlipperFitter(template_path=self.template,
                                       hits_path=self.hits_path,
                                       hits_names=self.hits_names,
                                       output_dir=self.output_dir,
                                       route_uuid=self.route_uuid,
                                       id=self.library.id,
                                       scaffold_placements=self.scaffold_placements,
                                       expand_isomers=self.expand_isomers,
                                       use_fragmenstein_interactions=self.use_fragmenstein_interactions,
                                       use_pyrosetta=self.use_pyrosetta)
        slipper_fitter.atom_diff_min = self.library.atom_diff_min
        slipper_fitter.atom_diff_max = self.library.atom_diff_max
        slipper_fitter.final_products = self.products  # products with enumerated stereoisomers from final library
        slipper_fitter.batch_num = self.batch_num
        slipper_fitter.n_cores = self.n_cores if self.n_cores is not None else 8
        slipper_fitter.placement_chunk_size = self.placement_chunk_size
        slipper_fitter.placement_resume = self.placement_resume
        slipper_fitter.placement_reinit_lab_every_n_chunks = self.placement_reinit_lab_every_n_chunks
        slipper_fitter.placement_force_gc = self.placement_force_gc
        slipper_fitter.placement_cleanup_temp_each_chunk = self.placement_cleanup_temp_each_chunk
        slipper_fitter.final_products_pkl_path = self.final_products_pkl_path
        slipper_fitter.final_products_csv_path = self.final_products_csv_path

        self.placements: pd.DataFrame = slipper_fitter.fit_products()

        if getattr(slipper_fitter, 'placement_chunk_paths', None):
            self.placement_chunk_paths = slipper_fitter.placement_chunk_paths
            self.placements = None
        else:
            self.placement_chunk_paths = None

        slipper_fitter.save_placements(id=self.library.id, route_uuid=self.route_uuid)
        self.output_path: str = slipper_fitter.output_path

        # stats for output
        self.num_placed = slipper_fitter.num_placed
        self.num_successful = slipper_fitter.num_successful

        return self.placements

    def write_products_to_structured_output(self) -> str:
        """
        Writes a dataframe that contains structured synthesis data for downstream analysis tools.
        When placement_chunk_paths is set (chunked placement), builds output incrementally from chunk files (1-step only).
        """
        if self.placements is None and not getattr(self, 'placement_chunk_paths', None):
            self.logger.critical("Placements need to be run first before writing structured output.")
            return None

        if getattr(self, 'placement_chunk_paths', None) and self.placement_chunk_paths:
            if self.library.num_steps == 1:
                return self._write_structured_output_from_chunks()
            message = (
                "Chunked structured output is only supported for 1-step routes. "
                "Refusing to concatenate chunk files in memory for multi-step route."
            )
            self.logger.critical(message)
            raise NoStructuredOutput(message=message, route_uuid=self.route_uuid, inchi=self.library.id)

        placements: pd.DataFrame = self.placements
        structured_output_path: str = os.path.join(self.output_dir, f'{self.library.id}_{self.route_uuid}_structured_output.pkl.gz')
        products_files: List[str] = glob.glob(f"{self.output_dir}/extra/*{self.route_uuid}*products*.pkl*")
        product_dfs: Dict[int, pd.DataFrame] = self._load_products_dfs(products_files)
        structured_df = self._structure_products_for_structured_output(placements_df=placements,
                                                      product_dfs=product_dfs)
        structured_df.to_pickle(structured_output_path)
        self.logger.info(f"Saved structured output to {structured_output_path}")
        self.structured_output_path = structured_output_path
        self.check_scaffold_in_structured_output(structured_df, structured_output_path)
        return structured_output_path

    def _write_structured_output_from_chunks(self) -> str:
        """Build structured output by appending from placement chunk files (1-step, memory-safe)."""
        structured_output_path = os.path.join(
            self.output_dir,
            f'{self.library.id}_{self.route_uuid}_structured_output.csv'
        )
        base_compound_smiles = Chem.MolToSmiles(self.library.reaction.scaffold)
        first = True
        for path in self.placement_chunk_paths:
            chunk = self._load_chunk_dataframe(path)
            if chunk.empty:
                self.logger.warning(f"Chunk file had no readable rows and was skipped: {path}")
                continue
            chunk = self._collapse_interaction_columns(chunk)
            structured_chunk = self._structure_step_for_structured_output(self.library.num_steps, chunk)
            structured_chunk.insert(0, 'scaffold_smiles', base_compound_smiles)
            structured_chunk.to_csv(
                structured_output_path,
                mode='w' if first else 'a',
                header=first,
                index=False,
            )
            first = False
        self.logger.info(f"Saved chunked structured output to {structured_output_path}")
        self.structured_output_path = structured_output_path
        return structured_output_path

    @staticmethod
    def _coerce_sdf_value(value):
        if value is None:
            return None
        text = str(value).strip()
        if not text:
            return None
        lowered = text.lower()
        if lowered in {'none', 'null', 'nan'}:
            return None
        if lowered == 'true':
            return True
        if lowered == 'false':
            return False
        if text.startswith('{') or text.startswith('['):
            try:
                return json.loads(text)
            except Exception:
                return text
        try:
            if any(ch in text for ch in ['.', 'e', 'E']):
                return float(text)
            return int(text)
        except ValueError:
            return text

    def _load_chunk_dataframe(self, chunk_path: str) -> pd.DataFrame:
        if chunk_path.endswith('.sdf'):
            rows = []
            failed_records = 0
            try:
                supplier = Chem.SDMolSupplier(chunk_path, removeHs=False)
            except Exception as exc:
                self.logger.warning(f"Failed to open SDF chunk {chunk_path}: {exc}")
                return pd.DataFrame()

            try:
                for mol in supplier:
                    if mol is None:
                        failed_records += 1
                        continue
                    try:
                        row = {}
                        if mol.HasProp('_Name'):
                            row['name'] = mol.GetProp('_Name')
                        props = mol.GetPropsAsDict(includePrivate=False, includeComputed=False)
                        for key, value in props.items():
                            row[str(key)] = self._coerce_sdf_value(value)
                        rows.append(row)
                    except Exception:
                        failed_records += 1
                        continue
            except Exception as exc:
                self.logger.warning(f"Failed while reading SDF chunk {chunk_path}: {exc}")

            if failed_records > 0:
                self.logger.warning(
                    f"SDF chunk {chunk_path}: skipped {failed_records} unreadable/invalid records"
                )
            return pd.DataFrame(rows)

        return pd.read_pickle(chunk_path)

    def check_scaffold_in_structured_output(self, structured_df: pd.DataFrame, structured_output_path: str):
        """
        Checks if there is a scaffold in the scaffold names of the structured output.
        """
        if not any('scaffold' in name for name in structured_df[f'{self.library.num_steps}_product_name']):
            self.logger.warning("Scaffold was not found in the scaffold names of the structured output.")
            # raise NoScaffold(
            #     message=f"Scaffold was not found in the scaffold names of the structured output at {structured_output_path}."
            #             f"Most likely due to an incorrectly written SMIRKS.",
            #     route_uuid=self.route_uuid,
            #     inchi=self.library.id)

    def _load_products_dfs(self, products_files: List[str]) -> Dict[int, pd.DataFrame]:
        """
        Load the products dataframes from the files in the /extra directory and putting into dict where key is step.
        """
        product_dfs: Dict[int, pd.DataFrame] = {}
        for file in products_files:
            df = pd.read_pickle(file)
            if len(df) == 0:
                self.logger.info(
                    f"Empty dataframe found in {file}. Continuing with next file to structure outputs")
                continue
            step = df['step'].iloc[0]
            product_dfs[step] = df
        if len(product_dfs) != self.library.num_steps - 1:
            found_steps = list(product_dfs.keys())
            missing_steps = [step for step in range(1, self.library.num_steps) if step not in found_steps]
            self.logger.critical("Not all steps have findable products dataframes or non empty dataframes. "
                                 f"Missing steps: {missing_steps}")
            raise NoStructuredOutput(message=f"Not all steps have findable products dataframes or non empty dataframes. "
                                    f"Missing steps: {missing_steps}",
                            route_uuid=self.route_uuid,
                            inchi=self.library.id)
        return product_dfs

    def _collapse_interaction_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Collapse all interaction columns (tuple-named columns) into a single JSON column.
        This simplifies CSV structure and avoids column tracking complexity.
        
        Args:
            df: DataFrame with interaction columns
            
        Returns:
            DataFrame with interactions collapsed into 'interactions_json' column
        """
        df = df.copy()
        import json
        
        # Find all tuple-named columns (these are interaction columns from PLIP)
        interaction_cols = [c for c in df.columns if isinstance(c, tuple)]
        
        if not interaction_cols:
            # No tuple interaction columns. Preserve existing interactions_json when present.
            if 'interactions_json' not in df.columns:
                df['interactions_json'] = '{}'
            else:
                missing = df['interactions_json'].isna()
                df.loc[missing, 'interactions_json'] = '{}'
            return df
        
        self.logger.debug(f"Collapsing {len(interaction_cols)} interaction columns into JSON")
        
        # Create interactions_json column: dict mapping interaction tuple to value
        interactions_list = []
        row_dicts = df[interaction_cols].to_dict('records')
        for row in row_dicts:
            interactions_dict = {}
            for col in interaction_cols:
                value = row.get(col)
                if pd.notna(value) and value != 0:
                    # Convert tuple column name to string key for JSON
                    col_key = str(col)  # e.g., "('hbond', 'SER', 87)"
                    interactions_dict[col_key] = float(value) if pd.notna(value) else None
            interactions_list.append(json.dumps(interactions_dict) if interactions_dict else '{}')
        
        df['interactions_json'] = interactions_list
        
        # Drop the individual interaction columns
        df = df.drop(columns=interaction_cols)
        
        return df

    def _structure_products_for_structured_output(self,
                                      placements_df: pd.DataFrame,
                                      product_dfs: Dict[int, pd.DataFrame]) -> pd.DataFrame:
        """
        Structures the placements or products df for structured output.
        """
        # Collapse interaction columns in placements_df before structuring
        placements_df = self._collapse_interaction_columns(placements_df)
        
        structured_dfs: Dict[int, pd.DataFrame] = {}
        for step, products_df in product_dfs.items():
            structured_df_step: pd.DataFrame = self._structure_step_for_structured_output(step, products_df)
            structured_dfs[step] = structured_df_step
        structured_dfs[self.library.num_steps] = self._structure_step_for_structured_output(self.library.num_steps, placements_df)
        structured_df = self._put_structured_dfs_together(structured_dfs)
        return structured_df

    def calculate_inchi_similarity(self,
                                   smiles1: str,
                                   smiles2: str) -> int:
        mol1 = Chem.MolFromSmiles(smiles1)
        mol2 = Chem.MolFromSmiles(smiles2)
        # Check if either molecule failed to be created from the SMILES
        if mol1 is None or mol2 is None:
            return 0  # Indicating an error or non-comparability
        inchi1 = inchi.MolToInchi(mol1)
        inchi2 = inchi.MolToInchi(mol2)
        # Directly compare the InChI strings for equality
        similarity = 1 if inchi1 == inchi2 else 0
        return similarity

    # Function to find matches
    def find_matches(self,
                     row,  # row of current step
                     step,
                     df_previous_step: pd.DataFrame) -> List[str]:
        product_matches = None  # Store matching scaffold names
        for _, product_row in df_previous_step.iterrows():
            similarity = self.calculate_inchi_similarity(
                row[f'{step + 1}_r{row[f"{step + 1}_r_previous_product"]}_smiles'],
                product_row[f'{step}_product_smiles'])
            if similarity == 1:
                product_matches = product_row[f'{step}_product_name']
                break
        return product_matches

    def _put_structured_dfs_together(self,
                                structured_dfs: Dict[int, pd.DataFrame]) -> pd.DataFrame:
        """
        Puts the structured dataframes together by matching on each reaction scaffold to the correct previous step's reactant.
        """
        # get the last step's dataframe
        structured_df_step_last = structured_dfs[self.library.num_steps]
        for step in range(1, self.library.num_steps)[::-1]:  # iterate through the steps in reverse
            # get the step's dataframe
            structured_df_stepx = structured_dfs[step]
            # Find the matching scaffold names for the reactant in this new step
            structured_df_step_last[f'{step}_product_name'] = structured_df_step_last.apply(self.find_matches,
                                                                                  step=step,
                                                                                  df_previous_step=structured_df_stepx,
                                                                                  axis=1)
            # What happens if there are null scaffold names?... Still keep row with null scaffold name
            # Join on the scaffold names, has to be right merge because we only care about the products from the last step
            result_df = pd.merge(structured_df_stepx,
                                 structured_df_step_last,
                                 left_on=f'{step}_product_name',
                                 right_on=f'{step}_product_name',
                                 how='right')
            # Update the last step dataframe
            structured_df_step_last = result_df
        # add scaffold compound smiles as first column, get from Inchi Key
        base_compound_smiles: str = Chem.MolToSmiles(self.library.reaction.scaffold)
        structured_df_step_last.insert(0, 'scaffold_smiles', base_compound_smiles)
        return structured_df_step_last

    def _structure_step_for_structured_output(self,
                                  step: int,
                                  products_df: pd.DataFrame) -> pd.DataFrame:
        """
        Structures the products df for structured output.
        """
        # cut down the dataframe to those with num_atom_diff <= 15
        reaction: str = products_df['reaction'].iloc[0]
        r1_smiles: List[str] = products_df['r1_smiles'].tolist()
        r1_is_previous_product: bool = products_df['r1_is_previous_product'].iloc[0]
        try:
            r2_smiles: List[str] = products_df['r2_smiles'].tolist()
            r2_is_previous_product: bool = products_df['r2_is_previous_product'].iloc[0]
        except KeyError:
            r2_smiles: List[str] = [''] * len(products_df)
            r2_is_previous_product: bool = None
        # find which reactants were products of the previous step
        r_previous_product: int | None = self.which_reactant_was_previous_product(r1_is_previous_product,
                                                                                  r2_is_previous_product)
        product_smiles: List[str] = products_df['smiles'].tolist()
        product_names: List[str] = products_df['name'].tolist()
        try:
            flags: List[str] = products_df['flag'].tolist()
            # replace nan with None
            flags = [None if pd.isna(flag) else flag for flag in flags]
        except KeyError:
            flags: List[str | None] = [None] * len(products_df)
        single_reactant_elab: bool = products_df['single_reactant_elab'].iloc[0]
        # make structured output dataframe
        structured_df_step = pd.DataFrame({f'{step}_reaction': reaction,
                                      f'{step}_r1_smiles': r1_smiles,
                                      f'{step}_r2_smiles': r2_smiles,
                                      f'{step}_r_previous_product': r_previous_product,
                                      f'{step}_product_smiles': product_smiles,
                                      f'{step}_product_name': product_names,
                                      f'{step}_flag': flags,
                                      f'{step}_single_reactant_elab': single_reactant_elab})
        # variables for the last step
        if step == self.library.num_steps:
            num_atom_diff: List[int] = products_df['num_atom_diff'].tolist()
            stereoisomer: List[str] = products_df['stereoisomer'].tolist()
            error: List[str] = products_df['error'].tolist()
            delta_delta_G: List[float] = products_df['∆∆G'].tolist()
            delta_G_bound: List[float] = products_df['∆G_bound'].tolist()
            delta_G_unbound: List[float] = products_df['∆G_unbound'].tolist()
            comRMSD: List[float] = products_df['comRMSD'].tolist()
            regarded: List[bool] = products_df['regarded'].tolist()
            intra_geometry_pass: List[bool] = products_df['intra_geometry_pass'].tolist()
            path_to_mol: List[Optional[str]] = products_df['path_to_mol'].tolist()

            structured_df_step[f'{step}_num_atom_diff'] = num_atom_diff
            structured_df_step[f'{step}_stereoisomer'] = stereoisomer
            structured_df_step[f'error'] = error
            structured_df_step[f'∆∆G'] = delta_delta_G
            structured_df_step[f'∆G_bound'] = delta_G_bound
            structured_df_step[f'∆G_unbound'] = delta_G_unbound
            structured_df_step[f'comRMSD'] = comRMSD
            structured_df_step[f'regarded'] = regarded
            structured_df_step[f'path_to_mol'] = path_to_mol
            structured_df_step['template'] = self.template
            structured_df_step[f'intra_geometry_pass'] = intra_geometry_pass
            
            # Add interactions_json if available
            if 'interactions_json' in products_df.columns:
                interactions_json: List[str] = products_df['interactions_json'].tolist()
                structured_df_step['interactions_json'] = interactions_json
        return structured_df_step

    def which_reactant_was_previous_product(self,
                                            r1_is_previous_product: bool,
                                            r2_is_previous_product: bool) -> int | None:
        """
        Determine which reactant was the scaffold of the previous step.
        """
        if r1_is_previous_product:
            if r2_is_previous_product:
                self.logger.critical("Both reactants cannot be products of the previous step.")
                return None
            return 1
        elif r2_is_previous_product:
            return 2
        # what if both ?? don't throw error still work
        else:
            return None

    def _delete_file_or_directory(self, path):
        """
        Delete a file or directory at the given path.
        """
        try:
            if os.path.isfile(path) or os.path.islink(path):
                os.unlink(path)
                # print(f"Deleted file: {path}")
            elif os.path.isdir(path):
                shutil.rmtree(path)
                # print(f"Deleted directory: {path}")
        except Exception as e:
            self.logger.warning('Failed to delete %s. Reason: %s' % (path, e))

    def _should_delete_file(self, file, suffixes_to_keep):
        """
        Determine if a file should be deleted based on its suffix.
        """
        return not any(file.endswith(suffix) for suffix in suffixes_to_keep)

    def clean_up_placements(self):
        """
        This function is used to remove extra files that are generated by Fragmenstein.
        """
        self.logger.info("Cleaning up placement directory...")
        suffixes_to_keep = ['.minimised.json', '.minimised.mol', '.csv', '.pkl', '.pkl.gz', '.sdf']
        for root, dirs, files in os.walk(self.output_path):
            for file in files:
                if self._should_delete_file(file, suffixes_to_keep):
                    file_path = os.path.join(root, file)
                    self._delete_file_or_directory(file_path)

    def get_placements_df(self) -> pd.DataFrame | None:
        """
        This function is used to get the placements dataframe which is the merged df with the products.
        """
        if self.placements is not None:
            return self.placements
        # otherwise you're gonna have to build it from scratch by going through each file in the output dir
        # get products df
        if self.products is None:
            self.logger.critical("You need to set the products df first.")
            return None
        self.placements = get_placement_data(self.products, self.output_path, self.output_dir)
        return self.placements
