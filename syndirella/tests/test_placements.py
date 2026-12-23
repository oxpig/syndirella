# python
import logging
import os
import shutil
import unittest
import tempfile
import pandas as pd
from unittest.mock import patch, MagicMock, mock_open
from rdkit import Chem
from rdkit.Chem import AllChem

from syndirella.slipper.SlipperFitter import SlipperFitter
from syndirella.utils.error import *


def _placed_mol(smiles: str = "CCO"):
    """A molecule carrying 3D coordinates, as a real placed pose does.

    Chem.MolFromSmiles on its own returns a molecule with no conformer, and
    _write_chunk_sdf rightly refuses to write a pose that has no coordinates
    (it counts those rows as skipped, and a chunk with nothing written raises
    PlacementError). Tests that stand in for placement results therefore have
    to supply an embedded molecule, not a bare SMILES parse.
    """
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=0xF00D)
    assert mol.GetNumConformers() >= 1
    return mol


def handle_file_path(user_path: str) -> str:
    if os.path.isabs(user_path):
        return user_path
    return os.path.abspath(os.path.join(os.getcwd(), user_path))


class TestSlipperFitterInitialization(unittest.TestCase):
    """Test SlipperFitter initialization and basic setup."""
    
    def setUp(self):
        self._original_cwd = os.getcwd()
        self.temp_dir = tempfile.mkdtemp()
        self.template_path = handle_file_path('syndirella/tests/inputs/test_inputs/templates/Ax0310a_apo-desolv.pdb')
        self.hits_path = handle_file_path('syndirella/tests/inputs/test_inputs/A71EV2A_combined.sdf')
        self.hits_names = ['A71EV2A-x0526_A_147_1_A71EV2A-x0526+A+147+1', 'A71EV2A-x0540_A_147_1_A71EV2A-x0540+A+147+1']
        self.output_dir = self.temp_dir
        self.test_id = 'test_id'
        self.route_uuid = 'test_uuid'

    def tearDown(self):
        # setup_Fragmenstein chdirs into its output path, so come
        # back before deleting it: a process whose cwd no longer
        # exists fails every later os.getcwd().
        try:
            os.chdir(self._original_cwd)
        except (AttributeError, OSError):
            pass
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_slipper_fitter_initialization(self):
        """Test basic SlipperFitter initialization."""
        slipper_fitter = SlipperFitter(
            template_path=self.template_path,
            hits_path=self.hits_path,
            hits_names=self.hits_names,
            output_dir=self.output_dir,
            id=self.test_id,
            route_uuid=self.route_uuid
        )
        
        self.assertEqual(slipper_fitter.template_path, self.template_path)
        self.assertEqual(slipper_fitter.hits_path, self.hits_path)
        self.assertEqual(slipper_fitter.hits_names, self.hits_names)
        self.assertEqual(slipper_fitter.output_dir, self.output_dir)
        self.assertEqual(slipper_fitter.id, self.test_id)
        self.assertEqual(slipper_fitter.route_uuid, self.route_uuid)
        self.assertEqual(slipper_fitter.atom_diff_min, 0)
        self.assertEqual(slipper_fitter.atom_diff_max, 10)
        self.assertEqual(slipper_fitter.n_cores, 8)
        self.assertEqual(slipper_fitter.timeout, 240)

    def test_slipper_fitter_n_cores_override(self):
        """Test that n_cores can be overridden (e.g. from --n_cores CLI)."""
        slipper_fitter = SlipperFitter(
            template_path=self.template_path,
            hits_path=self.hits_path,
            hits_names=self.hits_names,
            output_dir=self.output_dir,
        )
        self.assertEqual(slipper_fitter.n_cores, 8)
        slipper_fitter.n_cores = 4
        self.assertEqual(slipper_fitter.n_cores, 4)

    def test_slipper_fitter_initialization_with_scaffold_placements(self):
        """Test SlipperFitter initialization with scaffold placements."""
        scaffold_placements = {Chem.MolFromSmiles('CCO'): 'test_placement'}
        
        slipper_fitter = SlipperFitter(
            template_path=self.template_path,
            hits_path=self.hits_path,
            hits_names=self.hits_names,
            output_dir=self.output_dir,
            scaffold_placements=scaffold_placements
        )
        
        self.assertEqual(slipper_fitter.scaffold_placements, scaffold_placements)

    def test_slipper_fitter_initialization_defaults(self):
        """Test SlipperFitter initialization with default values."""
        slipper_fitter = SlipperFitter(
            template_path=self.template_path,
            hits_path=self.hits_path,
            hits_names=self.hits_names,
            output_dir=self.output_dir
        )
        
        self.assertIsNone(slipper_fitter.id)
        self.assertIsNone(slipper_fitter.route_uuid)
        self.assertIsNone(slipper_fitter.scaffold_placements)
        self.assertIsNone(slipper_fitter.final_products)
        self.assertIsNone(slipper_fitter.placements)
        self.assertIsNone(slipper_fitter.merged_placements)
        self.assertEqual(slipper_fitter.placement_reinit_lab_every_n_chunks, 1)
        self.assertTrue(slipper_fitter.placement_force_gc)
        self.assertTrue(slipper_fitter.placement_cleanup_temp_each_chunk)


class TestSlipperFitterHelperMethods(unittest.TestCase):
    """Test SlipperFitter helper methods."""
    
    def setUp(self):
        self._original_cwd = os.getcwd()
        self.temp_dir = tempfile.mkdtemp()
        self.template_path = handle_file_path('syndirella/tests/inputs/test_inputs/templates/Ax0310a_apo-desolv.pdb')
        self.hits_path = handle_file_path('syndirella/tests/inputs/test_inputs/A71EV2A_combined.sdf')
        self.hits_names = ['A71EV2A-x0526_A_147_1_A71EV2A-x0526+A+147+1', 'A71EV2A-x0540_A_147_1_A71EV2A-x0540+A+147+1']
        self.output_dir = self.temp_dir
        
        self.slipper_fitter = SlipperFitter(
            template_path=self.template_path,
            hits_path=self.hits_path,
            hits_names=self.hits_names,
            output_dir=self.output_dir
        )

    def tearDown(self):
        # setup_Fragmenstein chdirs into its output path, so come
        # back before deleting it: a process whose cwd no longer
        # exists fails every later os.getcwd().
        try:
            os.chdir(self._original_cwd)
        except (AttributeError, OSError):
            pass
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_print_diff(self):
        """Test _print_diff method."""
        orig_df = pd.DataFrame({'col1': [1, 2], 'col2': [3, 4]})
        input_df = pd.DataFrame({'col1': [1, 2], 'col2': [3, 5]})
        
        # This method should not raise any exceptions
        self.slipper_fitter._print_diff(orig_df, input_df, "test")

    @patch('syndirella.utils.fairy.generate_inchi_ID')
    def test_add_hits(self, mock_generate_id):
        """Test add_hits method."""
        mock_generate_id.return_value = 'test_id'
        
        input_df = pd.DataFrame({
            'compound_set': ['test1', 'test2'],
            'Long code': ['code1', 'code2'],
            'SMILES': ['CCO', 'CCCO']
        })
        
        result = self.slipper_fitter.add_hits(input_df)
        
        self.assertIsInstance(result, pd.DataFrame)
        self.assertIn('hits', result.columns)
        self.assertTrue(all(result['hits'].values))

    def test_prep_scaffold_input_df(self):
        """Test _prep_scaffold_input_df method."""
        scaffold = Chem.MolFromSmiles('O=C(NC1CC(C(F)(F)F)C1)c1cc2ccsc2[nH]1')
        scaffold_name = 'test_scaffold'
        
        result = self.slipper_fitter._prep_scaffold_input_df(scaffold, scaffold_name)
        
        self.assertIsInstance(result, pd.DataFrame)
        self.assertIn('hits', result.columns)
        self.assertTrue(all(result['hits'].values))


class TestSlipperFitterScaffoldChecking(unittest.TestCase):
    """Test SlipperFitter scaffold checking functionality."""
    
    def setUp(self):
        self._original_cwd = os.getcwd()
        self.temp_dir = tempfile.mkdtemp()
        self.template_path = handle_file_path('syndirella/tests/inputs/test_inputs/templates/Ax0310a_apo-desolv.pdb')
        self.hits_path = handle_file_path('syndirella/tests/inputs/test_inputs/A71EV2A_combined.sdf')
        self.hits_names = ['A71EV2A-x0526_A_147_1_A71EV2A-x0526+A+147+1', 'A71EV2A-x0540_A_147_1_A71EV2A-x0540+A+147+1']
        self.output_dir = self.temp_dir
        
        self.slipper_fitter = SlipperFitter(
            template_path=self.template_path,
            hits_path=self.hits_path,
            hits_names=self.hits_names,
            output_dir=self.output_dir
        )

    def tearDown(self):
        # setup_Fragmenstein chdirs into its output path, so come
        # back before deleting it: a process whose cwd no longer
        # exists fails every later os.getcwd().
        try:
            os.chdir(self._original_cwd)
        except (AttributeError, OSError):
            pass
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch.object(SlipperFitter, 'setup_Fragmenstein')
    @patch.object(SlipperFitter, '_place_scaffold')
    @patch.object(SlipperFitter, '_prep_scaffold_input_df')
    @patch('syndirella.utils.fairy.generate_inchi_ID')
    @patch('os.path.exists')
    def test_check_scaffold_success(self, mock_exists, mock_generate_id, mock_prep_df, mock_place, mock_setup):
        """Test successful scaffold checking."""
        # Mock setup
        mock_generate_id.return_value = 'test_id'
        mock_prep_df.return_value = pd.DataFrame({'hits': [True]})
        mock_lab = MagicMock()
        mock_setup.return_value = mock_lab
        mock_place.return_value = (
            Chem.MolFromSmiles('O=C(NC1CC(C(F)(F)F)C1)c1cc2ccsc2[nH]1'),
            pd.DataFrame([{'name': 'test_scaffold', '∆∆G': 0.0}]),
        )
        mock_exists.return_value = True
        
        scaffold = Chem.MolFromSmiles('O=C(NC1CC(C(F)(F)F)C1)c1cc2ccsc2[nH]1')
        scaffold_name = 'test_scaffold'
        scaffold_place_num = 3
        
        path_result, _df = self.slipper_fitter.check_scaffold(scaffold, scaffold_name, scaffold_place_num)
        
        self.assertIsNotNone(path_result)
        mock_setup.assert_called_once()
        mock_place.assert_called_once()

    @patch.object(SlipperFitter, 'setup_Fragmenstein')
    @patch.object(SlipperFitter, '_place_scaffold')
    @patch.object(SlipperFitter, '_prep_scaffold_input_df')
    @patch('syndirella.utils.fairy.generate_inchi_ID')
    @patch('os.path.exists')
    def test_check_scaffold_failure(self, mock_exists, mock_generate_id, mock_prep_df, mock_place, mock_setup):
        """Test failed scaffold checking."""
        # Mock setup
        mock_generate_id.return_value = 'test_id'
        mock_prep_df.return_value = pd.DataFrame({'hits': [True]})
        mock_lab = MagicMock()
        mock_setup.return_value = mock_lab
        mock_place.return_value = (None, None)  # Placement failed
        mock_exists.return_value = False
        
        scaffold = Chem.MolFromSmiles('O=C(NC1CC(C(F)(F)F)C1)c1cc2ccsc2[nH]1')
        scaffold_name = 'test_scaffold'
        scaffold_place_num = 1  # Only one attempt to avoid multiple calls
        
        path_result, _df = self.slipper_fitter.check_scaffold(scaffold, scaffold_name, scaffold_place_num)
        
        self.assertIsNone(path_result)
        mock_setup.assert_called_once()
        mock_place.assert_called_once()

    @patch.object(SlipperFitter, 'setup_Fragmenstein')
    @patch.object(SlipperFitter, '_place_scaffold')
    @patch.object(SlipperFitter, '_prep_scaffold_input_df')
    @patch('syndirella.utils.fairy.generate_inchi_ID')
    def test_check_scaffold_invalid_input_df(self, mock_generate_id, mock_prep_df, mock_place, mock_setup):
        """Test scaffold checking with invalid input dataframe."""
        # Mock setup with invalid dataframe (no hits)
        mock_generate_id.return_value = 'test_id'
        mock_prep_df.return_value = pd.DataFrame({'hits': [False]})
        
        scaffold = Chem.MolFromSmiles('O=C(NC1CC(C(F)(F)F)C1)c1cc2ccsc2[nH]1')
        scaffold_name = 'test_scaffold'
        scaffold_place_num = 3
        
        with self.assertRaises(AssertionError):
            self.slipper_fitter.check_scaffold(scaffold, scaffold_name, scaffold_place_num)


class TestSlipperFitterPlacementMethods(unittest.TestCase):
    """Test SlipperFitter placement-related methods."""
    
    def setUp(self):
        self._original_cwd = os.getcwd()
        self.temp_dir = tempfile.mkdtemp()
        self.template_path = handle_file_path('syndirella/tests/inputs/test_inputs/templates/Ax0310a_apo-desolv.pdb')
        self.hits_path = handle_file_path('syndirella/tests/inputs/test_inputs/A71EV2A_combined.sdf')
        self.hits_names = ['A71EV2A-x0526_A_147_1_A71EV2A-x0526+A+147+1', 'A71EV2A-x0540_A_147_1_A71EV2A-x0540+A+147+1']
        self.output_dir = self.temp_dir
        
        self.slipper_fitter = SlipperFitter(
            template_path=self.template_path,
            hits_path=self.hits_path,
            hits_names=self.hits_names,
            output_dir=self.output_dir
        )

    def tearDown(self):
        # setup_Fragmenstein chdirs into its output path, so come
        # back before deleting it: a process whose cwd no longer
        # exists fails every later os.getcwd().
        try:
            os.chdir(self._original_cwd)
        except (AttributeError, OSError):
            pass
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch.object(SlipperFitter, 'setup_Fragmenstein')
    @patch.object(SlipperFitter, '_place_scaffold')
    def test_place_scaffold(self, mock_place, mock_setup):
        """Test _place_scaffold method."""
        mock_lab = MagicMock()
        mock_setup.return_value = mock_lab
        mock_mol = Chem.MolFromSmiles('O=C(NC1CC(C(F)(F)F)C1)c1cc2ccsc2[nH]1')
        mock_place.return_value = (mock_mol, pd.DataFrame([{'name': 'test', '∆∆G': 0.0}]))
        
        input_df = pd.DataFrame({
            'compound_set': ['test1'],
            'Long code': ['code1'],
            'SMILES': ['CCO'],
            'hits': [True]
        })
        
        mol_result, df_result = self.slipper_fitter._place_scaffold(mock_lab, input_df)
        
        self.assertIsInstance(mol_result, Chem.Mol)
        self.assertIsInstance(df_result, pd.DataFrame)

    def test_check_intra_geom_flatness_results(self):
        """Test _check_intra_geom_flatness_results method."""
        geometries = {
            'results': {
                'bond_lengths_within_bounds': True,
                'bond_angles_within_bounds': True,
                'no_internal_clash': True
            }
        }
        flat_results = {
            'results': {
                'flatness_passes': True
            }
        }
        
        result = self.slipper_fitter._check_intra_geom_flatness_results(geometries, flat_results)
        
        self.assertIsInstance(result, bool)

    @patch('builtins.open', new_callable=mock_open, read_data="test content")
    def test_setup_Fragmenstein(self, mock_file):
        """Test setup_Fragmenstein method."""
        output_path = os.path.join(self.temp_dir, 'test_output')
        
        result = self.slipper_fitter.setup_Fragmenstein(output_path)
        
        # The result should be a Laboratory object
        from fragmenstein import Laboratory
        self.assertIsInstance(result, Laboratory)

    def test_setup_Fragmenstein_wictor_sets_laboratory_victor(self):
        """setup_Fragmenstein with use_pyrosetta=False (default) should set Laboratory.Victor to Wictor."""
        from fragmenstein import Laboratory, Wictor
        original_cwd = os.getcwd()
        try:
            output_path = os.path.join(self.temp_dir, 'test_wictor')
            template_path = os.path.abspath(self.template_path)
            fitter = SlipperFitter(
                template_path=template_path,
                hits_path=self.hits_path,
                hits_names=self.hits_names,
                output_dir=self.output_dir,
                use_pyrosetta=False,
            )
            fitter.setup_Fragmenstein(output_path)
            self.assertIs(Laboratory.Victor, Wictor,
                          "Laboratory.Victor should be Wictor when use_pyrosetta=False")
        finally:
            os.chdir(original_cwd)

    def test_setup_Fragmenstein_victor_sets_laboratory_victor(self):
        """setup_Fragmenstein with use_pyrosetta=True should set Laboratory.Victor to Victor."""
        from fragmenstein import Laboratory, Victor
        original_cwd = os.getcwd()
        try:
            output_path = os.path.join(self.temp_dir, 'test_victor')
            template_path = os.path.abspath(self.template_path)
            fitter = SlipperFitter(
                template_path=template_path,
                hits_path=self.hits_path,
                hits_names=self.hits_names,
                output_dir=self.output_dir,
                use_pyrosetta=True,
            )
            fitter.setup_Fragmenstein(output_path)
            self.assertIs(Laboratory.Victor, Victor,
                          "Laboratory.Victor should be Victor when use_pyrosetta=True")
        finally:
            os.chdir(original_cwd)


class TestSlipperFitterFormattingMethods(unittest.TestCase):
    """Test SlipperFitter formatting and output methods."""
    
    def setUp(self):
        self._original_cwd = os.getcwd()
        self.temp_dir = tempfile.mkdtemp()
        self.template_path = handle_file_path('syndirella/tests/inputs/test_inputs/templates/Ax0310a_apo-desolv.pdb')
        self.hits_path = handle_file_path('syndirella/tests/inputs/test_inputs/A71EV2A_combined.sdf')
        self.hits_names = ['A71EV2A-x0526_A_147_1_A71EV2A-x0526+A+147+1', 'A71EV2A-x0540_A_147_1_A71EV2A-x0540+A+147+1']
        self.output_dir = self.temp_dir
        
        self.slipper_fitter = SlipperFitter(
            template_path=self.template_path,
            hits_path=self.hits_path,
            hits_names=self.hits_names,
            output_dir=self.output_dir
        )

    def tearDown(self):
        # setup_Fragmenstein chdirs into its output path, so come
        # back before deleting it: a process whose cwd no longer
        # exists fails every later os.getcwd().
        try:
            os.chdir(self._original_cwd)
        except (AttributeError, OSError):
            pass
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_fix_intxns(self):
        """Test fix_intxns method."""
        # Create a mock placements dataframe
        self.slipper_fitter.placements = pd.DataFrame({
            'compound_set': ['test1'],
            'Long code': ['code1'],
            'SMILES': ['CCO'],
            'hits': [True]
        })
        
        # This method should not raise any exceptions
        self.slipper_fitter.fix_intxns()

    def test_merge_placements(self):
        """Test merge_placements method."""
        # Create mock placements dataframes
        self.slipper_fitter.placements = pd.DataFrame({
            'compound_set': ['test1'],
            'Long code': ['code1'],
            'SMILES': ['CCO'],
            'hits': [True],
            'name': ['test1']
        })
        
        self.slipper_fitter.final_products = pd.DataFrame({
            'compound_set': ['test1'],
            'Long code': ['code1'],
            'SMILES': ['CCO'],
            'name': ['test1']
        })
        
        result = self.slipper_fitter.merge_placements()
        
        self.assertIsInstance(result, pd.DataFrame)


class TestSlipperFitterIntegration(unittest.TestCase):
    """Test SlipperFitter integration functionality."""
    
    def setUp(self):
        self._original_cwd = os.getcwd()
        self.temp_dir = tempfile.mkdtemp()
        self.template_path = handle_file_path('syndirella/tests/inputs/test_inputs/templates/Ax0310a_apo-desolv.pdb')
        self.hits_path = handle_file_path('syndirella/tests/inputs/test_inputs/A71EV2A_combined.sdf')
        self.hits_names = ['A71EV2A-x0526_A_147_1_A71EV2A-x0526+A+147+1', 'A71EV2A-x0540_A_147_1_A71EV2A-x0540+A+147+1']
        self.output_dir = self.temp_dir
        
        self.slipper_fitter = SlipperFitter(
            template_path=self.template_path,
            hits_path=self.hits_path,
            hits_names=self.hits_names,
            output_dir=self.output_dir
        )

    def tearDown(self):
        # setup_Fragmenstein chdirs into its output path, so come
        # back before deleting it: a process whose cwd no longer
        # exists fails every later os.getcwd().
        try:
            os.chdir(self._original_cwd)
        except (AttributeError, OSError):
            pass
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_prep_products_no_truncation_when_batch_num_none(self):
        """When batch_num is None (e.g. place_full_enumeration), prep_products should not truncate."""
        self.slipper_fitter.final_products = pd.DataFrame({
            'name': [f'prod_{i}' for i in range(15000)],
            'smiles': ['CCO'] * 15000,
            'num_atom_diff': [5] * 15000,
        })
        self.slipper_fitter.batch_num = None
        self.slipper_fitter.atom_diff_min = 0
        self.slipper_fitter.atom_diff_max = 10
        result = self.slipper_fitter.prep_products()
        self.assertEqual(len(result), 15000)

    def test_prep_products_expand_isomers_flattens_smiles(self):
        """When expand_isomers=True, output SMILES should be non-isomeric."""
        self.slipper_fitter.final_products = pd.DataFrame({
            'name': ['prod_1'],
            'smiles': ['C[C@H](O)Cl'],
            'num_atom_diff': [5],
        })
        self.slipper_fitter.batch_num = None
        self.slipper_fitter.atom_diff_min = 0
        self.slipper_fitter.atom_diff_max = 10
        self.slipper_fitter.expand_isomers = True
        result = self.slipper_fitter.prep_products()
        self.assertEqual(result.iloc[0]['smiles'], 'CC(O)Cl')

    def test_prep_products_expand_isomers_invalid_smiles_raises(self):
        """Invalid SMILES should fail fast when flattening before placement."""
        self.slipper_fitter.final_products = pd.DataFrame({
            'name': ['prod_1'],
            'smiles': ['not_a_smiles'],
            'num_atom_diff': [5],
        })
        self.slipper_fitter.batch_num = None
        self.slipper_fitter.atom_diff_min = 0
        self.slipper_fitter.atom_diff_max = 10
        self.slipper_fitter.expand_isomers = True
        with self.assertRaises(PlacementError):
            self.slipper_fitter.prep_products()

    @patch.object(SlipperFitter, '_fit_products_chunked')
    @patch.object(SlipperFitter, 'prep_products')
    def test_fit_products_uses_chunked_path_when_chunk_size_set(self, mock_prep, mock_chunked):
        """When placement_chunk_size is set and product count exceeds it, use chunked placement."""
        mock_prep.return_value = pd.DataFrame({'name': [f'p{i}' for i in range(5)], 'smiles': ['CCO'] * 5})
        self.slipper_fitter.placement_chunk_size = 2
        self.slipper_fitter.final_products = mock_prep.return_value
        mock_chunked.return_value = pd.DataFrame()
        result = self.slipper_fitter.fit_products()
        mock_chunked.assert_called_once()
        call_df = mock_chunked.call_args[0][0]
        self.assertEqual(len(call_df), 5)
        self.assertIsInstance(result, pd.DataFrame)
        self.assertTrue(result.empty)

    @patch.object(SlipperFitter, '_cleanup_plip_temp_pdb_files')
    @patch.object(SlipperFitter, '_cleanup_holo_pdb_files')
    @patch.object(SlipperFitter, '_cleanup_after_chunk')
    @patch.object(SlipperFitter, 'merge_placements')
    @patch.object(SlipperFitter, 'format_placements')
    @patch.object(SlipperFitter, 'check_intra_geometry')
    @patch.object(SlipperFitter, '_place_products_with_lab')
    @patch.object(SlipperFitter, 'setup_Fragmenstein')
    def test_fit_products_chunked_resume_skips_existing_chunks(self, mock_setup, mock_place, mock_check,
                                                              mock_format, mock_merge, mock_cleanup_after_chunk,
                                                              mock_cleanup_holo, mock_cleanup_plip):
        """With placement_resume=True and two existing chunk files, only the third chunk is placed."""
        # Two existing chunk files (chunk 0 and 1)
        for i in (0, 1):
            chunk_path = os.path.join(self.temp_dir, f"placements_chunk_{i:04d}.sdf")
            with open(chunk_path, "w") as handle:
                handle.write("\n")
        mock_lab = MagicMock()
        mock_setup.return_value = mock_lab
        mock_place.return_value = pd.DataFrame({
            'name': ['p4'],
            'smiles': ['CCO'],
            'minimized_mol': [_placed_mol()],
            'intra_geometry_pass': [True],
        })
        mock_check.return_value = mock_place.return_value.copy()
        mock_merge.return_value = pd.DataFrame({'name': ['p4'], 'smiles': ['CCO']})
        input_df = pd.DataFrame({'name': [f'p{j}' for j in range(5)], 'smiles': ['CCO'] * 5})
        self.slipper_fitter.final_products = input_df
        self.slipper_fitter.placement_chunk_size = 2
        self.slipper_fitter.placement_resume = True
        result = self.slipper_fitter._fit_products_chunked(input_df)
        # Should place only one chunk (indices 4:5, length 1)
        self.assertEqual(mock_place.call_count, 1)
        call_df = mock_place.call_args[0][0]
        self.assertEqual(len(call_df), 1)
        self.assertEqual(call_df.iloc[0]['name'], 'p4')
        self.assertEqual(len(self.slipper_fitter.placement_chunk_paths), 3)
        self.assertEqual(mock_cleanup_after_chunk.call_count, 1)
        self.assertTrue(result.empty)

    @patch.object(SlipperFitter, '_cleanup_after_chunk')
    @patch.object(SlipperFitter, 'merge_placements')
    @patch.object(SlipperFitter, 'format_placements')
    @patch.object(SlipperFitter, '_place_products_with_lab')
    @patch.object(SlipperFitter, 'setup_Fragmenstein')
    def test_fit_products_chunked_reinitializes_lab_by_policy(self, mock_setup, mock_place, mock_format,
                                                              mock_merge, mock_cleanup_after_chunk):
        """Lab should be reinitialized based on placement_reinit_lab_every_n_chunks policy."""
        mock_setup.return_value = MagicMock()
        mock_place.return_value = pd.DataFrame({
            'name': ['p'],
            'smiles': ['CCO'],
            'intra_geometry_pass': [True],
            'minimized_mol': [_placed_mol()],
        })
        mock_merge.return_value = pd.DataFrame({'name': ['p'], 'smiles': ['CCO']})
        input_df = pd.DataFrame({'name': [f'p{j}' for j in range(5)], 'smiles': ['CCO'] * 5})
        self.slipper_fitter.final_products = input_df
        self.slipper_fitter.placement_chunk_size = 2
        self.slipper_fitter.placement_reinit_lab_every_n_chunks = 2
        self.slipper_fitter.skip_pose_filtering = True
        result = self.slipper_fitter._fit_products_chunked(input_df)
        self.assertTrue(result.empty)
        # chunks: 3 => setup called on chunk 1 and chunk 3
        self.assertEqual(mock_setup.call_count, 2)
        self.assertEqual(mock_cleanup_after_chunk.call_count, 3)

    @patch.object(SlipperFitter, '_cleanup_after_chunk')
    @patch.object(SlipperFitter, 'merge_placements')
    @patch.object(SlipperFitter, 'format_placements')
    @patch.object(SlipperFitter, 'check_intra_geometry')
    @patch.object(SlipperFitter, '_place_products_with_lab')
    @patch.object(SlipperFitter, 'setup_Fragmenstein')
    def test_fit_products_chunked_ignores_existing_fragmenstein_artifacts_for_resume(self, mock_setup, mock_place,
                                                                                     mock_check, mock_format,
                                                                                     mock_merge, mock_cleanup_after_chunk):
        """
        Resume logic should ignore existing per-compound Fragmenstein output artifacts and
        only use placements_chunk_*.sdf files as checkpoints.
        """
        # Simulate stale per-compound artifacts from a previous interrupted run.
        product_dir = os.path.join(self.temp_dir, "LIB-route-pair1-reagent_1_reagent_1")
        os.makedirs(product_dir, exist_ok=True)
        with open(os.path.join(product_dir, "LIB-route-pair1-reagent_1_reagent_1.minimised.json"), "w") as f:
            f.write("{}")
        with open(os.path.join(product_dir, "LIB-route-pair1-reagent_1_reagent_1.minimised.mol"), "w") as f:
            f.write("")

        # No placements_chunk_*.sdf exists, so resume should start at chunk 1.
        mock_setup.return_value = MagicMock()
        mock_place.return_value = pd.DataFrame({
            'name': ['p0'],
            'smiles': ['CCO'],
            'intra_geometry_pass': [True],
            'minimized_mol': [_placed_mol()],
        })
        mock_merge.return_value = pd.DataFrame({'name': ['p0'], 'smiles': ['CCO']})
        input_df = pd.DataFrame({'name': [f'p{j}' for j in range(3)], 'smiles': ['CCO'] * 3})
        self.slipper_fitter.final_products = input_df
        self.slipper_fitter.placement_chunk_size = 2
        self.slipper_fitter.placement_resume = True
        self.slipper_fitter.skip_pose_filtering = True

        result = self.slipper_fitter._fit_products_chunked(input_df)

        self.assertTrue(result.empty)
        # Two chunks for 3 rows at chunk_size=2
        self.assertEqual(mock_place.call_count, 2)
        first_chunk_df = mock_place.call_args_list[0][0][0]
        self.assertEqual(len(first_chunk_df), 2)
        self.assertEqual(first_chunk_df.iloc[0]['name'], 'p0')
        self.assertEqual(len(self.slipper_fitter.placement_chunk_paths), 2)
        # Ensure chunk files were written despite pre-existing artifact directory.
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "placements_chunk_0000.sdf")))
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "placements_chunk_0001.sdf")))
        self.assertEqual(mock_cleanup_after_chunk.call_count, 2)

    @patch.object(SlipperFitter, 'prep_products')
    @patch.object(SlipperFitter, 'place_products')
    @patch.object(SlipperFitter, 'check_intra_geometry')
    @patch.object(SlipperFitter, 'format_placements')
    @patch.object(SlipperFitter, 'merge_placements')
    def test_fit_products(self, mock_merge, mock_format, mock_check, mock_place, mock_prep):
        """Test the main fit_products method."""
        # Mock all the component methods
        mock_prep.return_value = pd.DataFrame({'test': ['data']})
        mock_place.return_value = pd.DataFrame({'test': ['data']})
        mock_check.return_value = pd.DataFrame({'test': ['data']})
        mock_merge.return_value = pd.DataFrame({'test': ['data']})
        
        result = self.slipper_fitter.fit_products()
        
        self.assertIsInstance(result, pd.DataFrame)
        mock_prep.assert_called_once()
        mock_place.assert_called_once()
        mock_check.assert_called_once()
        mock_format.assert_called_once()
        mock_merge.assert_called_once()

    @patch('os.path.exists')
    @patch('builtins.open', new_callable=mock_open, read_data='{"mRMSD": 1.5, "∆∆G": -2.0, "comRMSD": 1.0, "∆G": -1.5}')
    def test_get_scaffold_check_values(self, mock_file, mock_exists):
        """Test get_scaffold_check_values method."""
        mock_exists.return_value = True
        
        scaffold_path = os.path.join(self.temp_dir, 'test_scaffold.mol')
        
        result = self.slipper_fitter.get_scaffold_check_values(scaffold_path)
        
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 4)


if __name__ == '__main__':
    unittest.main()
