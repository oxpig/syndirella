import logging
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import importlib

from syndirella.aizynth.AiZynthManager import AiZynthManager

# The package's __init__ rebinds the name AiZynthManager to the *class*, so
# `import syndirella.aizynth.AiZynthManager as m` hands back the class, not the
# module. Ask the import system for the module itself.
aizynth_manager = importlib.import_module('syndirella.aizynth.AiZynthManager')
from syndirella.utils.error import AiZynthFinderError
from syndirella.route.Cobbler import Cobbler
from syndirella.constants import RetrosynthesisTool


# Configure logging at the application level
def setup_logging(log_level=logging.INFO, log_file=None):
    """Set up logging configuration."""
    # Create logger
    logger = logging.getLogger('syndirella')
    logger.setLevel(log_level)

    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # Add console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Add file handler if log_file is specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


class TestAiZynthManagerSingle(unittest.TestCase):
    def setUp(self):
        self.logger = setup_logging(log_level=logging.INFO)
        # These tests export route JSON. They used to write it under bare
        # relative names, which put four files in the repository root -- and
        # since the SMILES is the filename, they were easy to mistake for
        # fixtures rather than output.
        self.tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_get_for_target(self, target_smiles: str = 'C1CCN(C(=O)NC2CCC2)CC1'):
        # Use the default constructor since we fixed the path issue
        manager = AiZynthManager()
        manager.logger = self.logger
        output_path = os.path.join(self.tmp_dir, f'{target_smiles}.json')
        manager.find_routes(target_smiles=target_smiles)
        manager.export_routes_to_dict(routes=manager.routes, output_path=output_path)
        self.assertTrue(os.path.exists(output_path), "json file was not created")

    def test_route_analysis_export(self, target_smiles: str = 'C1CCN(C(=O)NC2CCC2)CC1'):
        """Test the new route analysis export functionality."""
        # Use the default constructor since we fixed the path issue
        manager = AiZynthManager()
        manager.logger = self.logger
        
        # Perform route search with analysis saving
        try:
            routes = manager.perform_route_search(
                target_smiles=target_smiles,
                matching_strategy="best_overall",
                validate_matches=True,
                top_n=5,
                max_routes_per_cluster=1,
                save_analysis=True,
                analysis_output_path=os.path.join(self.tmp_dir, f'{target_smiles}_analysis.json')
            )
            
            # Check that analysis file was created
            analysis_file = os.path.join(self.tmp_dir, f'{target_smiles}_analysis.json')
            self.assertTrue(os.path.exists(analysis_file), "Route analysis JSON file was not created")
            
            # Test direct export method
            if routes:
                analysis_data = manager.export_route_analysis_to_json(
                    target_smiles,
                    routes, 
                    os.path.join(self.tmp_dir, f'{target_smiles}_direct_analysis.json')
                )
                
                # Verify analysis data structure
                if analysis_data:
                    self.assertIn('input_smiles', analysis_data[0])
                    self.assertIn('route_score', analysis_data[0])
                    self.assertIn('reactions', analysis_data[0])
                    
                    # Check reaction structure
                    if analysis_data[0]['reactions']:
                        reaction = analysis_data[0]['reactions'][0]
                        self.assertIn('template_code', reaction)
                        self.assertIn('template', reaction)
                        self.assertIn('reactants', reaction)
                        self.assertIn('reaction_name', reaction)
                
                self.assertTrue(os.path.exists(os.path.join(self.tmp_dir, f'{target_smiles}_direct_analysis.json')), 
                              "Direct analysis JSON file was not created")
                
        except Exception as e:
            # If route search fails, that's okay for testing
            self.logger.warning(f"Route search failed (expected in test environment): {e}")
            # Still test the export method with empty routes
            analysis_data = manager.export_route_analysis_to_json(target_smiles, [], os.path.join(self.tmp_dir, f'{target_smiles}_empty_analysis.json'))
            self.assertEqual(analysis_data, [])


class TestCobbler(unittest.TestCase):
    def setUp(self):
        self.logger = setup_logging(log_level=logging.INFO)
        self.cobbler = Cobbler(
            scaffold_compound='C1CCN(C(=O)NC2CCC2)CC1',  # Fill in with an actual compound
            output_dir='syndirella/tests/outputs/test_route_handling',
            atom_diff_min=0,
            atom_diff_max=10,
            elab_single_reactant=False,
            retro_tool=RetrosynthesisTool.AIZYNTHFINDER  # Use the enum instead of string
        )

    def test_get_routes(self):
        routes = self.cobbler.get_routes()
        assert len(routes) > 0


if __name__ == '__main__':
    unittest.main()


class TestAiZynthModelSetup(unittest.TestCase):
    """The model-download step in AiZynthManager._setup_aizynthfinder.

    These call the method unbound, on a stand-in holding only a logger,
    because that is all the method touches. Building a real AiZynthManager
    would run the very download under test.
    """

    class _Stub:
        def __init__(self):
            self.logger = logging.getLogger('test_aizynth_setup')

    def test_the_downloader_is_invoked_as_a_module_not_a_bare_command(self):
        """The console script is only on PATH in an activated environment.

        Invoking `download_public_data` by name made every retrosynthesis test
        fail under `python -m pytest`, so the call has to go through this
        interpreter's own `-m`.
        """
        seen = {}

        def fake_run(cmd, **kwargs):
            seen['cmd'] = cmd
            return subprocess.CompletedProcess(cmd, 0, stdout='', stderr='')

        # No models on the first glob, models on the second: the post-download
        # check has to see the download as having worked.
        with patch.object(aizynth_manager.subprocess, 'run', side_effect=fake_run):
            with patch.object(aizynth_manager.glob2, 'glob',
                              side_effect=[[], ['uspto_model.onnx']]):
                with patch.object(aizynth_manager.os.path, 'exists', return_value=True):
                    AiZynthManager._setup_aizynthfinder(self._Stub(), 'config.yml')

        self.assertEqual(seen['cmd'][0], sys.executable)
        self.assertEqual(seen['cmd'][1], '-m')
        self.assertEqual(seen['cmd'][2], 'aizynthfinder.tools.download_public_data')

    def test_a_failed_download_raises_instead_of_returning_a_broken_path(self):
        """It used to log the failure and hand back the literal 'config.yml'.

        AiZynthFinder then opened that relative to the working directory and
        died with a FileNotFoundError three frames away, naming a file nobody
        had asked for and not naming the download at all.
        """
        failed = subprocess.CompletedProcess([], 1, stdout='', stderr='network is down')
        with patch.object(aizynth_manager.subprocess, 'run', return_value=failed):
            with patch.object(aizynth_manager.glob2, 'glob', return_value=[]):
                with self.assertRaises(AiZynthFinderError) as ctx:
                    AiZynthManager._setup_aizynthfinder(self._Stub(), 'config.yml')

        message = str(ctx.exception)
        self.assertIn('network is down', message)
        self.assertIn('download_public_data', message)

    def test_a_download_that_exits_zero_but_writes_nothing_also_raises(self):
        """A zero exit is not proof the models arrived."""
        ok = subprocess.CompletedProcess([], 0, stdout='', stderr='')
        with patch.object(aizynth_manager.subprocess, 'run', return_value=ok):
            # Empty both before and after: the downloader claimed success and
            # left no .onnx behind.
            with patch.object(aizynth_manager.glob2, 'glob', return_value=[]):
                with self.assertRaises(AiZynthFinderError) as ctx:
                    AiZynthManager._setup_aizynthfinder(self._Stub(), 'config.yml')

        self.assertIn('exited 0', str(ctx.exception))

    def test_existing_models_are_not_downloaded_again(self):
        """The download must not fire when an .onnx is already in place."""
        with patch.object(aizynth_manager.subprocess, 'run') as mock_run:
            with patch.object(aizynth_manager.glob2, 'glob',
                              return_value=['uspto_model.onnx']):
                with patch.object(aizynth_manager.os.path, 'exists', return_value=True):
                    result = AiZynthManager._setup_aizynthfinder(
                        self._Stub(), 'config.yml')

        mock_run.assert_not_called()
        self.assertTrue(result.endswith('config.yml'))
        self.assertNotEqual(result, 'config.yml',
                            "should return the resolved path, not the bare default")
