#!/usr/bin/env python3
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from rdkit import Chem

from syndirella.slipper.slipper_synthesizer.SlipperSynthesizer import SlipperSynthesizer


class _DummyReaction:
    def __init__(self):
        self.reaction_name = "DummyReaction"
        self.scaffold = Chem.MolFromSmiles("CCO")


class _DummyLibrary:
    def __init__(self):
        self.route_uuid = "route-uuid"
        self.current_step = 1
        self.num_steps = 1
        self.id = "LIBID"
        self.reaction = _DummyReaction()
        self.elab_single_reactant_int = None
        self.atom_diff_min = 0
        self.atom_diff_max = 999
        self.analogues_dataframes = {}


class TestSlipperSynthesizerMemoryModes(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.library = _DummyLibrary()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch.object(SlipperSynthesizer, "find_similarity_groups")
    @patch.object(SlipperSynthesizer, "calculate_fingerprints")
    def test_add_metadata_full_enumeration_uses_inchikey_fastpath(self, mock_calc_fp, mock_groups):
        synth = SlipperSynthesizer(
            library=self.library,
            output_dir=self.temp_dir,
            max_products=None,
            write_final_csv=False,
        )
        products = pd.DataFrame({
            "smiles": ["CCO", "CCN"],
            "num_atom_diff": [1, 2],
        })
        out = synth.add_metadata(products)
        self.assertIn("name", out.columns)
        self.assertTrue(out["name"].str.startswith("LIBID-route-uuid-").all())
        mock_calc_fp.assert_not_called()
        mock_groups.assert_not_called()

    def test_iter_reactant_combinations_yields_bounded_batches(self):
        synth = SlipperSynthesizer(
            library=self.library,
            output_dir=self.temp_dir,
            max_products=None,
            full_enum_reactant_chunk_size=2,
        )
        synth.analogue_columns = ["r1_match", "r2_match"]
        synth.analogues_dataframes_to_react = {
            "r1": pd.DataFrame({
                "r1_mol": [Chem.MolFromSmiles("CC"), Chem.MolFromSmiles("CCC"), Chem.MolFromSmiles("CCCC")],
                "r1_smiles": ["CC", "CCC", "CCCC"],
                "r1_match": [True, True, True],
            }),
            "r2": pd.DataFrame({
                "r2_mol": [Chem.MolFromSmiles("O"), Chem.MolFromSmiles("N")],
                "r2_smiles": ["O", "N"],
                "r2_match": [True, True],
            }),
        }
        batches = list(synth._iter_reactant_combinations())
        self.assertEqual(len(batches), 2)
        self.assertEqual(sum(len(b) for b in batches), 6)

    def test_save_products_respects_skip_final_csv(self):
        synth = SlipperSynthesizer(
            library=self.library,
            output_dir=self.temp_dir,
            max_products=None,
            write_final_csv=False,
        )
        synth.products = pd.DataFrame({
            "name": ["a"],
            "smiles": ["CCO"],
            "reaction": ["DummyReaction"],
            "step": [1],
            "total_steps": [1],
            "scaffold": ["LIBID-scaffold"],
            "route_uuid": ["route-uuid"],
            "single_reactant_elab": [False],
            "num_atom_diff": [1],
            "stereoisomer": [None],
        })
        synth.save_products()
        self.assertTrue(os.path.exists(synth.final_products_pkl_path))
        self.assertFalse(os.path.exists(synth.final_products_csv_path))


if __name__ == "__main__":
    unittest.main()
