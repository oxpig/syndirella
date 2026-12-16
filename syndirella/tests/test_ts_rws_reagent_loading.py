#!/usr/bin/env python3
"""Unit tests for TS/RWS reagent file loading compatibility."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from syndirella.sampling_methods.ts_rws.ts_main import _load_reagents_from_files


class TestTSRWSReagentLoading(unittest.TestCase):
    def test_supports_surrogate_style_schema_with_r1_r2_filenames(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            r1_path = td_path / "candmatch_heavyatoms_desc_r1.pkl.gz"
            r2_path = td_path / "candmatch_heavyatoms_desc_r2.pkl.gz"

            pd.DataFrame(
                {
                    "name": ["a", "b"],
                    "smiles": ["CC", "CCC"],
                }
            ).to_pickle(r1_path)
            pd.DataFrame(
                {
                    "name": ["c", "d"],
                    "smiles": ["CCO", "CCN"],
                }
            ).to_pickle(r2_path)

            result = _load_reagents_from_files([str(r1_path), str(r2_path)], "Amidation")
            self.assertIsNotNone(result)
            reagent_dataframes, _ = result

            self.assertEqual(sorted(reagent_dataframes.keys()), [1, 2])
            self.assertIn("r1_smiles", reagent_dataframes[1].columns)
            self.assertIn("r2_smiles", reagent_dataframes[2].columns)
            self.assertIn("r1_Amidation", reagent_dataframes[1].columns)
            self.assertIn("r2_Amidation", reagent_dataframes[2].columns)
            self.assertTrue(bool(reagent_dataframes[1]["r1_Amidation"].all()))
            self.assertTrue(bool(reagent_dataframes[2]["r2_Amidation"].all()))

    def test_raises_on_filename_without_reactant_index(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bad_path = td_path / "candmatch_left.pkl.gz"
            pd.DataFrame({"name": ["a"], "smiles": ["CC"]}).to_pickle(bad_path)

            with self.assertRaises(ValueError):
                _load_reagents_from_files([str(bad_path)], "Amidation")

    def test_extracts_reactant_index_from_pkl_gz_suffix(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            r2_path = td_path / "example_desc_r2.pkl.gz"

            pd.DataFrame(
                {
                    "name": ["x"],
                    "smiles": ["CCN"],
                }
            ).to_pickle(r2_path)

            result = _load_reagents_from_files([str(r2_path)], "Amidation")
            self.assertIsNotNone(result)
            reagent_dataframes, _ = result

            self.assertEqual(sorted(reagent_dataframes.keys()), [2])
            self.assertIn("r2_smiles", reagent_dataframes[2].columns)
            self.assertIn("r2_Amidation", reagent_dataframes[2].columns)

    def test_preserves_existing_reaction_boolean_columns(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            r1_path = td_path / "native_r1.pkl.gz"

            pd.DataFrame(
                {
                    "r1_smiles": ["CC", "CCC"],
                    "r1_Amidation": [True, False],
                    "r2_Amidation": [False, False],
                }
            ).to_pickle(r1_path)

            result = _load_reagents_from_files([str(r1_path)], "Amidation")
            self.assertIsNotNone(result)
            reagent_dataframes, _ = result

            values = reagent_dataframes[1]["r1_Amidation"].tolist()
            self.assertEqual(values, [True, False])


if __name__ == "__main__":
    unittest.main()
