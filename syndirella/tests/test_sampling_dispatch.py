"""
Tests for pipeline dispatch of the sampling methods (Phase 2c).

Two things matter here. A surrogate config must be recognised as surrogate AL --
before this was wired it was misread as RWS, and after RWS was deleted it would
otherwise have fallen through to tabular TS, silently running the wrong method.
And reagent lists must be derivable from the Library, which ts_main never did:
it carried a placeholder that returned an empty list, so the integrated path
only ever worked from explicit reagent files.
"""

import json
import os
import tempfile
import unittest

import pandas as pd

from syndirella.pipeline import PipelineConfig
from syndirella.sampling_methods.ts.pipeline_integration import (
    get_base_reactant_mols_from_library,
    get_reagent_lists_from_library,
)


def _make_config(tmpdir, **overrides):
    from syndirella.constants import RetrosynthesisTool, DatabaseSearchTool

    return PipelineConfig(
        csv_path="in.csv",
        output_dir=tmpdir,
        template_dir="t",
        hits_path="h.sdf",
        batch_num=100,
        atom_diff_min=0,
        atom_diff_max=10,
        scaffold_place_num=3,
        retro_tool=list(RetrosynthesisTool)[0],
        db_search_tool=list(DatabaseSearchTool)[0],
        **overrides,
    )


def _config_with(tmpdir, payload):
    path = os.path.join(tmpdir, "ts_config.json")
    with open(path, "w") as fh:
        json.dump(payload, fh)
    return _make_config(tmpdir, ts_config_path=path)


class TestSamplingMethodAutodetect(unittest.TestCase):
    def test_explicit_surrogate_al_is_honoured(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = _config_with(td, {"sampling_method": "surrogate_al",
                                    "max_products_to_evaluate": 100})
            self.assertTrue(cfg.use_ts_rws)
            self.assertEqual(cfg.ts_rws_method, "surrogate_al")

    def test_explicit_method_in_sampling_block(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = _config_with(td, {"sampling": {"method": "surrogate_al"},
                                    "max_products_to_evaluate": 100})
            self.assertEqual(cfg.ts_rws_method, "surrogate_al")

    def test_explicit_ts_is_honoured(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = _config_with(td, {"sampling_method": "ts",
                                    "num_ts_iterations": 50})
            self.assertEqual(cfg.ts_rws_method, "ts")

    def test_tabular_ts_config_shape_detected(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = _config_with(td, {"num_ts_iterations": 50})
            self.assertTrue(cfg.use_ts_rws)
            self.assertEqual(cfg.ts_rws_method, "ts")

    def test_surrogate_config_shape_is_not_misread_as_ts(self):
        """max_products_to_evaluate without num_ts_iterations is a surrogate config."""
        with tempfile.TemporaryDirectory() as td:
            cfg = _config_with(td, {"max_products_to_evaluate": 500})
            self.assertTrue(cfg.use_ts_rws)
            self.assertEqual(cfg.ts_rws_method, "surrogate_al")

    def test_no_sampling_fields_leaves_sampling_off(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = _config_with(td, {"something_else": 1})
            self.assertFalse(cfg.use_ts_rws)


class FakeReaction:
    def __init__(self, reactants=None, reaction_name="Amidation"):
        self.reactants = reactants or []
        self.reaction_name = reaction_name


class FakeLibrary:
    def __init__(self, frames, reactants=None):
        self.analogues_dataframes = frames
        self.reaction = FakeReaction(reactants)


class TestReagentExtraction(unittest.TestCase):
    def _frames(self, r1, r2):
        return {
            "r1": (pd.DataFrame({"r1_smiles": r1}), ("a", "b")),
            "r2": (pd.DataFrame({"r2_smiles": r2}), ("a", "b")),
        }

    def test_extracts_both_positions_in_order(self):
        lib = FakeLibrary(self._frames(["CCO", "CCN"], ["c1ccccc1Br"]))
        self.assertEqual(
            get_reagent_lists_from_library(lib),
            [["CCO", "CCN"], ["c1ccccc1Br"]],
        )

    def test_deduplicates_and_drops_na(self):
        lib = FakeLibrary(self._frames(["CCO", "CCO", None], ["CCBr"]))
        self.assertEqual(get_reagent_lists_from_library(lib), [["CCO"], ["CCBr"]])

    def test_missing_frames_returns_none(self):
        self.assertIsNone(get_reagent_lists_from_library(FakeLibrary({})))

    def test_missing_smiles_column_returns_none(self):
        frames = {"r1": (pd.DataFrame({"wrong": ["CCO"]}), ("a", "b")),
                  "r2": (pd.DataFrame({"r2_smiles": ["CCBr"]}), ("a", "b"))}
        self.assertIsNone(get_reagent_lists_from_library(FakeLibrary(frames)))

    def test_empty_analogues_returns_none(self):
        lib = FakeLibrary(self._frames([], ["CCBr"]))
        self.assertIsNone(get_reagent_lists_from_library(lib))

    def test_single_position_rejected(self):
        frames = {"r1": (pd.DataFrame({"r1_smiles": ["CCO"]}), ("a", "b"))}
        self.assertIsNone(get_reagent_lists_from_library(FakeLibrary(frames)))

    def test_base_reactant_mols_are_one_indexed(self):
        lib = FakeLibrary(self._frames(["CCO"], ["CCBr"]), reactants=["molA", "molB"])
        self.assertEqual(get_base_reactant_mols_from_library(lib), {1: "molA", 2: "molB"})

    def test_base_reactant_mols_without_reaction(self):
        class Bare:
            pass
        self.assertEqual(get_base_reactant_mols_from_library(Bare()), {})


if __name__ == "__main__":
    unittest.main()


class TestSamplingFlags(unittest.TestCase):
    """--sampling / --budget must select a method without any config file."""

    def test_surrogate_al_selected_by_flag(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(td, sampling="surrogate-al", budget=0.05)
            self.assertTrue(cfg.use_ts_rws)
            self.assertEqual(cfg.ts_rws_method, "surrogate_al")
            self.assertEqual(cfg.ts_config_dict["budget"], 0.05)
            self.assertEqual(cfg.ts_config_dict["sampling_method"], "surrogate_al")

    def test_ts_selected_by_flag(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(td, sampling="ts")
            self.assertTrue(cfg.use_ts_rws)
            self.assertEqual(cfg.ts_rws_method, "ts")

    def test_size_leaves_sampling_off(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(td, sampling="size")
            self.assertFalse(cfg.use_ts_rws)

    def test_no_flag_leaves_sampling_off(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertFalse(_make_config(td).use_ts_rws)

    def test_underscore_spelling_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(td, sampling="surrogate_al")
            self.assertEqual(cfg.ts_rws_method, "surrogate_al")

    def test_unknown_sampling_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                _make_config(td, sampling="tabular-ts")

    def test_budget_must_be_a_fraction(self):
        with tempfile.TemporaryDirectory() as td:
            for bad in (0, 1.5, -0.2):
                with self.assertRaises(ValueError):
                    _make_config(td, sampling="surrogate-al", budget=bad)

    def test_budget_of_one_is_allowed(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(td, sampling="surrogate-al", budget=1.0)
            self.assertEqual(cfg.ts_config_dict["budget"], 1.0)

    def test_ts_config_overrides_the_flag(self):
        """--ts_config is the escape hatch for full control and must win."""
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "ts_config.json")
            with open(path, "w") as fh:
                json.dump({"num_ts_iterations": 50}, fh)
            cfg = _make_config(td, ts_config_path=path, sampling="surrogate-al")
            self.assertEqual(cfg.ts_rws_method, "ts")
