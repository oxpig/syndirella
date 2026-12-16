#!/usr/bin/env python3
"""
Tests for the shared placement kernel's helpers.

These three helpers -- pose-path resolution, the pose evaluation call, and the
result-record builder -- are the logic Thompson sampling and surrogate active
learning used to hold a copy of each. Both now depend on this one copy, so it is
worth pinning its behaviour.
"""
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from syndirella.sampling_methods import placement


class TestAsPositions(unittest.TestCase):
    """A combination arrives either flat or already grouped by position."""

    def test_flat_tuple_of_smiles(self):
        self.assertEqual(placement._as_positions(("CCO", "CCN")), [["CCO"], ["CCN"]])

    def test_already_grouped(self):
        self.assertEqual(
            placement._as_positions([["CCO"], ["CCN", "CCC"]]),
            [["CCO"], ["CCN", "CCC"]],
        )

    def test_empty_position_survives(self):
        self.assertEqual(placement._as_positions([["CCO"], []]), [["CCO"], []])


class TestResolvePosePath(unittest.TestCase):
    def test_existing_readable_file(self):
        with tempfile.NamedTemporaryFile(suffix=".mol") as handle:
            row = pd.Series({"path_to_mol": handle.name})
            self.assertEqual(placement.resolve_pose_path(row), handle.name)

    def test_missing_column(self):
        self.assertIsNone(placement.resolve_pose_path(pd.Series({"smiles": "CCO"})))

    def test_nan(self):
        self.assertIsNone(placement.resolve_pose_path(pd.Series({"path_to_mol": np.nan})))

    def test_none(self):
        self.assertIsNone(placement.resolve_pose_path(pd.Series({"path_to_mol": None})))

    def test_wrong_type(self):
        self.assertIsNone(placement.resolve_pose_path(pd.Series({"path_to_mol": 42})))

    def test_nonexistent_path(self):
        row = pd.Series({"path_to_mol": "/nonexistent/pose.mol"})
        self.assertIsNone(placement.resolve_pose_path(row))

    def test_unreadable_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pose.mol")
            with open(path, "w") as handle:
                handle.write("x")
            os.chmod(path, 0o000)
            try:
                if os.access(path, os.R_OK):
                    self.skipTest("running as a user that can read mode-000 files")
                self.assertIsNone(placement.resolve_pose_path(pd.Series({"path_to_mol": path})))
            finally:
                os.chmod(path, 0o600)


class RecordingEvaluator:
    """Captures what it was asked, so the field extraction can be checked."""

    def __init__(self, score=1.0):
        self.score = score
        self.calls = []

    def evaluate(self, pose_path, **kwargs):
        self.calls.append((pose_path, kwargs))
        return self.score


class TestEvaluatePose(unittest.TestCase):
    def _row(self, **overrides):
        row = {
            "smiles": "CCO",
            "name": "prod-1",
            "∆∆G": -5.0,
            "comRMSD": 1.2,
            "LE": 0.4,
            "N_HA": 20,
        }
        row.update(overrides)
        return pd.Series(row)

    def test_fields_are_passed_through(self):
        ev = RecordingEvaluator()
        score = placement.evaluate_pose(
            self._row(), ev, pose_path="/tmp/pose.mol", iteration=7
        )
        self.assertEqual(score, 1.0)
        pose_path, kwargs = ev.calls[0]
        self.assertEqual(pose_path, "/tmp/pose.mol")
        self.assertEqual(kwargs["smiles"], "CCO")
        self.assertEqual(kwargs["iteration"], 7)
        self.assertEqual(kwargs["ddG"], -5.0)
        self.assertEqual(kwargs["rmsd"], 1.2)
        self.assertEqual(kwargs["LE"], 0.4)
        self.assertEqual(kwargs["n_heavy_atoms"], 20)

    def test_missing_le_and_nha_become_none(self):
        ev = RecordingEvaluator()
        placement.evaluate_pose(
            self._row(LE=np.nan, N_HA=np.nan), ev, pose_path="/tmp/p", iteration=0
        )
        _, kwargs = ev.calls[0]
        self.assertIsNone(kwargs["LE"])
        self.assertIsNone(kwargs["n_heavy_atoms"])

    def test_fragmenstein_interactions_withhold_the_pose(self):
        """With a count on the row, the evaluator must not be given the pose."""
        ev = RecordingEvaluator()
        placement.evaluate_pose(
            self._row(n_interactions=9),
            ev,
            pose_path="/tmp/pose.mol",
            iteration=0,
            use_fragmenstein_interactions=True,
        )
        pose_path, kwargs = ev.calls[0]
        self.assertIsNone(pose_path)
        self.assertEqual(kwargs["n_interactions"], 9.0)

    def test_fragmenstein_interactions_fall_back_when_absent(self):
        """No count on the row means the pose goes through as normal."""
        ev = RecordingEvaluator()
        placement.evaluate_pose(
            self._row(),
            ev,
            pose_path="/tmp/pose.mol",
            iteration=0,
            use_fragmenstein_interactions=True,
        )
        pose_path, kwargs = ev.calls[0]
        self.assertEqual(pose_path, "/tmp/pose.mol")
        self.assertNotIn("n_interactions", kwargs)


class TestBuildResultRecord(unittest.TestCase):
    def _row(self, **overrides):
        row = {
            "smiles": "CCO",
            "name": "prod-1",
            "∆∆G": -5.0,
            "∆G_bound": -10.0,
            "∆G_unbound": -5.0,
            "comRMSD": 1.2,
        }
        row.update(overrides)
        return pd.Series(row)

    def test_core_fields(self):
        rec = placement.build_result_record(
            self._row(), iteration=3, score=0.75, pose_path="/tmp/p.mol", is_warmup=True
        )
        self.assertEqual(rec["iteration"], 3)
        self.assertIs(rec["is_warmup"], True)
        self.assertEqual(rec["score"], 0.75)
        self.assertEqual(rec["product_name"], "prod-1")
        self.assertEqual(rec["product_smiles"], "CCO")
        self.assertEqual(rec["pose_path"], "/tmp/p.mol")
        self.assertIn("timestamp", rec)

    def test_ddg_columns_are_aliased_to_ascii(self):
        """The Zenodo analysis scripts read ddG, not the unicode name."""
        rec = placement.build_result_record(
            self._row(), iteration=0, score=1.0, pose_path=None, is_warmup=False
        )
        self.assertEqual(rec["ddG"], -5.0)
        self.assertEqual(rec["dG_bound"], -10.0)
        self.assertEqual(rec["dG_unbound"], -5.0)
        # the originals are kept too
        self.assertEqual(rec["∆∆G"], -5.0)

    def test_existing_ascii_column_is_not_overwritten(self):
        rec = placement.build_result_record(
            self._row(ddG=-1.0), iteration=0, score=1.0, pose_path=None, is_warmup=False
        )
        self.assertEqual(rec["ddG"], -1.0)

    def test_reactants_fall_back_to_defaults(self):
        rec = placement.build_result_record(
            self._row(),
            iteration=0,
            score=1.0,
            pose_path=None,
            is_warmup=False,
            default_r1="CCO",
            default_r2="CCN",
        )
        self.assertEqual(rec["r1_smiles"], "CCO")
        self.assertEqual(rec["r2_smiles"], "CCN")

    def test_row_reactants_win_over_defaults(self):
        rec = placement.build_result_record(
            self._row(r1_smiles="Cc1ccccc1"),
            iteration=0,
            score=1.0,
            pose_path=None,
            is_warmup=False,
            default_r1="CCO",
        )
        self.assertEqual(rec["r1_smiles"], "Cc1ccccc1")

    def test_unserialisable_values_are_stringified(self):
        class Opaque:
            def __str__(self):
                return "opaque"

        rec = placement.build_result_record(
            self._row(mol=Opaque()),
            iteration=0,
            score=1.0,
            pose_path=None,
            is_warmup=False,
        )
        self.assertEqual(rec["mol"], "opaque")

    def test_every_placement_column_is_kept(self):
        rec = placement.build_result_record(
            self._row(n_interactions=4, path_to_mol="/tmp/p.mol"),
            iteration=0,
            score=1.0,
            pose_path="/tmp/p.mol",
            is_warmup=False,
        )
        self.assertEqual(rec["n_interactions"], 4)
        self.assertEqual(rec["comRMSD"], 1.2)


class TestEnumerateProductsTagging(unittest.TestCase):
    """The tagging options are what let the two callers share enumeration."""

    def setUp(self):
        import syndirella.sampling_methods.ts.minimal_library as ml
        import syndirella.slipper.slipper_synthesizer.SlipperSynthesizer as ss

        self.ml, self.ss = ml, ss
        self._orig_lib = ml.create_minimal_library
        self._orig_synth = ss.SlipperSynthesizer

        ml.create_minimal_library = lambda **kw: object()

        outer = self

        class FakeSynthesizer:
            def __init__(self, **kw):
                pass

            def get_products(self):
                return pd.DataFrame(
                    {"smiles": ["CCO", "CCN"], "name": ["a", "b"]}
                )

        ss.SlipperSynthesizer = FakeSynthesizer

    def tearDown(self):
        self.ml.create_minimal_library = self._orig_lib
        self.ss.SlipperSynthesizer = self._orig_synth

    def _enumerate(self, **kw):
        return placement.enumerate_products_for_pairs(
            [("CCO", "CCN"), ("CCC", "CCCN")],
            reaction_smarts="[C:1]>>[C:1]",
            scaffold="CCO",
            output_dir="/tmp/out",
            route_uuid="uuid",
            atom_diff_min=0,
            atom_diff_max=10,
            reaction_name="rxn",
            base_reactant_mols={},
            **kw,
        )

    def test_default_tags_names_uniquely(self):
        df = self._enumerate()
        self.assertEqual(
            sorted(df["name"]), ["a-batch-0", "a-batch-1", "b-batch-0", "b-batch-1"]
        )
        self.assertEqual(sorted(df["_pair_idx"].unique()), [0, 1])

    def test_tag_none_leaves_names_alone(self):
        """Per-iteration placement has its own directory and needs no suffix."""
        df = self._enumerate(tag=None)
        self.assertEqual(sorted(set(df["name"])), ["a", "b"])

    def test_index_column_is_configurable(self):
        df = self._enumerate(index_column="_combo_idx")
        self.assertIn("_combo_idx", df.columns)
        self.assertNotIn("_pair_idx", df.columns)

    def test_extra_columns_are_carried_per_pair(self):
        df = self._enumerate(
            index_column="_combo_idx",
            extra_columns=[
                {"_iteration": 0, "_default_r1": "CCO"},
                {"_iteration": 1, "_default_r1": "CCC"},
            ],
        )
        first = df[df["_combo_idx"] == 0]
        second = df[df["_combo_idx"] == 1]
        self.assertEqual(set(first["_default_r1"]), {"CCO"})
        self.assertEqual(set(second["_iteration"]), {1})


if __name__ == "__main__":
    unittest.main()


class TestPosePathDerivation(unittest.TestCase):
    """
    The placements frame has no pose-path column, so it must be derived.

    SlipperFitter.fit_products returns name, smiles, the energies, comRMSD, LE
    and the flags -- and nothing pointing at the pose on disk. Both sampling
    methods read a `path_to_mol` key that no part of the library ever writes, so
    every placed pose was skipped and nothing was ever scored: a from-scratch
    run placed products for 21 minutes and reported "Scored 0 of 1708".
    """

    def _layout(self, tmp, name):
        """Write a pose where Fragmenstein puts it."""
        d = os.path.join(tmp, "output", name)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"{name}.minimised.mol")
        with open(path, "w") as fh:
            fh.write("pose")
        return path

    def test_path_is_built_from_name_and_output_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            expected = self._layout(tmp, "PROD-batch-7")
            row = pd.Series({"name": "PROD-batch-7"})
            self.assertEqual(placement.resolve_pose_path(row, tmp), expected)

    def test_pose_path_for_matches_the_real_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            expected = self._layout(tmp, "X-1")
            self.assertEqual(placement.pose_path_for("X-1", tmp), expected)

    def test_without_a_directory_nothing_resolves(self):
        """The old behaviour, which is why nothing was scored."""
        self.assertIsNone(placement.resolve_pose_path(pd.Series({"name": "PROD-1"})))

    def test_an_explicit_path_still_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            explicit = os.path.join(tmp, "elsewhere.mol")
            with open(explicit, "w") as fh:
                fh.write("pose")
            self._layout(tmp, "PROD-1")
            row = pd.Series({"name": "PROD-1", "path_to_mol": explicit})
            self.assertEqual(placement.resolve_pose_path(row, tmp), explicit)

    def test_a_name_with_no_pose_on_disk_resolves_to_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = pd.Series({"name": "never-placed"})
            self.assertIsNone(placement.resolve_pose_path(row, tmp))

    def test_score_placements_finds_poses_by_name(self):
        """End to end through the scorer, which is where it mattered."""
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("P-0", "P-1"):
                self._layout(tmp, name)
            df = pd.DataFrame(
                {"name": ["P-0", "P-1"], "smiles": ["CCO", "CCN"], "_pair_idx": [0, 1]}
            )
            ev = RecordingEvaluator(score=2.5)
            out = placement.score_placements(df, ev, placement_output_dir=tmp)
        self.assertEqual(out, [(0, 2.5), (1, 2.5)])

    def test_score_placements_without_a_directory_scores_nothing(self):
        df = pd.DataFrame({"name": ["P-0"], "smiles": ["CCO"], "_pair_idx": [0]})
        self.assertEqual(placement.score_placements(df, RecordingEvaluator()), [])
