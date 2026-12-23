"""
Tests for the placement-backed scoring path (Phase 2b).

These cover the plumbing -- batch to score mapping, aggregation, and what
happens when a pair fails -- without running Fragmenstein, which is far too slow
for a unit test. Real placement is exercised by the Phase 5 new-target run.
"""

import math
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from syndirella.sampling_methods import placement
from syndirella.sampling_methods.evaluators import PlacementEvaluator


class FakePoseEvaluator:
    """Scores a pose from a lookup keyed by the pose file's basename."""

    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def evaluate(self, pose_path, smiles=None, iteration=None, ddG=None,
                 rmsd=None, LE=None, n_heavy_atoms=None):
        self.calls.append(pose_path)
        return self.scores.get(os.path.basename(pose_path), float("nan"))


def _placements(tmpdir, rows):
    """Build a placements frame with real pose files on disk."""
    records = []
    for name, pair_idx in rows:
        path = os.path.join(tmpdir, name)
        with open(path, "w") as fh:
            fh.write("mol")
        records.append({
            "name": name, "path_to_mol": path, "smiles": "CCO",
            "_pair_idx": pair_idx, "∆∆G": -1.0, "comRMSD": 0.5,
            "LE": 0.3, "N_HA": 20,
        })
    return pd.DataFrame(records)


class TestScorePlacements(unittest.TestCase):
    def test_scores_each_pose_with_its_pair_index(self):
        with tempfile.TemporaryDirectory() as td:
            df = _placements(td, [("a.mol", 0), ("b.mol", 1)])
            ev = FakePoseEvaluator({"a.mol": 1.0, "b.mol": 2.0})
            self.assertEqual(placement.score_placements(df, ev), [(0, 1.0), (1, 2.0)])

    def test_missing_pose_file_is_skipped(self):
        with tempfile.TemporaryDirectory() as td:
            df = _placements(td, [("a.mol", 0)])
            df.loc[len(df)] = {**df.iloc[0].to_dict(), "name": "gone.mol",
                               "path_to_mol": os.path.join(td, "gone.mol"), "_pair_idx": 1}
            ev = FakePoseEvaluator({"a.mol": 1.0})
            self.assertEqual(placement.score_placements(df, ev), [(0, 1.0)])

    def test_nan_score_is_dropped_not_zeroed(self):
        with tempfile.TemporaryDirectory() as td:
            df = _placements(td, [("a.mol", 0), ("b.mol", 1)])
            ev = FakePoseEvaluator({"a.mol": float("nan"), "b.mol": 2.0})
            self.assertEqual(placement.score_placements(df, ev), [(1, 2.0)])

    def test_evaluator_exception_skips_that_pose_only(self):
        with tempfile.TemporaryDirectory() as td:
            df = _placements(td, [("a.mol", 0), ("b.mol", 1)])

            class Boom(FakePoseEvaluator):
                def evaluate(self, pose_path, **kw):
                    if pose_path.endswith("a.mol"):
                        raise RuntimeError("pose unreadable")
                    return 2.0

            self.assertEqual(placement.score_placements(df, Boom({})), [(1, 2.0)])

    def test_batching_covers_every_pose(self):
        with tempfile.TemporaryDirectory() as td:
            rows = [(f"p{i}.mol", i) for i in range(7)]
            df = _placements(td, rows)
            ev = FakePoseEvaluator({f"p{i}.mol": float(i) for i in range(7)})
            out = placement.score_placements(df, ev, evaluation_batch_size=3)
            self.assertEqual(len(out), 7)
            self.assertEqual(len(ev.calls), 7)


class TestAggregation(unittest.TestCase):
    def test_aggregators(self):
        self.assertEqual(placement.AGGREGATORS["max"]([1.0, 5.0, 2.0]), 5.0)
        self.assertEqual(placement.AGGREGATORS["min"]([1.0, 5.0, 2.0]), 1.0)
        self.assertEqual(placement.AGGREGATORS["mean"]([1.0, 5.0, 3.0]), 3.0)

    def test_unknown_aggregate_is_rejected(self):
        with self.assertRaises(ValueError):
            placement.place_and_score_pairs(
                [("a", "b")], reaction_smarts="", scaffold="", output_dir="",
                route_uuid="", atom_diff_min=0, atom_diff_max=10, reaction_name="",
                base_reactant_mols={}, fitter=None, pose_evaluator=None,
                aggregate="median",
            )

    def test_empty_pairs_returns_empty(self):
        self.assertEqual(
            placement.place_and_score_pairs(
                [], reaction_smarts="", scaffold="", output_dir="", route_uuid="",
                atom_diff_min=0, atom_diff_max=10, reaction_name="",
                base_reactant_mols={}, fitter=None, pose_evaluator=None,
            ),
            {},
        )


BASE_CFG = {
    "template_path": "t.pdb", "hits_path": "h.sdf", "scaffold": "CCO",
    "reaction_smarts": "[C:1]>>[C:1]", "output_dir": "/tmp/out",
    "pose_evaluator_class_name": "DatabaseLookupEvaluator",
    "pose_evaluator_arg": {"parquet_path": None},
}


class TestPlacementEvaluatorBatchMapping(unittest.TestCase):
    """evaluate_batch must return one score per input, in order, NaN on failure."""

    def setUp(self):
        self.original = placement.place_and_score_pairs

    def tearDown(self):
        placement.place_and_score_pairs = self.original

    def _evaluator(self, fake_results):
        ev = PlacementEvaluator.__new__(PlacementEvaluator)
        ev.num_evaluations = 0
        ev._batch_counter = 0
        ev._fitter = object()
        for k, v in dict(
            template_path="t", hits_path="h", hits_names=[], scaffold="CCO",
            reaction_smarts="r", reaction_name="", output_dir="/tmp/out",
            route_uuid="u", atom_diff_min=0, atom_diff_max=10,
            base_reactant_mols={}, scaffold_placements=None, n_cores=None,
            placement_chunk_size=None, evaluation_batch_size=200,
            expand_isomers=False, use_fragmenstein_interactions=False,
            use_pyrosetta=False, aggregate="max", pose_evaluator=object(),
        ).items():
            setattr(ev, k, v)
        placement.place_and_score_pairs = lambda pairs, **kw: fake_results
        return ev

    def test_scores_returned_in_input_order(self):
        ev = self._evaluator({0: 1.5, 1: 2.5, 2: 3.5})
        out = ev.evaluate_batch([("a", "b", "s"), ("c", "d", "s"), ("e", "f", "s")])
        self.assertEqual(out, [1.5, 2.5, 3.5])

    def test_failed_pair_becomes_nan(self):
        ev = self._evaluator({0: 1.5, 2: 3.5})
        out = ev.evaluate_batch([("a", "b", "s"), ("c", "d", "s"), ("e", "f", "s")])
        self.assertEqual(out[0], 1.5)
        self.assertTrue(math.isnan(out[1]))
        self.assertEqual(out[2], 3.5)

    def test_all_failed_gives_all_nan(self):
        ev = self._evaluator({})
        out = ev.evaluate_batch([("a", "b", "s"), ("c", "d", "s")])
        self.assertTrue(all(math.isnan(x) for x in out))

    def test_counter_counts_requested_products(self):
        ev = self._evaluator({0: 1.0})
        ev.evaluate_batch([("a", "b", "s"), ("c", "d", "s")])
        self.assertEqual(ev.counter, 2)

    def test_empty_batch(self):
        ev = self._evaluator({})
        self.assertEqual(ev.evaluate_batch([]), [])

    def test_each_batch_gets_its_own_tag(self):
        ev = self._evaluator({0: 1.0})
        seen = []
        placement.place_and_score_pairs = lambda pairs, **kw: (seen.append(kw["tag"]) or {0: 1.0})
        ev.evaluate_batch([("a", "b", "s")])
        ev.evaluate_batch([("c", "d", "s")])
        self.assertEqual(len(set(seen)), 2, "batches must not share an output tag")


class TestPlacementEvaluatorGuards(unittest.TestCase):
    def test_missing_placement_inputs_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            PlacementEvaluator({"pose_evaluator_class_name": "DatabaseLookupEvaluator"})
        self.assertIn("template_path", str(ctx.exception))

    def test_missing_pose_evaluator_rejected(self):
        cfg = {k: v for k, v in BASE_CFG.items() if k != "pose_evaluator_class_name"}
        with self.assertRaises(ValueError) as ctx:
            PlacementEvaluator(cfg)
        self.assertIn("pose_evaluator_class_name", str(ctx.exception))

    def test_unknown_pose_evaluator_rejected(self):
        cfg = dict(BASE_CFG, pose_evaluator_class_name="NoSuchEvaluator")
        with self.assertRaises(ValueError) as ctx:
            PlacementEvaluator(cfg)
        self.assertIn("NoSuchEvaluator", str(ctx.exception))

    def test_self_nesting_rejected(self):
        cfg = dict(BASE_CFG, pose_evaluator_class_name="PlacementEvaluator")
        with self.assertRaises(ValueError):
            PlacementEvaluator(cfg)


if __name__ == "__main__":
    unittest.main()


class TestDefaultPoseEvaluatorScoresWithoutADatabase(unittest.TestCase):
    """
    The default pose evaluator must score with no HIPPO database.

    CombinedScoreEvaluator, the first default, scores interactions read from a
    HIPPO db. Without a db_path it returns NaN for every pose and says so only
    at debug level, so a from-scratch run placed 890 poses, scored none of them,
    trained nothing, and still exited 0.

    Interactions were never part of the paper's score anyway: that is
    sucos_x_cnnvs = fragments_sucos_joint * CNN_VS. The default is now SuCOS
    (pure RDKit), multiplied by CNN_VS where GNINA is installed.
    """

    def test_weighted_sum_scores_from_fragmenstein_fields_alone(self):
        from syndirella.sampling_methods.evaluators import WeightedSumEvaluator

        ev = WeightedSumEvaluator({"interaction_mode": "ligand_efficiency"})
        score = ev.evaluate(
            None, smiles="CCO", iteration=0, ddG=-5.2, rmsd=1.1, LE=0.35,
            n_heavy_atoms=24,
        )
        self.assertIsNotNone(score)
        self.assertFalse(pd.isna(score), "the default evaluator returned NaN")

    def test_the_configured_default_is_the_one_that_works(self):
        """Guards the default itself, not just the class."""
        from syndirella.sampling_methods.ts.pipeline_integration import (
            build_placement_evaluator_arg,
        )

        arg = build_placement_evaluator_arg(
            {},
            template_path="/tmp/t.pdb",
            hits_path="/tmp/h.sdf",
            hits_names=[],
            scaffold="CCO",
            reaction_smarts="[C:1]>>[C:1]",
            reaction_name="rxn",
            output_dir="/tmp/out",
            route_uuid="uuid",
            atom_diff_min=0,
            atom_diff_max=10,
        )
        # The default is now the manuscript's objective: SuCOS, times GNINA's
        # CNN_VS where GNINA is installed. Either way it needs no database.
        self.assertIn(
            arg["pose_evaluator_class_name"],
            ("SucosEvaluator", "SucosCnnVsEvaluator"),
        )
        self.assertNotIn("db_path", arg["pose_evaluator_arg"])
        self.assertEqual(arg["pose_evaluator_arg"].get("hits_path"), "/tmp/h.sdf")

    def test_an_explicit_pose_evaluator_still_wins(self):
        from syndirella.sampling_methods.ts.pipeline_integration import (
            build_placement_evaluator_arg,
        )

        arg = build_placement_evaluator_arg(
            {"pose_evaluator_class_name": "CombinedScoreEvaluator",
             "pose_evaluator_arg": {"db_path": "/x.sqlite"}},
            template_path="/tmp/t.pdb",
            hits_path="/tmp/h.sdf",
            hits_names=[],
            scaffold="CCO",
            reaction_smarts="[C:1]>>[C:1]",
            reaction_name="rxn",
            output_dir="/tmp/out",
            route_uuid="uuid",
            atom_diff_min=0,
            atom_diff_max=10,
        )
        self.assertEqual(arg["pose_evaluator_class_name"], "CombinedScoreEvaluator")
        self.assertEqual(arg["pose_evaluator_arg"], {"db_path": "/x.sqlite"})
