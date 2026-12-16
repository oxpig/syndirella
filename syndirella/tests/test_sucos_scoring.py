"""
The preprint's objective, and the optional GNINA half of it.

The paper scores sucos_x_cnnvs = fragments_sucos_joint * CNN_VS. Neither term
uses protein-ligand interactions, so none of this needs a HIPPO database -- the
previous default, CombinedScoreEvaluator, did, and returned NaN for every pose
without one while the run still exited 0.

SuCOS is pure RDKit and always available. CNN_VS needs GNINA, a separate
install, so these tests cover both the present and absent cases; the GNINA
scoring call itself is exercised with a stub, because the real binary is not a
dependency and will not be on a test machine.
"""

import os
import stat
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
from rdkit.Chem.FeatMaps import FeatMaps

from syndirella.sampling_methods import gnina, sucos
from syndirella.sampling_methods.evaluators import SucosEvaluator
from syndirella.sampling_methods.ts.pipeline_integration import build_placement_evaluator_arg

HITS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "examples", "run_syndirella_example", "fragments", "A71EV2A_combined.sdf",
)
HIT_NAMES = [
    "A71EV2A-x0556_A_147_1_A71EV2A-x0526+A+147+1",
    "A71EV2A-x0310_A_147_1_A71EV2A-x0526+A+147+1",
]


def _hits_available():
    return os.path.exists(HITS_PATH)


@unittest.skipUnless(_hits_available(), f"example hits SDF not present at {HITS_PATH}")
class TestSucosScoresRealMolecules(unittest.TestCase):
    """SuCOS on the shipped example hits, with no database and no GNINA."""

    @classmethod
    def setUpClass(cls):
        cls.hits = sucos.load_hits(HITS_PATH, HIT_NAMES)

    def test_hits_load_by_exact_name(self):
        """Names match _Name exactly, as SlipperFitter does."""
        self.assertEqual(len(self.hits), 2)

    def test_a_short_name_does_not_silently_match(self):
        with self.assertRaises(ValueError):
            sucos.load_hits(HITS_PATH, ["x0556"])

    def test_the_joint_reference_combines_the_hits(self):
        joint = sucos.build_joint_mol(self.hits)
        self.assertIsNotNone(joint)
        self.assertEqual(
            joint.GetNumAtoms(),
            sum(h.GetNumAtoms() for h in self.hits),
            "the composite should hold every hit's atoms",
        )

    def test_a_hit_scores_well_against_itself(self):
        score, fm, shape = sucos.get_sucos_score(self.hits[0], self.hits[0])
        self.assertGreater(score, 0.9, "a molecule should overlap itself almost perfectly")
        self.assertAlmostEqual(shape, 1.0, places=6)

    def test_scores_stay_in_the_unit_interval(self):
        for probe in self.hits:
            for ref in self.hits:
                score, fm, shape = sucos.get_sucos_score(ref, probe)
                for name, value in (("sucos", score), ("fm", fm), ("shape", shape)):
                    self.assertGreaterEqual(value, 0.0, name)
                    self.assertLessEqual(value, 1.0, name)

    def test_sucos_is_the_mean_of_its_two_components(self):
        score, fm, shape = sucos.get_sucos_score(self.hits[0], self.hits[1])
        self.assertAlmostEqual(score, 0.5 * fm + 0.5 * shape, places=9)

    def test_the_evaluator_needs_no_database(self):
        """The whole point: scoring without HIPPO, GNINA or a lookup table."""
        evaluator = SucosEvaluator({"hits_path": HITS_PATH, "hits_names": HIT_NAMES})
        score = evaluator.evaluate(self.hits[0])
        self.assertFalse(np.isnan(score), "a readable pose must score, not return NaN")
        self.assertGreater(score, 0.0)

    def test_an_unreadable_pose_is_nan_not_zero(self):
        """A failed placement is absence of evidence, not a bad compound."""
        evaluator = SucosEvaluator({"hits_path": HITS_PATH, "hits_names": HIT_NAMES})
        self.assertTrue(np.isnan(evaluator.evaluate("/nonexistent/pose.mol")))

    def test_the_counter_contract_is_honoured(self):
        evaluator = SucosEvaluator({"hits_path": HITS_PATH, "hits_names": HIT_NAMES})
        self.assertEqual(evaluator.counter, 0)
        evaluator.evaluate(self.hits[0])
        self.assertEqual(evaluator.counter, 1)

    def test_joint_and_mean_references_differ(self):
        joint = SucosEvaluator({"hits_path": HITS_PATH, "hits_names": HIT_NAMES})
        mean = SucosEvaluator(
            {"hits_path": HITS_PATH, "hits_names": HIT_NAMES, "reference": "mean"}
        )
        self.assertNotEqual(joint.evaluate(self.hits[0]), mean.evaluate(self.hits[0]))

    def test_an_unknown_reference_mode_is_refused(self):
        with self.assertRaises(ValueError):
            SucosEvaluator(
                {"hits_path": HITS_PATH, "hits_names": HIT_NAMES, "reference": "nearest"}
            )

    def test_hits_path_is_required(self):
        with self.assertRaises(ValueError):
            SucosEvaluator({"hits_names": HIT_NAMES})

    def test_extra_placement_fields_are_accepted_and_ignored(self):
        """evaluate_pose passes ddG, rmsd, LE and n_heavy_atoms to every evaluator."""
        evaluator = SucosEvaluator({"hits_path": HITS_PATH, "hits_names": HIT_NAMES})
        score = evaluator.evaluate(
            self.hits[0], smiles="CCO", iteration=3, ddG=-5.0, rmsd=1.0,
            LE=0.3, n_heavy_atoms=20, n_interactions=7.0,
        )
        self.assertFalse(np.isnan(score))


@unittest.skipUnless(_hits_available(), f"example hits SDF not present at {HITS_PATH}")
class TestTheNormalisationIsMoessers(unittest.TestCase):
    """
    The scores must be Moesser's *normalised* SuCOS, not the original.

    The difference is the feature-map scoring mode. The original
    (susanhleung/SuCOS, calc_SuCOS.py) used FeatMapScoreMode.All, which is not
    normalised, can return a feature score above 1, and was clipped to [0, 1] to
    cover for it. The normalised version (MarcMoesser/SuCOS,
    calc_SuCOS_normalized.py) uses FeatMapScoreMode.Best, for which the
    min(n_ref, n_probe) denominator genuinely bounds the score, and drops the
    clips.

    Reverting to All would silently inflate every score relative to the
    published numbers, which is exactly the kind of change that leaves the suite
    green, so it is pinned here.
    """

    @classmethod
    def setUpClass(cls):
        cls.hits = sucos.load_hits(HITS_PATH, HIT_NAMES)
        cls.reference = sucos.build_joint_mol(cls.hits)

    def test_the_default_scoring_mode_is_best(self):
        import inspect

        signature = inspect.signature(sucos.get_feature_map_score)
        self.assertIs(
            signature.parameters["score_mode"].default,
            FeatMaps.FeatMapScoreMode.Best,
            "the normalised SuCOS uses Best; All is the un-normalised original",
        )
        signature = inspect.signature(sucos.get_sucos_score)
        self.assertIs(
            signature.parameters["score_mode"].default,
            FeatMaps.FeatMapScoreMode.Best,
        )

    def test_best_and_all_actually_differ_on_real_molecules(self):
        """Guards the test above: if the modes agreed, it would prove nothing."""
        best = sucos.get_feature_map_score(
            self.reference, self.hits[0], FeatMaps.FeatMapScoreMode.Best
        )
        every = sucos.get_feature_map_score(
            self.reference, self.hits[0], FeatMaps.FeatMapScoreMode.All
        )
        self.assertNotAlmostEqual(best, every, places=6)

    def test_the_denominator_is_the_smaller_feature_count(self):
        """fm_score = ScoreFeats(probe) / min(n_ref_feats, n_probe_feats)."""
        ref_feats = sucos.get_mol_feats(self.reference)
        probe_feats = sucos.get_mol_feats(self.hits[0])

        feature_map = FeatMaps.FeatMap(
            feats=ref_feats, weights=[1] * len(ref_feats), params=sucos._FM_PARAMS
        )
        feature_map.scoreMode = FeatMaps.FeatMapScoreMode.Best
        expected = feature_map.ScoreFeats(probe_feats) / min(
            len(ref_feats), len(probe_feats)
        )

        self.assertAlmostEqual(
            sucos.get_feature_map_score(self.reference, self.hits[0]),
            expected,
            places=9,
        )

    def test_the_shape_term_is_protrusion_not_tanimoto(self):
        from rdkit.Chem import rdShapeHelpers

        protrude = rdShapeHelpers.ShapeProtrudeDist(
            self.reference, self.hits[0], allowReordering=False
        )
        _, _, shape_score = sucos.get_sucos_score(self.reference, self.hits[0])
        self.assertAlmostEqual(shape_score, 1.0 - protrude, places=9)

    def test_protrusion_is_not_allowed_to_reorder(self):
        """allowReordering=True gives a different, symmetric-ish answer."""
        from rdkit.Chem import rdShapeHelpers

        strict = rdShapeHelpers.ShapeProtrudeDist(
            self.reference, self.hits[0], allowReordering=False
        )
        loose = rdShapeHelpers.ShapeProtrudeDist(
            self.reference, self.hits[0], allowReordering=True
        )
        _, _, shape_score = sucos.get_sucos_score(self.reference, self.hits[0])
        if abs(strict - loose) > 1e-9:
            self.assertAlmostEqual(shape_score, 1.0 - strict, places=9)

    def test_the_weights_are_one_half_each(self):
        score, fm, shape = sucos.get_sucos_score(self.reference, self.hits[0])
        self.assertAlmostEqual(score, 0.5 * fm + 0.5 * shape, places=9)

    def test_normalised_scores_never_exceed_one(self):
        """The whole point of the normalisation."""
        for probe in self.hits:
            for ref in (self.reference, *self.hits):
                score, fm, shape = sucos.get_sucos_score(ref, probe)
                self.assertLessEqual(fm, 1.0, "feature score exceeded 1")
                self.assertLessEqual(score, 1.0, "SuCOS exceeded 1")


class TestGninaDetection(unittest.TestCase):
    """GNINA is optional, and its absence must be loud rather than silent."""

    def test_a_missing_gnina_is_reported_as_absent(self):
        with mock.patch.dict(os.environ, {"PATH": "", "GNINA_PATH": ""}, clear=False):
            with mock.patch("shutil.which", return_value=None):
                self.assertIsNone(gnina.find_gnina())
                self.assertFalse(gnina.gnina_is_available())

    def test_an_executable_on_path_is_found(self):
        with tempfile.TemporaryDirectory() as td:
            fake = os.path.join(td, "gnina")
            with open(fake, "w") as fh:
                fh.write("#!/bin/sh\nexit 0\n")
            os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
            with mock.patch("shutil.which", return_value=fake):
                self.assertEqual(gnina.find_gnina(), fake)

    def test_an_explicit_path_wins_over_path(self):
        with tempfile.TemporaryDirectory() as td:
            fake = os.path.join(td, "gnina")
            with open(fake, "w") as fh:
                fh.write("#!/bin/sh\nexit 0\n")
            os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
            self.assertEqual(gnina.find_gnina(fake), fake)

    def test_a_non_executable_path_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            notexec = os.path.join(td, "gnina")
            with open(notexec, "w") as fh:
                fh.write("not a binary")
            with mock.patch("shutil.which", return_value=None):
                self.assertIsNone(gnina.find_gnina(notexec))

    def test_scoring_without_gnina_raises_with_instructions(self):
        with mock.patch.object(gnina, "find_gnina", return_value=None):
            with self.assertRaises(FileNotFoundError) as caught:
                gnina.score_cnn_vs(["/tmp/pose.mol"], "/tmp/rec.pdb")
        message = str(caught.exception)
        self.assertIn("github.com/gnina/gnina", message)
        self.assertIn("GNINA_PATH", message)
        self.assertIn("SucosEvaluator", message)

    def test_the_install_message_names_it_as_a_separate_install(self):
        self.assertIn("separate install", gnina.INSTALL_MESSAGE)


@unittest.skipUnless(_hits_available(), f"example hits SDF not present at {HITS_PATH}")
class TestTheDefaultEvaluatorFollowsGnina(unittest.TestCase):
    """
    SuCOS alone by default; the paper's product score when GNINA is installed.
    """

    def _built(self, cfg=None):
        return build_placement_evaluator_arg(
            dict(cfg or {}),
            template_path="template.pdb", hits_path=HITS_PATH, hits_names=HIT_NAMES,
            scaffold="CCO", reaction_smarts="[C:1]>>[C:1]", reaction_name="Amide",
            output_dir="/tmp/out", route_uuid="uuid", atom_diff_min=0, atom_diff_max=5,
        )

    def test_without_gnina_the_default_is_sucos_alone(self):
        with mock.patch(
            "syndirella.sampling_methods.gnina.find_gnina", return_value=None
        ):
            arg = self._built()
        self.assertEqual(arg["pose_evaluator_class_name"], "SucosEvaluator")
        self.assertEqual(arg["pose_evaluator_arg"]["hits_path"], HITS_PATH)
        self.assertEqual(arg["pose_evaluator_arg"]["reference"], "joint")

    def test_the_default_never_asks_for_a_hippo_database(self):
        """The regression that scored a whole run as null."""
        with mock.patch(
            "syndirella.sampling_methods.gnina.find_gnina", return_value=None
        ):
            arg = self._built()
        self.assertNotIn("db_path", arg["pose_evaluator_arg"])
        self.assertNotEqual(arg["pose_evaluator_class_name"], "CombinedScoreEvaluator")

    def test_absent_gnina_is_warned_about_loudly(self):
        with mock.patch(
            "syndirella.sampling_methods.gnina.find_gnina", return_value=None
        ):
            with self.assertLogs(
                "syndirella.sampling_methods.ts.pipeline_integration", level="WARNING"
            ) as logs:
                self._built()
        text = "\n".join(logs.output)
        self.assertIn("GNINA", text)
        self.assertIn("github.com/gnina/gnina", text)
        self.assertIn("NOT", text, "the warning must say scores are not comparable")

    def test_with_gnina_the_default_is_the_product_score(self):
        with mock.patch(
            "syndirella.sampling_methods.gnina.find_gnina",
            return_value="/usr/local/bin/gnina",
        ):
            arg = self._built()
        self.assertEqual(arg["pose_evaluator_class_name"], "SucosCnnVsEvaluator")
        self.assertEqual(arg["pose_evaluator_arg"]["template_path"], "template.pdb")
        self.assertEqual(arg["pose_evaluator_arg"]["cnn"], "fast")

    def test_an_explicit_evaluator_is_respected(self):
        arg = self._built({
            "pose_evaluator_class_name": "WeightedSumEvaluator",
            "pose_evaluator_arg": {"interaction_mode": "ligand_efficiency"},
        })
        self.assertEqual(arg["pose_evaluator_class_name"], "WeightedSumEvaluator")


class TestCnnVsCombinesWithSucos(unittest.TestCase):
    """
    The product score, with GNINA stubbed: the real binary is not a dependency.
    """

    @unittest.skipUnless(_hits_available(), "example hits SDF not present")
    def _evaluator(self, cnn_scores):
        from syndirella.sampling_methods.evaluators import SucosCnnVsEvaluator

        with mock.patch(
            "syndirella.sampling_methods.gnina.find_gnina", return_value="/fake/gnina"
        ):
            evaluator = SucosCnnVsEvaluator({
                "hits_path": HITS_PATH, "hits_names": HIT_NAMES,
                "template_path": "receptor.pdb",
            })
        evaluator._gnina = types.SimpleNamespace(
            score_cnn_vs=lambda paths, receptor, **k: {
                p: cnn_scores[p] for p in paths if p in cnn_scores
            }
        )
        return evaluator

    @unittest.skipUnless(_hits_available(), "example hits SDF not present")
    def test_the_score_is_sucos_times_cnn_vs(self):
        hits = sucos.load_hits(HITS_PATH, HIT_NAMES)
        reference = SucosEvaluator({"hits_path": HITS_PATH, "hits_names": HIT_NAMES})
        expected_sucos = reference.evaluate(hits[0])

        evaluator = self._evaluator({str(hits[0]): 0.75})
        # The cache is keyed by the stringified pose, so prime it directly.
        evaluator._cnn_vs_cache[str(hits[0])] = 0.75
        score = evaluator.evaluate(hits[0])
        self.assertAlmostEqual(score, expected_sucos * 0.75, places=9)

    @unittest.skipUnless(_hits_available(), "example hits SDF not present")
    def test_a_pose_with_no_cnn_vs_is_nan_not_a_sucos_score(self):
        """Mixing objectives within one run would be worse than scoring nothing."""
        hits = sucos.load_hits(HITS_PATH, HIT_NAMES)
        evaluator = self._evaluator({})
        self.assertTrue(np.isnan(evaluator.evaluate(hits[0])))

    def test_constructing_without_gnina_raises_with_instructions(self):
        from syndirella.sampling_methods.evaluators import SucosCnnVsEvaluator

        if not _hits_available():
            self.skipTest("example hits SDF not present")
        with mock.patch(
            "syndirella.sampling_methods.gnina.find_gnina", return_value=None
        ):
            with self.assertRaises(FileNotFoundError) as caught:
                SucosCnnVsEvaluator({
                    "hits_path": HITS_PATH, "hits_names": HIT_NAMES,
                    "template_path": "receptor.pdb",
                })
        self.assertIn("github.com/gnina/gnina", str(caught.exception))


class TestBatchPreparationIsUsed(unittest.TestCase):
    """
    score_placements must hand whole batches to an evaluator that can use them,
    or GNINA would be launched once per pose.
    """

    def test_prepare_batch_is_called_with_the_batch_paths(self):
        import pandas as pd

        from syndirella.sampling_methods import placement

        calls = []

        class _Recording:
            num_evaluations = 0

            def prepare_batch(self, paths):
                calls.append(list(paths))

            def evaluate(self, pose_path, **kwargs):
                return 0.5

        with tempfile.TemporaryDirectory() as td:
            paths = []
            for i in range(5):
                path = os.path.join(td, f"pose{i}.mol")
                with open(path, "w") as fh:
                    fh.write("")
                paths.append(path)
            frame = pd.DataFrame([
                {"name": f"pose{i}", "smiles": "CCO", "path_to_mol": p, "_pair_idx": i}
                for i, p in enumerate(paths)
            ])
            scored = placement.score_placements(
                frame, _Recording(), evaluation_batch_size=2
            )

        self.assertEqual(len(scored), 5)
        self.assertEqual([len(c) for c in calls], [2, 2, 1])
        self.assertEqual(sorted(p for c in calls for p in c), sorted(paths))

    def test_an_evaluator_without_prepare_batch_still_works(self):
        import pandas as pd

        from syndirella.sampling_methods import placement

        class _Plain:
            def evaluate(self, pose_path, **kwargs):
                return 0.25

        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "pose.mol")
            with open(path, "w") as fh:
                fh.write("")
            frame = pd.DataFrame([
                {"name": "pose", "smiles": "CCO", "path_to_mol": path, "_pair_idx": 0}
            ])
            scored = placement.score_placements(frame, _Plain())

        self.assertEqual(scored, [(0, 0.25)])


if __name__ == "__main__":
    unittest.main()
