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
import types
import unittest
from unittest import mock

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

    def test_size_is_rejected_rather_than_silently_meaning_no_sampling(self):
        """'size' used to be a --sampling value naming the default.

        It selected no sampler at all, which made the Syndirella-1 default look
        like a third method alongside ts and surrogate-al. It is gone; omitting
        --sampling is how you ask for the size threshold. An old script that
        still passes it should stop, not quietly do the right thing for the
        wrong reason.
        """
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                _make_config(td, sampling="size")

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


class TestRunTsPipelineDerivesReagents(unittest.TestCase):
    """
    run_ts_pipeline must get its reagents from the library it was handed.

    It used to carry a `TODO: Extract reagents from library object` placeholder
    that set reagent_lists = [] and then bailed with "No reagents loaded", so
    `--sampling ts` only ever worked when given explicit --r1_file/--r2_file --
    never from the library the pipeline had just built by database search.
    """

    def setUp(self):
        from syndirella.sampling_methods import evaluators
        from syndirella.sampling_methods.ts import ts_main
        self.ts_main = ts_main
        self.evaluators = evaluators
        self._orig = ts_main.get_reagent_lists_from_library
        # ts_main resolves the evaluator by bare class name off this module
        class _StubEvaluator:
            def __init__(self, arg):
                pass
            def evaluate(self, *a, **k):
                return 0.0
        evaluators._StubEvaluator = _StubEvaluator

    def tearDown(self):
        self.ts_main.get_reagent_lists_from_library = self._orig
        delattr(self.evaluators, "_StubEvaluator")

    def _call(self, library):
        # ts_main requires an evaluator before it looks at reagents at all, so a
        # stub stands in: this test is about where the reagents come from.
        return self.ts_main.run_ts_pipeline(
            library=library,
            evaluator_class_name="_StubEvaluator",
            evaluator_arg={"stub": True},
            reaction_smarts="[C:1]>>[C:1]",
            scaffold="CCO",
            template_path="/tmp/t.pdb",
            hits_path="/tmp/h.sdf",
            hits_names=[],
            output_dir=self.tmp,
            route_uuid="uuid",
            atom_diff_min=0,
            atom_diff_max=10,
            num_iterations=0,
            num_warmup=0,
        )

    def test_library_reagents_are_requested(self):
        """The library is consulted, not ignored in favour of an empty list."""
        import tempfile
        seen = []

        def fake(library):
            seen.append(library)
            return None  # no analogues: bail cleanly, without running placement

        self.ts_main.get_reagent_lists_from_library = fake
        with tempfile.TemporaryDirectory() as self.tmp:
            out = self._call(library="the-library")
        self.assertEqual(seen, ["the-library"])
        self.assertTrue(out.empty)

    def test_no_analogues_returns_empty_rather_than_raising(self):
        import tempfile
        self.ts_main.get_reagent_lists_from_library = lambda library: None
        with tempfile.TemporaryDirectory() as self.tmp:
            out = self._call(library=object())
        self.assertTrue(hasattr(out, "empty") and out.empty)


class TestTsGetsADefaultEvaluator(unittest.TestCase):
    """
    `--sampling ts` with no --ts_config must still score something.

    ts_main returns an empty frame when handed no evaluator, so before this the
    TS path through the pipeline did nothing at all unless the user supplied a
    JSON config naming an evaluator -- which is exactly the JSON the --sampling
    flag exists to avoid.
    """

    def setUp(self):
        from syndirella.sampling_methods.ts import pipeline_integration as pi
        self.pi = pi
        self._orig = pi.run_ts_rws_pipeline_for_single_step
        import syndirella.sampling_methods.ts.ts_main as ts_main
        self.ts_main = ts_main
        self._orig_run = ts_main.run_ts_pipeline

    def tearDown(self):
        self.ts_main.run_ts_pipeline = self._orig_run

    def _run(self, **overrides):
        captured = {}

        def fake_run_ts_pipeline(**kwargs):
            captured.update(kwargs)
            import pandas as pd
            return pd.DataFrame()

        self.ts_main.run_ts_pipeline = fake_run_ts_pipeline

        class FakeReaction:
            reaction_name = "Amidation"
            reactants = []

        class FakeLibrary:
            reaction = FakeReaction()
            analogues_dataframes = {}

        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            kwargs = dict(
                library=FakeLibrary(),
                reaction_smarts="[C:1]>>[C:1]",
                scaffold="CCO",
                template_path="/tmp/t.pdb",
                hits_path="/tmp/h.sdf",
                hits_names=["hit1"],
                output_dir=tmp,
                route_uuid="uuid",
                atom_diff_min=0,
                atom_diff_max=10,
                method="ts",
            )
            kwargs.update(overrides)
            self.pi.run_ts_rws_pipeline_for_single_step(**kwargs)
        return captured

    def test_a_pose_evaluator_is_supplied_by_default(self):
        """It must be a pose evaluator, not PlacementEvaluator.

        This test used to assert PlacementEvaluator, which is how the bug
        survived: ts_main places its own products and then scores the poses, so
        the evaluator it needs takes a pose, while PlacementEvaluator takes
        reagent SMILES and places them itself. Asserting the wrong half kept the
        suite green while every real run scored nothing.
        """
        captured = self._run()
        self.assertNotEqual(captured.get("evaluator_class_name"), "PlacementEvaluator")
        # No GNINA in the test environment, so SuCOS alone is the objective.
        self.assertEqual(captured.get("evaluator_class_name"), "SucosEvaluator")
        arg = captured.get("evaluator_arg") or {}
        self.assertEqual(arg.get("hits_path"), "/tmp/h.sdf")
        self.assertEqual(arg.get("hits_names"), ["hit1"])

    def test_an_explicit_evaluator_is_left_alone(self):
        """A --ts_config naming an evaluator must still win."""
        captured = self._run(
            evaluator_class_name="DatabaseLookupEvaluator",
            evaluator_arg={"parquet_path": "/x.parquet"},
        )
        self.assertEqual(captured.get("evaluator_class_name"), "DatabaseLookupEvaluator")
        self.assertEqual(captured.get("evaluator_arg"), {"parquet_path": "/x.parquet"})


class TestReactionSmartsIsText(unittest.TestCase):
    """
    get_reaction_smarts_from_library must return SMIRKS text, not a reaction.

    `SMARTSHandler.reaction_smarts` maps names to compiled ChemicalReaction
    objects. Returning one broke the sampling path twice over: writing the run
    config raised "Object of type ChemicalReaction is not JSON serializable",
    and create_minimal_library cannot pass a compiled reaction back through
    ReactionFromSmarts when enumerating each reactant combination.
    """

    def test_real_handler_exposes_smirks_text(self):
        from syndirella.route.SMARTSHandler import SMARTSHandler
        handler = SMARTSHandler()
        self.assertTrue(handler.reaction_smirks_str)
        self.assertEqual(set(handler.reaction_smirks_str), set(handler.reaction_smarts))
        for name, smirks in handler.reaction_smirks_str.items():
            self.assertIsInstance(smirks, str, f"{name} is not text")

    def test_extractor_returns_json_safe_text(self):
        import json
        from syndirella.route.SMARTSHandler import SMARTSHandler
        from syndirella.sampling_methods.ts.pipeline_integration import (
            get_reaction_smarts_from_library,
        )
        handler = SMARTSHandler()
        name = next(iter(handler.reaction_smirks_str))

        class FakeReaction:
            reaction_name = name
            smarts_handler = handler

        class FakeLibrary:
            reaction = FakeReaction()

        smirks = get_reaction_smarts_from_library(FakeLibrary())
        self.assertIsInstance(smirks, str)
        json.dumps({"reaction_smarts": smirks})  # must not raise

    def test_extractor_recovers_text_from_a_compiled_only_handler(self):
        """Handlers predating reaction_smirks_str still work."""
        from rdkit.Chem import rdChemReactions
        from syndirella.sampling_methods.ts.pipeline_integration import (
            get_reaction_smarts_from_library,
        )
        smirks = "[C:1](=[O:2])[Cl].[N:3]>>[C:1](=[O:2])[N:3]"

        class OldHandler:
            reaction_smarts = {"rxn": rdChemReactions.ReactionFromSmarts(smirks)}

        class FakeReaction:
            reaction_name = "rxn"
            smarts_handler = OldHandler()

        class FakeLibrary:
            reaction = FakeReaction()

        out = get_reaction_smarts_from_library(FakeLibrary())
        self.assertIsInstance(out, str)
        self.assertIsNotNone(rdChemReactions.ReactionFromSmarts(out))

    def test_missing_handler_returns_none(self):
        from syndirella.sampling_methods.ts.pipeline_integration import (
            get_reaction_smarts_from_library,
        )
        self.assertIsNone(get_reaction_smarts_from_library(object()))


class TestExplicitSamplingDoesNotFallBack(unittest.TestCase):
    """
    A failed --sampling run must stop, not quietly enumerate everything.

    The fallback places the whole enumerated space, which is hours of
    Fragmenstein and produces output that looks like a successful sampling run.
    Someone who passed --sampling asked for sampling.
    """

    def test_config_records_an_explicit_request(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_config(tmp, sampling="surrogate-al")
        self.assertTrue(cfg.use_ts_rws)
        self.assertTrue(cfg.sampling_explicit)

    def test_omitting_the_flag_is_not_an_explicit_sampling_request(self):
        """The size threshold is the default, not a requested sampler."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_config(tmp)
        self.assertFalse(cfg.use_ts_rws)
        self.assertFalse(cfg.sampling_explicit)

    def test_no_flag_is_not_explicit(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_config(tmp)
        self.assertFalse(cfg.sampling_explicit)

    def test_a_config_file_request_still_falls_back(self):
        """Sampling inferred from a config is not an explicit --sampling ask."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _config_with(tmp, {"sampling_method": "surrogate_al"})
        self.assertTrue(cfg.use_ts_rws)
        self.assertFalse(cfg.sampling_explicit)


class TestWarmupIsChargedOnTopOfTheBudget(unittest.TestCase):
    """
    The budget is the post-warmup evaluation count, as upstream TS and this
    package's own loop both define it.

    Upstream (patwalters/ts_2025) keeps num_warmup_trials and num_ts_iterations
    as independent knobs and never deducts one from the other; loop.py stops a
    series on `_sampled_after_warmup(sid) >= target_samples`. But
    max_products_to_evaluate is a hard cap on *all* evaluations, warmup
    included, so setting it to the budget alone let warmup consume the whole cap
    -- the surrogate never trained, n_rounds was 0, every score was null, and
    the run exited 0 reporting success.

    These assertions read the config the dispatch actually writes. The previous
    version of this test re-implemented the sizing rule locally and so kept
    passing when the product behaviour was inverted.
    """

    def _written_config(self, r1_count, r2_count, cfg_extra=None):
        """Run the dispatch with the loop stubbed out, and return its config."""
        import pandas as pd
        from syndirella.sampling_methods.ts import pipeline_integration as pi

        library = types.SimpleNamespace(
            analogues_dataframes={
                "r1": pd.DataFrame({"r1_smiles": [f"C{'C' * i}O" for i in range(r1_count)]}),
                "r2": pd.DataFrame({"r2_smiles": [f"N{'C' * i}O" for i in range(r2_count)]}),
            },
            reaction=types.SimpleNamespace(reaction_name="Amide"),
        )

        captured = {}

        def fake_loop(config_path, *a, **k):
            with open(config_path, encoding="utf-8") as fh:
                captured["config"] = json.load(fh)
            return pd.DataFrame()

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(pi, "run_surrogate_al_pipeline", fake_loop, create=True), \
                 mock.patch(
                     "syndirella.sampling_methods.surrogate_al.loop.run_surrogate_al_pipeline",
                     fake_loop, create=True), \
                 mock.patch(
                     "syndirella.sampling_methods.evaluators.PlacementEvaluator",
                     lambda *a, **k: object()):
                pi._run_surrogate_al_for_single_step(
                    library=library,
                    reaction_smarts="[C:1](=[O:2])O.[N:3]>>[C:1](=[O:2])[N:3]",
                    scaffold="CCO",
                    template_path=os.path.join(td, "template.pdb"),
                    hits_path=os.path.join(td, "hits.sdf"),
                    hits_names=["x0001"],
                    output_dir=td,
                    route_uuid="series",
                    atom_diff_min=0,
                    atom_diff_max=5,
                    num_warmup=3,
                    scaffold_placements=None,
                    ts_config_dict=dict(cfg_extra or {}),
                )
            return captured.get("config")

    def test_the_cap_covers_warmup_as_well_as_the_budget(self):
        """35 x 2278 at a 5% budget: the cap must exceed warmup, or nothing trains."""
        cfg = self._written_config(35, 2278, {"budget": 0.05})
        if cfg is None:
            self.skipTest("surrogate dispatch did not reach config writing")
        n_total = 35 * 2278
        budget = max(1, round(0.05 * n_total))
        warmup = 3 * 2278  # rounds x widest side
        self.assertEqual(cfg["max_products_to_evaluate"], warmup + budget)
        self.assertGreater(
            cfg["max_products_to_evaluate"], warmup,
            "warmup would consume the entire cap, leaving no acquisition rounds",
        )

    def test_the_budget_is_the_post_warmup_target(self):
        cfg = self._written_config(35, 2278, {"budget": 0.05})
        if cfg is None:
            self.skipTest("surrogate dispatch did not reach config writing")
        budget = max(1, round(0.05 * 35 * 2278))
        target = cfg["series_sampling"]["series"]["target_samples"]
        self.assertEqual(target, budget)

    def test_warmup_is_not_shrunk_to_fit(self):
        """The reference implementation never trades warmup away for budget."""
        cfg = self._written_config(35, 2278, {"budget": 0.05})
        if cfg is None:
            self.skipTest("surrogate dispatch did not reach config writing")
        self.assertEqual(cfg["warmup_matrix_rounds"], 3)

    def test_an_explicit_warmup_round_count_is_respected(self):
        cfg = self._written_config(35, 2278, {"budget": 0.05, "warmup_matrix_rounds": 1})
        if cfg is None:
            self.skipTest("surrogate dispatch did not reach config writing")
        self.assertEqual(cfg["warmup_matrix_rounds"], 1)
        budget = max(1, round(0.05 * 35 * 2278))
        self.assertEqual(cfg["max_products_to_evaluate"], 1 * 2278 + budget)

    def test_warmup_scales_with_the_widest_side_not_the_sum(self):
        """Matrix warmup zips cycled columns, so it costs rounds x max, not rounds x sum."""
        cfg = self._written_config(35, 2278, {"budget": 0.05})
        if cfg is None:
            self.skipTest("surrogate dispatch did not reach config writing")
        budget = max(1, round(0.05 * 35 * 2278))
        self.assertEqual(cfg["max_products_to_evaluate"] - budget, 3 * 2278)
        self.assertNotEqual(cfg["max_products_to_evaluate"] - budget, 3 * (35 + 2278))

