"""
A paired run must score each series with its own chemistry.

training_mode 'across_series' and 'multitask' run several series through ONE
evaluator object. PlacementEvaluator places its own products, so it carries a
scaffold, a reaction and a protein template -- and its evaluate_batch took
(r1, r2, series_id) triples and dropped the series_id:

    results = place_and_score_pairs(
        [(r1, r2) for r1, r2, _ in items],
        reaction_smarts=self.reaction_smarts,   # one series' reaction
        scaffold=self.scaffold,                 # one series' scaffold

So series B's reagent pairs would have been placed against series A's scaffold.
Nothing raised: the pairs would fail to form a product and come back NaN, which
the loop treats as "no observation" -- a paired run that quietly learned
nothing about one of its two series.

evaluator_arg.series_overrides now builds one evaluator per series, and a
paired config that omits it is refused rather than run.
"""
import unittest

from syndirella.sampling_methods.evaluators import PerSeriesEvaluator
from syndirella.sampling_methods.surrogate_al.loop import load_evaluator


class _Recorder:
    """Stands in for a placing evaluator, recording what chemistry it was given."""

    instances = []

    def __init__(self, arg):
        self.scaffold = arg.get("scaffold")
        self.reaction_smarts = arg.get("reaction_smarts")
        self.n_cores = arg.get("n_cores")
        self.seen = []
        self.num_evaluations = 0
        _Recorder.instances.append(self)

    @property
    def counter(self):
        return self.num_evaluations

    def evaluate_batch(self, items):
        self.seen.extend(items)
        self.num_evaluations += len(items)
        # Score encodes which evaluator ran, so routing is observable.
        return [float(len(self.scaffold))] * len(items)

    def evaluate(self, input_data=None, r1_smiles=None, r2_smiles=None,
                 series_id=None, **kwargs):
        return self.evaluate_batch([(r1_smiles, r2_smiles, series_id)])[0]


class RoutingBySeries(unittest.TestCase):
    def setUp(self):
        _Recorder.instances = []
        import syndirella.sampling_methods.evaluators as ev
        ev._Recorder = _Recorder
        self.ev = ev

    def tearDown(self):
        delattr(self.ev, "_Recorder")

    def _build(self):
        return load_evaluator("_Recorder", {
            "n_cores": 4,                       # shared
            "series_overrides": {
                "SERIES_A": {"scaffold": "CCO", "reaction_smarts": "[C:1]>>[C:1]"},
                "SERIES_B": {"scaffold": "CCCCCCC", "reaction_smarts": "[N:1]>>[N:1]"},
            },
        })

    def test_overrides_build_one_evaluator_per_series(self):
        router = self._build()
        self.assertIsInstance(router, PerSeriesEvaluator)
        self.assertEqual(router.series_ids, ["SERIES_A", "SERIES_B"])

    def test_each_series_gets_its_own_chemistry(self):
        router = self._build()
        self.assertEqual(router.evaluator_for("SERIES_A").scaffold, "CCO")
        self.assertEqual(router.evaluator_for("SERIES_B").scaffold, "CCCCCCC")
        self.assertEqual(router.evaluator_for("SERIES_B").reaction_smarts, "[N:1]>>[N:1]")

    def test_shared_settings_reach_every_series(self):
        router = self._build()
        for sid in router.series_ids:
            self.assertEqual(router.evaluator_for(sid).n_cores, 4)

    def test_a_mixed_batch_is_split_and_reassembled_in_order(self):
        """The bug: one evaluator scored the whole batch with one scaffold."""
        router = self._build()
        items = [
            ("r1a", "r2a", "SERIES_A"),
            ("r1b", "r2b", "SERIES_B"),
            ("r1c", "r2c", "SERIES_A"),
        ]
        scores = router.evaluate_batch(items)
        # len("CCO") == 3 for A, len("CCCCCCC") == 7 for B
        self.assertEqual(scores, [3.0, 7.0, 3.0])

    def test_each_series_only_sees_its_own_pairs(self):
        router = self._build()
        router.evaluate_batch([
            ("r1a", "r2a", "SERIES_A"),
            ("r1b", "r2b", "SERIES_B"),
        ])
        self.assertEqual([i[2] for i in router.evaluator_for("SERIES_A").seen],
                         ["SERIES_A"])
        self.assertEqual([i[2] for i in router.evaluator_for("SERIES_B").seen],
                         ["SERIES_B"])

    def test_batching_is_one_call_per_series_not_per_product(self):
        """Placement is only affordable in batches; routing must not undo that."""
        router = self._build()
        calls = {"n": 0}
        for sid in router.series_ids:
            ev = router.evaluator_for(sid)
            original = ev.evaluate_batch

            def counted(items, _o=original):
                calls["n"] += 1
                return _o(items)

            ev.evaluate_batch = counted
        router.evaluate_batch([("r", "r", "SERIES_A")] * 5
                              + [("r", "r", "SERIES_B")] * 5)
        self.assertEqual(calls["n"], 2, "one placement call per series")

    def test_an_unconfigured_series_is_an_error_not_a_nan(self):
        router = self._build()
        with self.assertRaises(KeyError) as ctx:
            router.evaluate_batch([("r1", "r2", "SERIES_C")])
        self.assertIn("SERIES_C", str(ctx.exception))

    def test_counter_totals_across_series(self):
        router = self._build()
        router.evaluate_batch([("r", "r", "SERIES_A"), ("r", "r", "SERIES_B")])
        self.assertEqual(router.counter, 2)

    def test_no_overrides_still_builds_a_single_evaluator(self):
        """Independent runs give each series its own evaluator already."""
        ev = load_evaluator("_Recorder", {"scaffold": "CCO",
                                          "reaction_smarts": "[C:1]>>[C:1]"})
        self.assertNotIsInstance(ev, PerSeriesEvaluator)
        self.assertEqual(ev.scaffold, "CCO")


class PairedConfigsMustSaySeriesChemistry(unittest.TestCase):
    """A paired config that would score B against A's scaffold is refused."""

    @staticmethod
    def _config(**overrides):
        cfg = {
            "sampling_method": "surrogate_al",
            "surrogate_model": "ffnn_mve",
            "training_mode": "across_series",
            "across_series_groups": {
                "r1_pooled": ["A:r1", "B:r1"],
                "r2_pooled": ["A:r2", "B:r2"],
            },
            "series": [
                {"series_id": "A", "reagent_file_list": ["a1.csv", "a2.csv"]},
                {"series_id": "B", "reagent_file_list": ["b1.csv", "b2.csv"]},
            ],
            "num_warmup_trials": 1,
            "max_products_to_evaluate": 10,
            "evaluator_class_name": "PlacementEvaluator",
            "evaluator_arg": {"scaffold": "CCO"},
            "output": "/tmp/out",
            "results_filename": "r.csv",
        }
        cfg.update(overrides)
        return cfg

    def test_placing_evaluator_without_series_overrides_is_refused(self):
        from syndirella.sampling_methods.surrogate_al.loop import validate_config

        with self.assertRaises(ValueError) as ctx:
            validate_config(self._config())
        msg = str(ctx.exception)
        self.assertIn("series_overrides", msg)
        self.assertIn("scaffold", msg)

    def test_with_series_overrides_it_is_accepted(self):
        from syndirella.sampling_methods.surrogate_al.loop import validate_config

        cfg = self._config(evaluator_arg={
            "series_overrides": {
                "A": {"scaffold": "CCO"},
                "B": {"scaffold": "CCN"},
            }
        })
        validate_config(cfg)  # must not raise

    def test_a_lookup_evaluator_needs_no_overrides(self):
        """DatabaseLookupEvaluator keys on series itself; the paper used it."""
        from syndirella.sampling_methods.surrogate_al.loop import validate_config

        cfg = self._config(evaluator_class_name="DatabaseLookupEvaluator",
                           evaluator_arg={"parquet_path": "x.parquet"})
        validate_config(cfg)  # must not raise

    def test_an_independent_run_needs_no_overrides(self):
        """Each series gets its own evaluator there, so there is nothing to route."""
        from syndirella.sampling_methods.surrogate_al.loop import validate_config

        cfg = self._config(training_mode="independent")
        cfg.pop("across_series_groups")
        validate_config(cfg)  # must not raise


if __name__ == "__main__":
    unittest.main()
