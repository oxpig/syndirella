"""
The TS acquisition budget must count products SCORED, not picks attempted.

Surrogate AL has always counted this way (loop.py: `while
len(evaluated_products) < max_products`). TS counted attempts instead
(`for iteration in range(num_iterations)`), so a pick whose product fell
outside the atom-difference window consumed budget while scoring nothing.
In the first from-scratch `--sampling ts` run, 174 of 200 acquisition picks
died that way and `--budget 200` delivered 26 scored products. The manuscript
compares the two methods at the same budget, so they have to mean the same
thing.

These tests drive the real acquisition loop with `_run_ts_iteration` stubbed,
so they fail against the old `for`-loop implementation rather than restating
the new one.
"""
import tempfile
import unittest


class _StubLibrary:
    """ts_main only reads `.id` off the library once reagents are stubbed."""

    id = "stub-library"


class _StubEvaluator:
    """ts_main resolves evaluators by bare class name off the evaluators module."""

    def __init__(self, arg):
        self.num_evaluations = 0

    @property
    def counter(self):
        return self.num_evaluations

    def evaluate(self, *a, **k):
        return 0.0


class TsBudgetCountsScoredProducts(unittest.TestCase):
    def setUp(self):
        from syndirella.sampling_methods import evaluators
        from syndirella.sampling_methods.ts import ts_main

        self.ts_main = ts_main
        self.evaluators = evaluators
        evaluators._StubEvaluator = _StubEvaluator

        self._orig_reagents = ts_main.get_reagent_lists_from_library
        self._orig_warmup = ts_main._precalculate_warmup_products
        self._orig_iter = ts_main._run_ts_iteration

        ts_main.get_reagent_lists_from_library = lambda library: [
            ["CCO", "CCN", "CCC"],
            ["c1ccccc1", "c1ccncc1", "c1ccsc1"],
        ]
        # No warmup: these tests are about the acquisition loop only.
        ts_main._precalculate_warmup_products = lambda *a, **k: ([], [])

        self.tmp = tempfile.mkdtemp()
        self.attempts = 0

    def tearDown(self):
        self.ts_main.get_reagent_lists_from_library = self._orig_reagents
        self.ts_main._precalculate_warmup_products = self._orig_warmup
        self.ts_main._run_ts_iteration = self._orig_iter
        delattr(self.evaluators, "_StubEvaluator")

    def _install_iteration(self, scores_on):
        """Stub an iteration that scores only when `scores_on(attempt)` is true."""

        def fake(**kwargs):
            self.attempts += 1
            if scores_on(self.attempts):
                return [{"score": 0.5, "smiles": "CCO", "is_warmup": False}]
            return []  # product fell outside the atom-difference window

        self.ts_main._run_ts_iteration = fake
        return fake

    def _run(self, num_iterations):
        return self.ts_main.run_ts_pipeline(
            library=_StubLibrary(),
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
            num_iterations=num_iterations,
            num_warmup=0,
            warmup_matrix_rounds=1,
        )

    def test_every_pick_scoring_spends_the_budget_exactly(self):
        """With no failures, budget N still means N scored products."""
        self._install_iteration(lambda n: True)
        df = self._run(5)
        self.assertEqual(len(df), 5)
        self.assertEqual(self.attempts, 5)

    def test_failed_picks_do_not_consume_budget(self):
        """
        The bug: 3 in 4 picks score nothing, so the old loop delivered a
        quarter of the budget. The loop must keep going until the budget is met.
        """
        self._install_iteration(lambda n: n % 4 == 0)
        df = self._run(5)
        self.assertEqual(len(df), 5, "budget must be counted in scored products")
        self.assertEqual(self.attempts, 20, "it takes 20 picks to score 5")

    def test_attempts_are_capped_when_nothing_ever_scores(self):
        """A dead space must terminate, not spin forever."""
        self._install_iteration(lambda n: False)
        df = self._run(5)
        self.assertEqual(len(df), 0)
        self.assertEqual(
            self.attempts,
            5 * self.ts_main.ACQUISITION_ATTEMPT_MULTIPLIER,
            "the loop must stop at the attempt cap",
        )

    def test_a_shortfall_is_reported_not_silent(self):
        """The old run exited 0 after delivering 13% of the budget."""
        self._install_iteration(lambda n: False)
        with self.assertLogs("syndirella.sampling_methods.ts.ts_main", level="WARNING") as cm:
            self._run(5)
        joined = "\n".join(cm.output)
        self.assertIn("short of the budget", joined)

    def test_surrogate_al_counts_the_same_way(self):
        """
        The two methods are compared at the same budget in the manuscript, so if
        surrogate AL ever stops counting evaluated products this must be caught.
        """
        import inspect
        from syndirella.sampling_methods.surrogate_al import loop

        src = inspect.getsource(loop)
        self.assertIn(
            "while len(evaluated_products) < max_products",
            src,
            "surrogate AL must still bound its budget by products evaluated",
        )


if __name__ == "__main__":
    unittest.main()
