"""--budget: a fraction or an absolute count, always post-warmup.

Two bugs motivate this file. `--budget` was validated as a fraction in (0, 1],
so an absolute product count was reachable only through a JSON config; and the
`--sampling ts` path never read the budget at all -- num_iterations came from
ts_rws_num_iterations (default 1000), so `--sampling ts --budget 0.05` scored
1000 products no matter how large the space was. Neither was caught by a unit
test, because nothing had run `--sampling ts` end to end.
"""

import inspect
import unittest

from syndirella.sampling_methods.budget import (
    DEFAULT_BUDGET_FRACTION,
    budget_from_config,
    describe_cost,
    resolve_budget,
)


class TestResolveBudget(unittest.TestCase):

    def test_a_fraction_scales_with_the_space(self):
        self.assertEqual(resolve_budget(0.05, 79730), 3986)
        self.assertEqual(resolve_budget(0.05, 1000), 50)

    def test_a_count_above_one_is_taken_literally(self):
        """The whole point of the second spelling: 5000 means 5000 products."""
        self.assertEqual(resolve_budget(5000, 79730), 5000)
        self.assertEqual(resolve_budget(5000, 1000), 1000, "capped at the space size")

    def test_exactly_one_is_the_whole_space_not_one_product(self):
        """The documented edge of letting one flag carry both meanings."""
        self.assertEqual(resolve_budget(1, 79730), 79730)

    def test_none_falls_back_to_the_default_fraction(self):
        self.assertEqual(resolve_budget(None, 79730),
                         resolve_budget(DEFAULT_BUDGET_FRACTION, 79730))

    def test_a_fractional_count_is_refused_rather_than_rounded(self):
        """2.5 products is a typo, not an instruction."""
        with self.assertRaises(ValueError) as ctx:
            resolve_budget(2.5, 1000)
        self.assertIn('whole number', str(ctx.exception))

    def test_zero_and_negative_are_refused(self):
        for bad in (0, -1, -0.5):
            with self.assertRaises(ValueError):
                resolve_budget(bad, 1000)

    def test_an_empty_space_is_refused(self):
        with self.assertRaises(ValueError):
            resolve_budget(0.05, 0)

    def test_a_tiny_fraction_still_scores_something(self):
        self.assertEqual(resolve_budget(1e-9, 100), 1)

    def test_config_spelling_matches_the_flag(self):
        self.assertEqual(budget_from_config({'budget': 0.05}, 79730), 3986)
        self.assertEqual(budget_from_config({'budget': 500}, 79730), 500)
        self.assertEqual(budget_from_config({}, 79730), 3986)


class TestDescribeCost(unittest.TestCase):

    def test_the_total_is_budget_plus_warmup_not_budget_alone(self):
        line = describe_cost(3986, 6834, 79730, '3 rounds x 2278 reagents')
        self.assertIn('3986', line)
        self.assertIn('6834', line)
        self.assertIn('10820', line)          # the sum, which is what it costs
        self.assertIn('charged on top', line)

    def test_it_names_both_percentages(self):
        line = describe_cost(3986, 6834, 79730, 'detail')
        self.assertIn('5.00%', line)          # acquisition
        self.assertIn('13.57%', line)         # with warmup


class TestTsHonoursTheBudget(unittest.TestCase):

    def test_run_ts_pipeline_accepts_a_budget(self):
        """It used to take num_iterations only, and ignore cfg['budget'].

        A signature check rather than a full run: the regression is that the
        parameter is absent, and a placement-backed TS run costs hours.
        """
        from syndirella.sampling_methods.ts.ts_main import run_ts_pipeline
        params = inspect.signature(run_ts_pipeline).parameters
        self.assertIn('budget', params)
        self.assertIsNone(params['budget'].default,
                          "budget must default to None so num_iterations still works")

    def test_the_ts_branch_passes_the_budget_through(self):
        """Guards the wiring, which is where the bug actually lived."""
        import syndirella.sampling_methods.ts.pipeline_integration as pi
        source = inspect.getsource(pi)
        self.assertIn('budget=cfg_budget', source)


if __name__ == '__main__':
    unittest.main()


class TestWarmupRoundsFlag(unittest.TestCase):
    """--warmup_rounds, the other half of what a run costs.

    --budget sizes acquisition only. Warmup was reachable only through a JSON
    config, so on the 35 x 2278 validation space `--budget 200` still cost 7,034
    placements -- warmup was 97% of the run and the user had no way to change it
    from the command line.
    """

    @staticmethod
    def _config(tmp, **kw):
        from syndirella.tests.test_sampling_dispatch import _make_config
        return _make_config(tmp, **kw)

    def test_it_reaches_the_shared_config_key(self):
        """Both samplers read warmup_matrix_rounds; the flag must set that."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._config(tmp, sampling='surrogate-al', warmup_rounds=1)
        self.assertEqual(cfg.ts_config_dict['warmup_matrix_rounds'], 1)

    def test_it_reaches_the_ts_path_too(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._config(tmp, sampling='ts', warmup_rounds=2)
        self.assertEqual(cfg.ts_config_dict['warmup_matrix_rounds'], 2)

    def test_omitting_it_leaves_the_default_alone(self):
        """Absent means absent, not 3: the samplers own the default."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._config(tmp, sampling='surrogate-al')
        self.assertNotIn('warmup_matrix_rounds', cfg.ts_config_dict or {})

    def test_zero_rounds_is_refused(self):
        """No warmup means no training data, and a run that exits 0 regardless."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx:
                self._config(tmp, sampling='ts', warmup_rounds=0)
        self.assertIn('at least 1', str(ctx.exception))

    def test_one_round_costs_a_single_pass_over_the_wide_side(self):
        """What the flag buys, in placements."""
        from syndirella.sampling_methods.warmup import estimate_warmup_cost
        sides = [['r'] * 35, ['r'] * 2278]
        self.assertEqual(estimate_warmup_cost(sides, 1), 2278)
        self.assertEqual(estimate_warmup_cost(sides, 3), 6834)


class TestTsScoresWithAPoseEvaluator(unittest.TestCase):
    """--sampling ts must get a pose evaluator, not PlacementEvaluator.

    ts_main places its own products (fitter.fit_products) and then scores the
    poses, so placement.evaluate_pose hands the evaluator a pose path and its
    SMILES. PlacementEvaluator instead takes reagent SMILES and places products
    itself, so it raised "needs r1_smiles and r2_smiles" for every pose. A real
    run placed 2,642 products over fourteen hours, scored none, wrote a 1-byte
    CSV and reported success.
    """

    def test_the_ts_branch_does_not_ask_for_placement_evaluator(self):
        import inspect
        import syndirella.sampling_methods.ts.pipeline_integration as pi
        src = inspect.getsource(pi)
        ts_branch = src.split("if method.lower() == 'ts':")[1].split("elif method.lower()")[0]
        self.assertNotIn('"PlacementEvaluator"', ts_branch)
        self.assertIn('_default_pose_evaluator(', ts_branch)

    def test_evaluate_pose_passes_no_reagent_smiles(self):
        """Why a PlacementEvaluator can never work there -- pins the reason."""
        import inspect
        from syndirella.sampling_methods import placement
        src = inspect.getsource(placement.evaluate_pose)
        self.assertNotIn('r1_smiles', src)

    def test_a_pose_evaluator_accepts_what_evaluate_pose_sends(self):
        """SucosEvaluator must tolerate the ddG/rmsd/LE kwargs it is handed."""
        import inspect
        from syndirella.sampling_methods.evaluators import SucosEvaluator
        params = inspect.signature(SucosEvaluator.evaluate).parameters
        self.assertTrue(any(p.kind == inspect.Parameter.VAR_KEYWORD
                            for p in params.values()),
                        "evaluate must take **kwargs to accept evaluate_pose's extras")
