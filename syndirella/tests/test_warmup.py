"""Matrix warmup, now shared by surrogate AL and placement-backed TS.

TS used to warm up with `num_warmup` trials for every reagent in every
component, costing num_warmup * (n_r1 + n_r2); surrogate AL used matrix warmup,
costing rounds * max(n_r1, n_r2). On the 35 x 2278 validation target that was
11,565 against 6,834 -- so the same --budget bought very different runs
depending on which sampler was named. Both now use the rule below.
"""

import inspect
import math
import random
import unittest

from syndirella.sampling_methods.warmup import (
    DEFAULT_WARMUP_MATRIX_ROUNDS,
    estimate_warmup_cost,
    matrix_warmup_round,
    warmup_cost_detail,
)


def _old_inline_rule(r1_list, r2_list):
    """The surrogate loop's warmup, verbatim as it was before extraction.

    Kept so the shared helper can be shown to behave identically: surrogate AL
    reproduced the paper's runs, and moving this code must not change a pair.
    """
    r1_list = list(r1_list)
    r2_list = list(r2_list)
    n = max(len(r1_list), len(r2_list))
    random.shuffle(r1_list)
    random.shuffle(r2_list)
    r1_col = (r1_list * math.ceil(n / len(r1_list)))[:n]
    r2_col = (r2_list * math.ceil(n / len(r2_list)))[:n]
    return list(zip(r1_col, r2_col))


class TestMatrixWarmupRound(unittest.TestCase):

    def test_extraction_changed_no_pair(self):
        """The whole point: surrogate AL behaviour is untouched by the move."""
        r1 = [f'a{i}' for i in range(35)]
        r2 = [f'b{i}' for i in range(2278)]
        random.seed(1234)
        before = [_old_inline_rule(r1, r2) for _ in range(3)]
        random.seed(1234)
        after = [matrix_warmup_round(r1, r2) for _ in range(3)]
        self.assertEqual(before, after)

    def test_a_round_costs_the_widest_side(self):
        pairs = matrix_warmup_round(['a', 'b', 'c'], [f'x{i}' for i in range(10)])
        self.assertEqual(len(pairs), 10)

    def test_every_reagent_on_the_wide_side_appears(self):
        wide = [f'x{i}' for i in range(10)]
        pairs = matrix_warmup_round(['a', 'b'], wide)
        self.assertEqual(sorted(p[1] for p in pairs), sorted(wide))

    def test_the_narrow_side_is_cycled_not_dropped(self):
        pairs = matrix_warmup_round(['a', 'b'], [f'x{i}' for i in range(10)])
        self.assertEqual(set(p[0] for p in pairs), {'a', 'b'})

    def test_an_empty_side_yields_nothing_rather_than_raising(self):
        """len(r1) == 0 would be a ZeroDivisionError in the cycling step."""
        self.assertEqual(matrix_warmup_round([], ['x']), [])
        self.assertEqual(matrix_warmup_round(['a'], []), [])

    def test_the_inputs_are_not_shuffled_in_place(self):
        """The caller passes reagent stores; reordering them would be a bug."""
        r1 = ['a', 'b', 'c', 'd', 'e']
        before = list(r1)
        matrix_warmup_round(r1, ['x', 'y'])
        self.assertEqual(r1, before)


class TestWarmupCost(unittest.TestCase):

    def test_cost_is_rounds_times_the_widest_side(self):
        self.assertEqual(estimate_warmup_cost([['r'] * 35, ['r'] * 2278], 3), 6834)

    def test_the_old_ts_rule_would_have_cost_much_more(self):
        """Documents the divergence this change removes."""
        n_r1, n_r2 = 35, 2278
        old_ts = 5 * (n_r1 + n_r2)
        shared = estimate_warmup_cost([['r'] * n_r1, ['r'] * n_r2], 3)
        self.assertEqual(old_ts, 11565)
        self.assertEqual(shared, 6834)
        self.assertLess(shared, old_ts)

    def test_the_detail_string_names_the_widest_side(self):
        detail = warmup_cost_detail([['r'] * 35, ['r'] * 2278], 3)
        self.assertIn('3 rounds', detail)
        self.assertIn('2278', detail)

    def test_one_round_is_singular(self):
        self.assertIn('1 round x', warmup_cost_detail([['r'], ['r'] * 9], 1))

    def test_default_rounds_matches_surrogate_al(self):
        self.assertEqual(DEFAULT_WARMUP_MATRIX_ROUNDS, 3)


class TestBothSamplersUseIt(unittest.TestCase):

    def test_surrogate_loop_calls_the_shared_helper(self):
        import syndirella.sampling_methods.surrogate_al.loop as loop
        self.assertIn('matrix_warmup_round(', inspect.getsource(loop))

    def test_ts_calls_the_shared_helper(self):
        import syndirella.sampling_methods.ts.ts_main as ts_main
        self.assertIn('matrix_warmup_round(', inspect.getsource(ts_main))

    def test_ts_takes_the_same_rounds_parameter(self):
        from syndirella.sampling_methods.ts.ts_main import run_ts_pipeline
        self.assertIn('warmup_matrix_rounds',
                      inspect.signature(run_ts_pipeline).parameters)

    def test_tabular_ts_is_deliberately_untouched(self):
        """run-tabular-ts reproduces the manuscript and keeps its own warmup."""
        import syndirella.sampling_methods.ts.tabular_ts_sampler as tab
        self.assertNotIn('matrix_warmup_round', inspect.getsource(tab))


if __name__ == '__main__':
    unittest.main()
