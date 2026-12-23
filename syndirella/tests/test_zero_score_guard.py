"""A sampling run that scores nothing must fail, not report success.

Four bugs on this branch ended the same way: a per-item failure logged as a
warning, a run that scored nothing or scored garbage, and exit 0.

  * pred_product_score, a column nothing read
  * SucosCnnVsEvaluator handed a Mol, keying its cache on a memory address and
    scoring every pose NaN
  * --cnn fast against GNINA < 1.3, rejected per batch and absorbed
  * PlacementEvaluator in the TS path, raising per pose for 2,642 poses over
    fourteen hours before writing a 1-byte CSV and saying "Pipeline complete."

The common factor is not the bugs. It is that nothing between the evaluator and
the pipeline's exit status ever asks whether the run produced anything.
"""

import unittest

import numpy as np
import pandas as pd

from syndirella.pipeline import _count_scored_products
from syndirella.utils.error import SamplingProducedNothingError


class TestCountScoredProducts(unittest.TestCase):

    def test_nothing_at_all(self):
        self.assertEqual(_count_scored_products(None), 0)
        self.assertEqual(_count_scored_products(pd.DataFrame()), 0)

    def test_rows_with_every_score_nan_count_as_nothing(self):
        """The shape the real failure took: a row per pose, no score in any."""
        df = pd.DataFrame({'name': list('abcde'), 'score': [np.nan] * 5})
        self.assertEqual(_count_scored_products(df), 0)

    def test_infinite_scores_are_not_scores(self):
        """inf passes notna() but is what an unguarded ratio produces."""
        df = pd.DataFrame({'score': [np.inf, -np.inf]})
        self.assertEqual(_count_scored_products(df), 0)

    def test_it_counts_only_the_finite_ones(self):
        df = pd.DataFrame({'score': [1.0, np.nan, np.inf, 2.0]})
        self.assertEqual(_count_scored_products(df), 2)

    def test_the_surrogate_column_name_is_recognized_too(self):
        """TS writes 'score'; the surrogate loop writes 'observed_score'."""
        df = pd.DataFrame({'observed_score': [0.5, np.nan, 0.7]})
        self.assertEqual(_count_scored_products(df), 2)

    def test_an_unrecognized_schema_is_given_the_benefit_of_the_doubt(self):
        """A renamed column must not stop a working pipeline.

        The guard cannot tell a renamed score column from a failed run, and
        halting a good run on a guess is worse than missing one bad run -- the
        empty and all-NaN cases above are what actually happen.
        """
        df = pd.DataFrame({'name': ['a', 'b'], 'something_else': [1, 2]})
        self.assertEqual(_count_scored_products(df), 2)


class TestTheErrorExplainsItself(unittest.TestCase):

    def test_it_distinguishes_no_rows_from_no_scores(self):
        """These have different causes and want different places to look."""
        no_rows = str(SamplingProducedNothingError(method='ts', n_rows=0))
        all_nan = str(SamplingProducedNothingError(method='ts', n_rows=2642))
        self.assertIn('no result rows were written at all', no_rows)
        self.assertIn('2642 result row(s)', all_nan)
        self.assertIn('none carried a finite score', all_nan)

    def test_it_names_the_method_and_where_to_look(self):
        message = str(SamplingProducedNothingError(
            method='surrogate_al', n_rows=0, output_dir='/tmp/run'))
        self.assertIn('surrogate_al', message)
        self.assertIn('/tmp/run', message)
        self.assertIn('per-pose warnings', message)


class TestTheGuardIsWired(unittest.TestCase):

    def test_the_pipeline_raises_only_for_an_explicit_sampling_request(self):
        """Without --sampling the pipeline may fall back; with it, it must not."""
        import inspect
        import syndirella.pipeline as pl
        src = inspect.getsource(pl)
        self.assertIn('SamplingProducedNothingError', src)
        self.assertIn('sampling_explicit and _scored == 0', src)

    def test_a_missing_evaluator_raises_rather_than_returning_empty(self):
        import inspect
        import syndirella.sampling_methods.ts.ts_main as ts_main
        src = inspect.getsource(ts_main.run_ts_pipeline)
        head = src[:src.find('reagent_lists')]
        self.assertNotIn('return pd.DataFrame()', head,
                         "an unusable evaluator must raise, not return an empty frame")


if __name__ == '__main__':
    unittest.main()


class TestScoredFractionReporting(unittest.TestCase):
    """"Scored N of M", and a warning when M dwarfs N.

    The zero-scores guard catches a total collapse. This catches the partial
    kind: a run where some systematic cause silently NaNs a large share of
    poses looks exactly like a run where that share of reagent pairs genuinely
    does not react, because evaluators return NaN with no log of their own in
    half the places they return it.
    """

    def setUp(self):
        from syndirella.sampling_methods import placement
        self.placement = placement

    def _capture(self, n_scored, n_attempted, context='Warmup'):
        with self.assertLogs('syndirella.sampling_methods.placement', level='INFO') as cm:
            self.placement.report_scored_fraction(
                n_scored, n_attempted, context=context)
        return cm.output

    def test_the_real_warmup_rate_does_not_warn(self):
        """37% is normal: most random reagent pairs do not enumerate or place.

        Measured in the SuCOS validation run: 848/2278, 818/2215, 797/2132.
        A threshold that fires here would be ignored within one run.
        """
        for scored, attempted in [(848, 2278), (818, 2215), (797, 2132)]:
            out = self._capture(scored, attempted)
            self.assertFalse(any('WARNING' in line for line in out),
                             f"{scored}/{attempted} is a normal warmup rate")

    def test_the_real_acquisition_rate_does_not_warn(self):
        """83-98% in the same run."""
        for scored, attempted in [(390, 398), (331, 398)]:
            out = self._capture(scored, attempted)
            self.assertFalse(any('WARNING' in line for line in out))

    def test_a_collapse_warns(self):
        out = self._capture(12, 2278)
        warnings = [line for line in out if 'WARNING' in line]
        self.assertEqual(len(warnings), 1)
        self.assertIn('0.5%', warnings[0])
        self.assertIn('20% floor', warnings[0])

    def test_scoring_none_says_so_distinctly(self):
        """Zero has its own message: the cause is systematic, not marginal."""
        out = self._capture(0, 2642)
        warnings = [line for line in out if 'WARNING' in line]
        self.assertEqual(len(warnings), 1)
        self.assertIn('scored none of 2642', warnings[0])
        self.assertIn('right kind for this path', warnings[0])

    def test_the_ratio_is_always_reported_even_when_healthy(self):
        """The shape of a run should be readable from its log without grepping."""
        out = self._capture(390, 398)
        self.assertTrue(any('scored 390 of 398 (98.0%)' in line for line in out))

    def test_nothing_attempted_is_not_a_division_error(self):
        out = self._capture(0, 0)
        self.assertTrue(any('nothing was attempted' in line for line in out))

    def test_the_threshold_sits_below_the_measured_warmup_rate(self):
        """Pins the relationship the threshold depends on."""
        self.assertLess(self.placement.LOW_SCORE_FRACTION_WARNING, 848 / 2278)

    def test_the_ts_warmup_path_reports_too(self):
        """It had no tally: the collapse was only visible by counting warnings."""
        import inspect
        import syndirella.sampling_methods.ts.ts_main as ts_main
        self.assertIn('report_scored_fraction', inspect.getsource(ts_main))
