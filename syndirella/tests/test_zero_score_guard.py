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

    def test_the_surrogate_column_name_is_recognised_too(self):
        """TS writes 'score'; the surrogate loop writes 'observed_score'."""
        df = pd.DataFrame({'observed_score': [0.5, np.nan, 0.7]})
        self.assertEqual(_count_scored_products(df), 2)

    def test_an_unrecognised_schema_is_given_the_benefit_of_the_doubt(self):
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
