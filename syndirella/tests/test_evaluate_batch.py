"""
Tests for batched evaluation (Phase 2a).

The invariant these protect: batching changes how fast products are scored, not
what they score. The Phase 5 reproduction depends on it, because
DatabaseLookupEvaluator inherits the default looping evaluate_batch and must stay
bit-identical to the unbatched path.
"""

import unittest

import pandas as pd

from syndirella.sampling_methods.evaluators import Evaluator
from syndirella.sampling_methods.surrogate_al.loop import (
    _prefetch_scores,
    _safe_evaluate,
)


class RecordingEvaluator(Evaluator):
    """Evaluator that records every per-product call it receives."""

    def __init__(self, scores=None):
        self.calls = []
        self._scores = scores or {}

    def evaluate(self, row, r1_smiles=None, r2_smiles=None, series_id=None):
        self.calls.append((r1_smiles, r2_smiles, series_id))
        return self._scores.get((r1_smiles, r2_smiles, series_id), float(len(self.calls)))

    @property
    def counter(self):
        return len(self.calls)


class RaisingBatchEvaluator(RecordingEvaluator):
    def evaluate_batch(self, items):
        raise RuntimeError("batch backend unavailable")


class ShortBatchEvaluator(RecordingEvaluator):
    def evaluate_batch(self, items):
        return [1.0]  # too few scores, whatever the batch size


ITEMS = [("r1a", "r2a", "s1"), ("r1b", "r2b", "s2"), ("r1c", "r2c", "s1")]
SCORES = {
    ("r1a", "r2a", "s1"): 0.25,
    ("r1b", "r2b", "s2"): -1.5,
    ("r1c", "r2c", "s1"): 3.0,
}


class TestDefaultEvaluateBatch(unittest.TestCase):
    def test_default_loops_over_evaluate_in_order(self):
        ev = RecordingEvaluator(SCORES)
        out = ev.evaluate_batch(ITEMS)
        self.assertEqual(ev.calls, ITEMS)
        self.assertEqual(out, [SCORES[i] for i in ITEMS])

    def test_default_counts_one_evaluation_per_item(self):
        ev = RecordingEvaluator(SCORES)
        ev.evaluate_batch(ITEMS)
        self.assertEqual(ev.counter, len(ITEMS))


class TestBatchedMatchesUnbatched(unittest.TestCase):
    def test_same_scores_and_same_call_count(self):
        unbatched_ev = RecordingEvaluator(SCORES)
        unbatched = [_safe_evaluate(unbatched_ev, r1, r2, sid) for r1, r2, sid in ITEMS]

        batched_ev = RecordingEvaluator(SCORES)
        cache = {}
        _prefetch_scores(batched_ev, ITEMS, cache)
        batched = [
            _safe_evaluate(batched_ev, r1, r2, sid, cache=cache) for r1, r2, sid in ITEMS
        ]

        self.assertEqual(unbatched, batched)
        self.assertEqual(batched_ev.counter, unbatched_ev.counter)

    def test_cache_hit_does_not_call_evaluate_again(self):
        ev = RecordingEvaluator(SCORES)
        cache = {}
        _prefetch_scores(ev, ITEMS, cache)
        calls_after_prefetch = ev.counter
        for r1, r2, sid in ITEMS:
            _safe_evaluate(ev, r1, r2, sid, cache=cache)
        self.assertEqual(ev.counter, calls_after_prefetch)

    def test_consumed_entries_are_popped(self):
        ev = RecordingEvaluator(SCORES)
        cache = {}
        _prefetch_scores(ev, ITEMS, cache)
        self.assertEqual(len(cache), len(ITEMS))
        for r1, r2, sid in ITEMS:
            _safe_evaluate(ev, r1, r2, sid, cache=cache)
        self.assertEqual(cache, {})

    def test_prefetch_skips_already_cached_items(self):
        ev = RecordingEvaluator(SCORES)
        cache = {ITEMS[0]: 99.0}
        _prefetch_scores(ev, ITEMS, cache)
        self.assertNotIn(ITEMS[0], ev.calls)
        self.assertEqual(cache[ITEMS[0]], 99.0)


class TestPrefetchFallback(unittest.TestCase):
    def test_raising_batch_falls_back_to_per_product(self):
        ev = RaisingBatchEvaluator(SCORES)
        cache = {}
        _prefetch_scores(ev, ITEMS, cache)
        self.assertEqual(cache, {})
        scores = [_safe_evaluate(ev, r1, r2, sid, cache=cache) for r1, r2, sid in ITEMS]
        self.assertEqual(scores, [SCORES[i] for i in ITEMS])

    def test_short_batch_falls_back_to_per_product(self):
        ev = ShortBatchEvaluator(SCORES)
        cache = {}
        _prefetch_scores(ev, ITEMS, cache)
        self.assertEqual(cache, {})
        scores = [_safe_evaluate(ev, r1, r2, sid, cache=cache) for r1, r2, sid in ITEMS]
        self.assertEqual(scores, [SCORES[i] for i in ITEMS])


class TestNaNHandling(unittest.TestCase):
    def test_nan_from_batch_is_preserved(self):
        ev = RecordingEvaluator({ITEMS[0]: float("nan")})
        cache = {}
        _prefetch_scores(ev, [ITEMS[0]], cache)
        score = _safe_evaluate(ev, *ITEMS[0], cache=cache)
        self.assertTrue(pd.isna(score))


if __name__ == "__main__":
    unittest.main()
