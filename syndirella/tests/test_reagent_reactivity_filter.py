"""
Reagents the reaction cannot act on must not reach the sampler.

Database search returns analogues by similarity, so many of them do not carry
the group the reaction needs. The library already computes and stores this as
`<prefix>_<reaction>_num_matches`, but `get_reagent_lists_from_library` read
only `<prefix>_smiles`, so sampling spent picks on reagents that can never
form a product.

Measured on the EV-A71 2A validation series: 1,411 of 2,278 r2 reagents had
num_matches == 0, and across 2,642 attempts not one of them ever produced a
product, while 852 of the 867 that did match produced one. The stored count is
an exact predictor. Dropping them also corrects the product space from
35 x 2,278 = 79,730 to 35 x 867 = 30,345, which is the denominator --budget is
a fraction of.
"""
import logging
import unittest

import pandas as pd

from syndirella.sampling_methods.reagent_utils import get_reagent_lists_from_library

REACTION = "Amide_Schotten-Baumann_with_amine"


def _frame(prefix, smiles, matches, other_prefix=None):
    """A frame shaped like the library's, including the OTHER position's flag."""
    data = {
        f"{prefix}_smiles": list(smiles),
        f"{prefix}_{REACTION}": [m > 0 for m in matches],
        f"{prefix}_{REACTION}_num_matches": list(matches),
        f"{prefix}_is_previous_product": [False] * len(smiles),
    }
    if other_prefix:
        # The real r1 frame carries r2's boolean flag too -- filtering on the
        # wrong position's column would silently drop the wrong reagents.
        data[f"{other_prefix}_{REACTION}"] = [False] * len(smiles)
    return pd.DataFrame(data)


class _Library:
    def __init__(self, frames):
        self.analogues_dataframes = frames


class UnreactiveReagentsAreDropped(unittest.TestCase):
    def _library(self, r1_matches, r2_matches):
        r1 = _frame("r1", [f"CC(=O)Cl{i}" for i in range(len(r1_matches))],
                    r1_matches, other_prefix="r2")
        r2 = _frame("r2", [f"NCC{i}" for i in range(len(r2_matches))],
                    r2_matches, other_prefix="r1")
        return _Library({"r1": (r1, ()), "r2": (r2, ())})

    def test_zero_match_reagents_are_dropped(self):
        out = get_reagent_lists_from_library(self._library([1, 1], [1, 0, 0, 2]))
        self.assertEqual([len(x) for x in out], [2, 2],
                         "the two r2 reagents with num_matches == 0 must go")

    def test_the_surviving_reagents_are_the_matching_ones(self):
        out = get_reagent_lists_from_library(self._library([1], [0, 3, 0]))
        self.assertEqual(out[1], ["NCC1"], "only index 1 matched")

    def test_the_other_positions_flag_is_not_used_to_filter(self):
        """
        An r1 frame carries r2's flag. Filtering on it would drop every r1.
        """
        out = get_reagent_lists_from_library(self._library([1, 1, 1], [1]))
        self.assertEqual(len(out[0]), 3, "all three r1 reagents match for r1")

    def test_nan_counts_count_as_unreactive(self):
        out = get_reagent_lists_from_library(self._library([1], [1, float("nan")]))
        self.assertEqual(len(out[1]), 1)

    def test_a_position_with_nothing_reactive_is_refused_not_run_empty(self):
        """Returning an empty list would start a sampling run with no space."""
        with self.assertLogs("syndirella.sampling_methods.reagent_utils",
                             level="WARNING") as cm:
            out = get_reagent_lists_from_library(self._library([1], [0, 0]))
        self.assertIsNone(out)
        self.assertIn("none that the reaction can act on", "\n".join(cm.output))

    def test_a_library_without_counts_keeps_every_reagent(self):
        """Older libraries carry no count column; do not guess."""
        r1 = pd.DataFrame({"r1_smiles": ["CC(=O)Cl", "CCC(=O)Cl"]})
        r2 = pd.DataFrame({"r2_smiles": ["NCC", "NCCC", "NCCCC"]})
        out = get_reagent_lists_from_library(_Library({"r1": (r1, ()), "r2": (r2, ())}))
        self.assertEqual([len(x) for x in out], [2, 3])


class TheSpaceSizeIsStated(unittest.TestCase):
    """A budget given as a fraction of "the space" must say which space."""

    def _run_and_log(self, r2_matches):
        r1 = _frame("r1", ["CC(=O)Cl"], [1], other_prefix="r2")
        r2 = _frame("r2", [f"NCC{i}" for i in range(len(r2_matches))], r2_matches,
                    other_prefix="r1")
        lib = _Library({"r1": (r1, ()), "r2": (r2, ())})
        with self.assertLogs("syndirella.sampling_methods.reagent_utils",
                             level="INFO") as cm:
            get_reagent_lists_from_library(lib)
        return "\n".join(cm.output)

    def test_both_sizes_are_reported_when_reagents_were_dropped(self):
        out = self._run_and_log([1, 1, 0, 0])
        self.assertIn("Reactive product space: 2", out)
        self.assertIn("down from 4", out)

    def test_one_size_is_reported_when_nothing_was_dropped(self):
        out = self._run_and_log([1, 1])
        self.assertIn("Product space: 2", out)
        self.assertNotIn("down from", out)


if __name__ == "__main__":
    unittest.main()
