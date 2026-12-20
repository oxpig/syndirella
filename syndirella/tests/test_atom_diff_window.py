"""
The atom-difference window belongs to hand-run elaboration, not to sampling.

The window keeps elaborations growing outward from the scaffold, which is what
you want when a person is elaborating a hit by hand. `num_atom_diff` is signed
(product - scaffold) despite `calc_num_atom_diff_absolute`'s name, so the
default atom_diff_min of 0 cut every product SMALLER than the scaffold. Under
--sampling that was charged to the budget: in the first from-scratch
`--sampling ts` run, 174 of 200 acquisition picks formed a product and then had
it discarded by the window, delivering 26 of a budget of 200.

So: --sampling ignores the window entirely, and hand-run elaboration keeps it.
Both halves are tested here -- the second matters as much as the first, since
the original behaviour has to be preserved for anyone running Syndirella-1 style.
"""
import logging
import unittest

import pandas as pd


def _products(diffs):
    return pd.DataFrame({
        "smiles": [f"C{i}" for i in range(len(diffs))],
        "name": [f"p{i}" for i in range(len(diffs))],
        "num_atom_diff": list(diffs),
    })


class _StubLibrary:
    current_step = 1
    num_steps = 1

    class reaction:
        scaffold = "CCO"


class SynthesizerWindow(unittest.TestCase):
    """filter_products is where enumerated products meet the window."""

    def _make(self, skip_filtering):
        from syndirella.slipper.slipper_synthesizer.SlipperSynthesizer import SlipperSynthesizer

        s = object.__new__(SlipperSynthesizer)
        s.library = _StubLibrary()
        s.skip_filtering = skip_filtering
        s.atom_diff_min = 0
        s.atom_diff_max = 10
        s.route_uuid = "uuid"
        s.logger = logging.getLogger("test.synth")
        return s

    # -3 and -1 are smaller than the scaffold; 25 is far bigger than the max.
    DIFFS = [-3, -1, 0, 4, 25]

    def test_sampling_keeps_products_smaller_than_the_scaffold(self):
        """The exact case that cost 174 of 200 picks."""
        out = self._make(skip_filtering=True).filter_products(_products(self.DIFFS))
        self.assertEqual(sorted(out["num_atom_diff"]), sorted(self.DIFFS))

    def test_sampling_keeps_products_far_bigger_than_the_max(self):
        out = self._make(skip_filtering=True).filter_products(_products(self.DIFFS))
        self.assertIn(25, list(out["num_atom_diff"]))

    def test_hand_run_elaboration_still_applies_the_window(self):
        """Syndirella-1 behaviour must be untouched."""
        out = self._make(skip_filtering=False).filter_products(_products(self.DIFFS))
        self.assertEqual(sorted(out["num_atom_diff"]), [0, 4],
                         "normal mode must still cut outside 0..10")

    def test_sampling_reports_what_it_would_have_cut(self):
        with self.assertLogs("test.synth", level="INFO") as cm:
            self._make(skip_filtering=True).filter_products(_products(self.DIFFS))
        joined = "\n".join(cm.output)
        self.assertIn("not applied", joined)
        self.assertIn("3 would have been cut", joined, "-3, -1 and 25 are outside 0..10")


class FitterWindow(unittest.TestCase):
    """_prepare_input_df is where products meet the window again before placement."""

    DIFFS = [-3, -1, 0, 4, 25]

    def _make(self, skip_pose_filtering):
        from syndirella.slipper.SlipperFitter import SlipperFitter

        f = object.__new__(SlipperFitter)
        f.final_products = _products(self.DIFFS)
        f.skip_pose_filtering = skip_pose_filtering
        f.atom_diff_min = 0
        f.atom_diff_max = 10
        f.expand_isomers = False
        f.batch_num = 10000
        f.logger = logging.getLogger("test.fitter")
        return f

    def test_sampling_places_every_product(self):
        out = self._make(skip_pose_filtering=True)._prepare_input_df()
        self.assertEqual(len(out), len(self.DIFFS))

    def test_hand_run_elaboration_still_applies_the_window(self):
        out = self._make(skip_pose_filtering=False)._prepare_input_df()
        self.assertEqual(len(out), 2, "normal mode must still cut outside 0..10")


class PipelineSaysTheFlagsAreIgnored(unittest.TestCase):
    """Ignoring a flag silently is how the budget bug stayed hidden for a run."""

    @staticmethod
    def _cfg(tmpdir, **overrides):
        from syndirella.constants import (RetrosynthesisTool, DatabaseSearchTool,
                                          ATOM_DIFF_MIN_DEFAULT, ATOM_DIFF_MAX_DEFAULT)
        from syndirella.pipeline import PipelineConfig

        kwargs = dict(
            csv_path="in.csv",
            output_dir=tmpdir,
            template_dir="t",
            hits_path="h.sdf",
            batch_num=100,
            atom_diff_min=ATOM_DIFF_MIN_DEFAULT,
            atom_diff_max=ATOM_DIFF_MAX_DEFAULT,
            scaffold_place_num=3,
            retro_tool=list(RetrosynthesisTool)[0],
            db_search_tool=list(DatabaseSearchTool)[0],
        )
        kwargs.update(overrides)
        return PipelineConfig(**kwargs)

    def test_setting_the_window_under_sampling_warns(self):
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            with self.assertLogs("syndirella.pipeline", level="WARNING") as cm:
                self._cfg(td, sampling="ts", atom_diff_max=25)
        self.assertIn("ignored under --sampling", "\n".join(cm.output))

    def test_leaving_the_window_alone_under_sampling_is_quiet(self):
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            with self.assertLogs("syndirella.pipeline", level="INFO") as cm:
                self._cfg(td, sampling="ts")
        self.assertNotIn("ignored under --sampling", "\n".join(cm.output))

    def test_the_window_without_sampling_is_quiet(self):
        """Hand-run elaboration is entitled to set it with no complaint."""
        import tempfile

        logger = logging.getLogger("syndirella.pipeline")
        with tempfile.TemporaryDirectory() as td:
            with self.assertLogs(logger, level="DEBUG") as cm:
                logger.debug("anchor")  # assertLogs needs at least one record
                self._cfg(td, atom_diff_max=25)
        self.assertNotIn("ignored under --sampling", "\n".join(cm.output))


if __name__ == "__main__":
    unittest.main()
