"""The shipped config presets in examples/sampling/ must stay loadable and valid.

These are what the docs point a reader at, so a field rename in the validator has
to break a test here rather than a user's first run.
"""
import json
import unittest
from pathlib import Path

PRESET_DIR = Path(__file__).resolve().parents[2] / "examples" / "sampling"

SURROGATE_PRESETS = ("surrogate_al.json", "paired_surrogate_al.json")
ALL_PRESETS = SURROGATE_PRESETS + ("tabular_ts.json",)


class SamplingPresets(unittest.TestCase):
    def test_preset_dir_exists(self):
        self.assertTrue(PRESET_DIR.is_dir(), f"missing {PRESET_DIR}")

    def test_all_presets_present_and_parse(self):
        for name in ALL_PRESETS:
            with self.subTest(preset=name):
                path = PRESET_DIR / name
                self.assertTrue(path.is_file(), f"missing preset {name}")
                json.loads(path.read_text())

    def test_readme_names_every_preset(self):
        readme = (PRESET_DIR / "README.md").read_text()
        for name in ALL_PRESETS:
            with self.subTest(preset=name):
                self.assertIn(name, readme)

    def test_surrogate_presets_validate(self):
        from syndirella.sampling_methods.surrogate_al.loop import validate_config

        for name in SURROGATE_PRESETS:
            with self.subTest(preset=name):
                validate_config(json.loads((PRESET_DIR / name).read_text()))

    def test_paired_preset_overrides_every_series(self):
        """A paired placing run without series_overrides scores every series with
        the first series' chemistry, so the preset must carry one per series."""
        cfg = json.loads((PRESET_DIR / "paired_surrogate_al.json").read_text())
        overrides = cfg["evaluator_arg"]["series_overrides"]
        series_ids = [s["series_id"] for s in cfg["series"]]
        self.assertEqual(sorted(overrides), sorted(series_ids))
        for sid, arg in overrides.items():
            with self.subTest(series=sid):
                for field in ("scaffold", "reaction_smarts", "template_path"):
                    self.assertIn(field, arg)

    def test_tabular_preset_is_lookup_backed(self):
        cfg = json.loads((PRESET_DIR / "tabular_ts.json").read_text())
        self.assertEqual(cfg["sampling_method"], "tabular_ts")
        self.assertEqual(cfg["evaluator_class_name"], "DatabaseLookupEvaluator")


if __name__ == "__main__":
    unittest.main()
