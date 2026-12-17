import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from syndirella.sampling_methods.surrogate_al import loop


class _FakeEvaluator:
    def evaluate(self, _row, r1_smiles, r2_smiles, series_id=None):
        return float(len(r1_smiles) + len(r2_smiles))


def _make_reagents(prefix, smiles_list):
    return [
        SimpleNamespace(smiles=smi, reagent_name=f"{prefix}_{idx}")
        for idx, smi in enumerate(smiles_list)
    ]


class TestSurrogateAL(unittest.TestCase):
    def _base_config(self, output_dir: Path):
        return {
            "sampling_method": "surrogate_al",
            "surrogate_model": "rf",
            "seed": 1001,
            "num_warmup_trials": 1,
            "max_products_to_evaluate": 6,
            "epsilon": 0.05,
            "batch_size": 2,
            "rho_max": 100,
            "evaluator_class_name": "DatabaseLookupEvaluator",
            "evaluator_arg": {
                "parquet_path": "unused.parquet",
                "score_column": "CNN_VS",
                "r1_column": "r1_smiles_key",
                "r2_column": "r2_smiles_key",
                "duplicate_policy": "max_score",
            },
            "output": str(output_dir),
            "results_filename": "results.csv",
            "training_mode": "independent",
            "series": [
                {
                    "series_id": "SERIES_A",
                    "reaction_name": "Amidation",
                    "reagent_file_list": ["r1.pkl.gz", "r2.pkl.gz"],
                    "reaction_smarts": "C>>C",
                }
            ],
        }

    def test_validate_config_requires_surrogate_model(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._base_config(Path(td))
            del cfg["surrogate_model"]
            with self.assertRaises(ValueError):
                loop.validate_config(cfg)

    def test_validate_config_rejects_unknown_surrogate_model(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._base_config(Path(td))
            cfg["surrogate_model"] = "not_real"
            with self.assertRaises(ValueError):
                loop.validate_config(cfg)

    def test_validate_config_applies_ffnn_defaults(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._base_config(Path(td))
            cfg["surrogate_model"] = "ffnn_mve"
            validated = loop.validate_config(cfg)
            self.assertIn("ffnn_mve", validated)
            self.assertEqual(validated["ffnn_mve"]["hidden_dim"], 256)

    def test_ffnn_mode_fails_loudly_for_small_training_group(self):
        with tempfile.TemporaryDirectory() as td:
            output_dir = Path(td) / "out"
            config_path = Path(td) / "config.json"

            cfg = self._base_config(output_dir)
            cfg["surrogate_model"] = "ffnn_mve"
            cfg["max_products_to_evaluate"] = 20
            # The guard under test lives in the training step, so the run has
            # to get past warmup to reach it. Two things stop that by default:
            # warmup is sized by warmup_matrix_rounds (3 rounds would consume
            # this whole 3 x 3 space), and target_samples defaults to
            # threshold x n_products = 0, which ends the run after warmup.
            cfg["warmup_matrix_rounds"] = 1
            cfg["series_sampling"] = {
                "SERIES_A": {"n_products": 9, "n_batches": 2,
                             "target_samples": 4, "batch_size": 2},
            }

            with config_path.open("w", encoding="utf-8") as f:
                json.dump(cfg, f)

            r1_list = _make_reagents("r1", ["CC", "CCC", "CCCC"])
            r2_list = _make_reagents("r2", ["CCO", "CCN", "CNC"])

            with patch.object(loop, "create_reagents", side_effect=[r1_list, r2_list]), patch.object(
                loop, "load_evaluator", return_value=_FakeEvaluator()
            ):
                with self.assertRaises(ValueError) as ctx:
                    loop.run_surrogate_al_pipeline(str(config_path))

            self.assertIn("at least 10 training samples", str(ctx.exception))

    def test_rf_mode_writes_expected_schema(self):
        with tempfile.TemporaryDirectory() as td:
            output_dir = Path(td) / "out"
            config_path = Path(td) / "config.json"

            cfg = self._base_config(output_dir)
            with config_path.open("w", encoding="utf-8") as f:
                json.dump(cfg, f)

            r1_list = _make_reagents("r1", ["CC", "CCC"])
            r2_list = _make_reagents("r2", ["CCO", "CCN"])

            with patch.object(loop, "create_reagents", side_effect=[r1_list, r2_list]), patch.object(
                loop, "load_evaluator", return_value=_FakeEvaluator()
            ):
                loop.run_surrogate_al_pipeline(str(config_path))

            df = pd.read_csv(output_dir / "results.csv")
            for col in ["surrogate_model", "mu_r1", "var_r1", "mu_r2", "var_r2"]:
                self.assertIn(col, df.columns)
            self.assertTrue((df["surrogate_model"] == "rf").all())

    def test_independent_multiseries_runs_fully_isolated(self):
        with tempfile.TemporaryDirectory() as td:
            output_dir = Path(td) / "out"
            config_path = Path(td) / "config.json"

            cfg = self._base_config(output_dir)
            cfg["max_products_to_evaluate"] = 4
            cfg["series"] = [
                {
                    "series_id": "SERIES_A",
                    "reaction_name": "Amidation",
                    "reagent_file_list": ["a_r1.pkl.gz", "a_r2.pkl.gz"],
                    "reaction_smarts": "C>>C",
                },
                {
                    "series_id": "SERIES_B",
                    "reaction_name": "Amidation",
                    "reagent_file_list": ["b_r1.pkl.gz", "b_r2.pkl.gz"],
                    "reaction_smarts": "C>>C",
                },
            ]

            with config_path.open("w", encoding="utf-8") as f:
                json.dump(cfg, f)

            # Each isolated series run gets 2x2 reagents and full local budget of 4 evaluations.
            side_effect_reagents = [
                _make_reagents("a_r1", ["CC", "CCC"]),
                _make_reagents("a_r2", ["CCO", "CCN"]),
                _make_reagents("b_r1", ["CCCC", "CCCCC"]),
                _make_reagents("b_r2", ["CN", "CNO"]),
            ]

            with patch.object(loop, "create_reagents", side_effect=side_effect_reagents), patch.object(
                loop, "load_evaluator", return_value=_FakeEvaluator()
            ):
                loop.run_surrogate_al_pipeline(str(config_path))

            merged_df = pd.read_csv(output_dir / "results.csv")
            self.assertEqual(int((merged_df["series_id"] == "SERIES_A").sum()), 4)
            self.assertEqual(int((merged_df["series_id"] == "SERIES_B").sum()), 4)
            self.assertEqual(len(merged_df), 8)


class TestMultitaskConfigValidation(unittest.TestCase):
    """Validate that config parsing accepts/rejects multitask configurations correctly."""

    def _base_config(self, output_dir: Path):
        return {
            "sampling_method": "surrogate_al",
            "surrogate_model": "ffnn_mve",
            "seed": 1001,
            "num_warmup_trials": 3,
            "max_products_to_evaluate": 100,
            "epsilon": 0.05,
            "batch_size": 5,
            "n_batches": 3,
            "evaluator_class_name": "DatabaseLookupEvaluator",
            "evaluator_arg": {
                "parquet_path": "unused.parquet",
                "score_expr": "CNN_VS",
                "r1_column": "r1_smiles_key",
                "r2_column": "r2_smiles_key",
                "duplicate_policy": "max_score",
            },
            "output": str(output_dir),
            "results_filename": "results.csv",
            "training_mode": "multitask",
            "series": [
                {"series_id": "SERIES_A", "reagent_file_list": ["r1.pkl.gz", "r2.pkl.gz"]},
                {"series_id": "SERIES_B", "reagent_file_list": ["r1.pkl.gz", "r2.pkl.gz"]},
            ],
        }

    def test_valid_multitask_config_passes(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._base_config(Path(td))
            validated = loop.validate_config(cfg)
            self.assertEqual(validated["training_mode"], "multitask")

    def test_rejects_norm_mode_in_config(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._base_config(Path(td))
            cfg["norm_mode"] = "group"
            with self.assertRaises(ValueError) as ctx:
                loop.validate_config(cfg)
            self.assertIn("norm_mode", str(ctx.exception))

    def test_rejects_rf_with_multitask(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._base_config(Path(td))
            cfg["surrogate_model"] = "rf"
            with self.assertRaises(ValueError) as ctx:
                loop.validate_config(cfg)
            self.assertIn("multitask", str(ctx.exception))

    def test_rejects_across_series_groups_in_multitask(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._base_config(Path(td))
            cfg["across_series_groups"] = {"r1_mt": ["SERIES_A:r1", "SERIES_B:r1"]}
            with self.assertRaises(ValueError):
                loop.validate_config(cfg)

    def test_rejects_single_series_in_multitask(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._base_config(Path(td))
            cfg["series"] = [{"series_id": "SERIES_A", "reagent_file_list": ["r1.pkl.gz", "r2.pkl.gz"]}]
            with self.assertRaises(ValueError) as ctx:
                loop.validate_config(cfg)
            self.assertIn("at least 2 series", str(ctx.exception))


class TestMultiTaskFFNNMVESurrogate(unittest.TestCase):
    """Unit tests for MultiTaskFFNNMVESurrogate model directly."""

    def _small_config(self):
        return {
            "hidden_dim": 16,
            "num_hidden_layers": 2,
            "max_epochs": 5,
            "patience": 3,
            "batch_size": 8,
        }

    def _toy(self, n=20, d=32, seed=42):
        import numpy as np
        rng = np.random.default_rng(seed)
        X = rng.random((n, d)).astype(np.float32)
        y = rng.random(n).astype(np.float32)
        return X, y

    def test_rejects_single_task(self):
        from syndirella.sampling_methods.surrogate_al.model import MultiTaskFFNNMVESurrogate
        with self.assertRaises(ValueError):
            MultiTaskFFNNMVESurrogate(32, self._small_config(), 42, ["ONLY_ONE"])

    def test_rejects_duplicate_task_ids(self):
        from syndirella.sampling_methods.surrogate_al.model import MultiTaskFFNNMVESurrogate
        with self.assertRaises(ValueError):
            MultiTaskFFNNMVESurrogate(32, self._small_config(), 42, ["A", "A"])

    def test_fit_and_predict_output_shapes(self):
        import numpy as np
        from syndirella.sampling_methods.surrogate_al.model import MultiTaskFFNNMVESurrogate
        model = MultiTaskFFNNMVESurrogate(32, self._small_config(), 42, ["LOF", "KKH"])
        X_a, y_a = self._toy(20, 32, seed=0)
        X_b, y_b = self._toy(20, 32, seed=1)
        model.fit({"LOF": X_a, "KKH": X_b}, {"LOF": y_a, "KKH": y_b})
        mu, var = model.predict_mean_variance(X_a[:7], task_id="LOF")
        self.assertEqual(mu.shape, (7,))
        self.assertEqual(var.shape, (7,))
        self.assertTrue(np.isfinite(mu).all())
        self.assertTrue(np.isfinite(var).all())

    def test_variance_strictly_positive(self):
        import numpy as np
        from syndirella.sampling_methods.surrogate_al.model import MultiTaskFFNNMVESurrogate
        model = MultiTaskFFNNMVESurrogate(32, self._small_config(), 42, ["LOF", "KKH"])
        X_a, y_a = self._toy(20, 32, seed=0)
        X_b, y_b = self._toy(20, 32, seed=1)
        model.fit({"LOF": X_a, "KKH": X_b}, {"LOF": y_a, "KKH": y_b})
        _, var_lof = model.predict_mean_variance(X_a, task_id="LOF")
        _, var_kkh = model.predict_mean_variance(X_b, task_id="KKH")
        self.assertTrue((var_lof > 0).all(), "LOF variance must be strictly positive")
        self.assertTrue((var_kkh > 0).all(), "KKH variance must be strictly positive")

    def test_task_heads_produce_different_predictions(self):
        import numpy as np
        from syndirella.sampling_methods.surrogate_al.model import MultiTaskFFNNMVESurrogate
        model = MultiTaskFFNNMVESurrogate(32, self._small_config(), 42, ["LOF", "KKH"])
        X_a, y_a = self._toy(20, 32, seed=0)
        X_b, y_b = self._toy(20, 32, seed=1)
        model.fit({"LOF": X_a, "KKH": X_b}, {"LOF": y_a, "KKH": y_b})
        X_test = X_a[:10]
        mu_lof, _ = model.predict_mean_variance(X_test, task_id="LOF")
        mu_kkh, _ = model.predict_mean_variance(X_test, task_id="KKH")
        self.assertFalse(np.allclose(mu_lof, mu_kkh),
                         "LOF and KKH heads should produce different predictions")

    def test_predict_rejects_unknown_task_id(self):
        import numpy as np
        from syndirella.sampling_methods.surrogate_al.model import MultiTaskFFNNMVESurrogate
        model = MultiTaskFFNNMVESurrogate(32, self._small_config(), 42, ["LOF", "KKH"])
        X_a, y_a = self._toy(20, 32, seed=0)
        X_b, y_b = self._toy(20, 32, seed=1)
        model.fit({"LOF": X_a, "KKH": X_b}, {"LOF": y_a, "KKH": y_b})
        with self.assertRaises(ValueError) as ctx:
            model.predict_mean_variance(X_a[:5], task_id="UNKNOWN")
        self.assertIn("Unknown task_id", str(ctx.exception))

    def test_fit_rejects_insufficient_samples_per_task(self):
        import numpy as np
        from syndirella.sampling_methods.surrogate_al.model import MultiTaskFFNNMVESurrogate
        model = MultiTaskFFNNMVESurrogate(32, self._small_config(), 42, ["LOF", "KKH"])
        rng = np.random.default_rng(42)
        X_small = rng.random((5, 32)).astype(np.float32)
        y_small = rng.random(5).astype(np.float32)
        X_ok = rng.random((20, 32)).astype(np.float32)
        y_ok = rng.random(20).astype(np.float32)
        with self.assertRaises(ValueError) as ctx:
            model.fit({"LOF": X_small, "KKH": X_ok}, {"LOF": y_small, "KKH": y_ok})
        self.assertIn("10 training samples", str(ctx.exception))

    def test_trunk_depth_validation(self):
        from syndirella.sampling_methods.surrogate_al.model import MultiTaskFFNNMVESurrogate
        cfg = self._small_config()
        cfg["trunk_depth"] = 99  # > num_hidden_layers=2
        with self.assertRaises(ValueError):
            MultiTaskFFNNMVESurrogate(32, cfg, 42, ["A", "B"])

    def test_custom_trunk_depth_runs(self):
        import numpy as np
        from syndirella.sampling_methods.surrogate_al.model import MultiTaskFFNNMVESurrogate
        cfg = self._small_config()
        cfg["trunk_depth"] = 1  # valid: < num_hidden_layers=2
        model = MultiTaskFFNNMVESurrogate(32, cfg, 42, ["A", "B"], trunk_depth=1)
        X_a, y_a = self._toy(20, 32, seed=0)
        X_b, y_b = self._toy(20, 32, seed=1)
        model.fit({"A": X_a, "B": X_b}, {"A": y_a, "B": y_b})
        mu, var = model.predict_mean_variance(X_a[:5], task_id="A")
        self.assertEqual(mu.shape, (5,))


class TestMultitaskIntegration(unittest.TestCase):
    """End-to-end loop tests for multitask training mode.

    Uses 5 r1 × 5 r2 reagents per series so that 3 warmup rounds produce
    15 evaluations per series (> 10 minimum required by FFNN-MVE).
    """

    # 5 distinct SMILES per side
    _R1_A = ["CC", "CCC", "CCCC", "CCCCC", "CCCCCC"]
    _R2_A = ["CCO", "CCCO", "CCCCO", "CO", "COC"]
    _R1_B = ["CN", "CCN", "CCCN", "NC", "NCC"]
    _R2_B = ["CNO", "CCNO", "CS", "CSS", "CSC"]

    def _small_ffnn(self):
        return {"hidden_dim": 16, "num_hidden_layers": 2, "max_epochs": 3, "patience": 2, "batch_size": 8}

    def _base_config(self, output_dir: Path, n_batches: int = 2):
        batch_size = 5
        return {
            "sampling_method": "surrogate_al",
            "surrogate_model": "ffnn_mve",
            "ffnn_mve": self._small_ffnn(),
            "seed": 1001,
            "num_warmup_trials": 3,
            "n_batches": n_batches,
            "batch_size": batch_size,
            "max_products_to_evaluate": 120,
            "epsilon": 0.05,
            "series_sampling": {
                "SERIES_A": {
                    "n_products": 25,
                    "threshold": 0.6,
                    "n_batches": n_batches,
                    "target_samples": n_batches * batch_size,
                    "batch_size": batch_size,
                },
                "SERIES_B": {
                    "n_products": 25,
                    "threshold": 0.6,
                    "n_batches": n_batches,
                    "target_samples": n_batches * batch_size,
                    "batch_size": batch_size,
                },
            },
            "evaluator_class_name": "DatabaseLookupEvaluator",
            "evaluator_arg": {
                "parquet_path": "unused.parquet",
                "score_expr": "CNN_VS",
                "r1_column": "r1_smiles_key",
                "r2_column": "r2_smiles_key",
                "duplicate_policy": "max_score",
            },
            "output": str(output_dir),
            "results_filename": "results.csv",
            "training_mode": "multitask",
            "series": [
                {
                    "series_id": "SERIES_A",
                    "reaction_name": "Amidation",
                    "reagent_file_list": ["a_r1.pkl.gz", "a_r2.pkl.gz"],
                    "reaction_smarts": "C>>C",
                },
                {
                    "series_id": "SERIES_B",
                    "reaction_name": "Amidation",
                    "reagent_file_list": ["b_r1.pkl.gz", "b_r2.pkl.gz"],
                    "reaction_smarts": "C>>C",
                },
            ],
        }

    def _reagents(self):
        return [
            _make_reagents("a_r1", self._R1_A),
            _make_reagents("a_r2", self._R2_A),
            _make_reagents("b_r1", self._R1_B),
            _make_reagents("b_r2", self._R2_B),
        ]

    def _run(self, cfg: dict, config_path: Path):
        with patch.object(loop, "create_reagents", side_effect=self._reagents()), \
             patch.object(loop, "load_evaluator", return_value=_FakeEvaluator()):
            loop.run_surrogate_al_pipeline(str(config_path))

    def test_runs_end_to_end_and_writes_schema(self):
        with tempfile.TemporaryDirectory() as td:
            output_dir = Path(td) / "out"
            config_path = Path(td) / "config.json"
            cfg = self._base_config(output_dir)
            config_path.write_text(json.dumps(cfg))
            self._run(cfg, config_path)

            df = pd.read_csv(output_dir / "results.csv")
            for col in ["surrogate_model", "training_mode", "series_id", "mu_r1", "var_r1", "mu_r2", "var_r2"]:
                self.assertIn(col, df.columns)
            self.assertTrue((df["training_mode"] == "multitask").all())
            self.assertIn("SERIES_A", df["series_id"].values)
            self.assertIn("SERIES_B", df["series_id"].values)

    def test_both_phases_produce_scored_rows(self):
        """Warmup and acquisition must each reach the evaluator, not just one."""
        with tempfile.TemporaryDirectory() as td:
            output_dir = Path(td) / "out"
            config_path = Path(td) / "config.json"
            cfg = self._base_config(output_dir)
            config_path.write_text(json.dumps(cfg))
            self._run(cfg, config_path)

            df = pd.read_csv(output_dir / "results.csv")
            phases = set(df["phase"].unique())
            self.assertIn("warmup", phases)
            self.assertTrue(
                any(p.startswith("salsa") for p in phases),
                f"no acquisition phase in {phases}; the run never got past warmup",
            )
            self.assertTrue(df["observed_score"].notna().any())

    def test_results_carry_no_pred_product_score(self):
        """It was the sum of two Thompson draws and predicted nothing.

        Both reagent surrogates are trained on the same target -- the observed
        score of the whole product -- so adding their predictions double-counts
        the objective and lands on a scale disjoint from observed_score.
        """
        with tempfile.TemporaryDirectory() as td:
            output_dir = Path(td) / "out"
            config_path = Path(td) / "config.json"
            cfg = self._base_config(output_dir)
            config_path.write_text(json.dumps(cfg))
            self._run(cfg, config_path)

            df = pd.read_csv(output_dir / "results.csv")
            self.assertNotIn("pred_product_score", df.columns)
            # The diagnostics that do mean something stay.
            for col in ["pred_r1", "pred_r2", "mu_r1", "var_r1", "mu_r2", "var_r2",
                        "was_random_r1", "was_random_r2"]:
                self.assertIn(col, df.columns)

    def test_run_summary_records_the_run(self):
        with tempfile.TemporaryDirectory() as td:
            output_dir = Path(td) / "out"
            config_path = Path(td) / "config.json"
            cfg = self._base_config(output_dir)
            config_path.write_text(json.dumps(cfg))
            self._run(cfg, config_path)

            summary = json.loads((output_dir / "run_summary.json").read_text())
            for key in ["sampling_method", "surrogate_model", "training_mode",
                        "seed", "n_evaluated", "n_warmup", "series_sampling"]:
                self.assertIn(key, summary)
            self.assertEqual(summary["training_mode"], "multitask")
            # Normalization moved out of the loop; it must not reappear here.
            self.assertNotIn("norm_mode", summary)

    def test_multitask_insufficient_warmup_raises(self):
        """warmup_matrix_rounds=1 with 3 r1 × 3 r2 → 3 warmup products per series < 10 → should fail."""
        with tempfile.TemporaryDirectory() as td:
            output_dir = Path(td) / "out"
            config_path = Path(td) / "config.json"
            cfg = self._base_config(output_dir)
            cfg["warmup_matrix_rounds"] = 1  # 1 round × 3 products per series = 3 < 10
            config_path.write_text(json.dumps(cfg))

            small_reagents = [
                _make_reagents("a_r1", ["CC", "CCC", "CCCC"]),
                _make_reagents("a_r2", ["CCO", "CCCO", "CO"]),
                _make_reagents("b_r1", ["CN", "CCN", "CCCN"]),
                _make_reagents("b_r2", ["CNO", "CCNO", "CS"]),
            ]
            with patch.object(loop, "create_reagents", side_effect=small_reagents), \
                 patch.object(loop, "load_evaluator", return_value=_FakeEvaluator()):
                with self.assertRaises(ValueError) as ctx:
                    loop.run_surrogate_al_pipeline(str(config_path))
            self.assertIn("10 training samples", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
