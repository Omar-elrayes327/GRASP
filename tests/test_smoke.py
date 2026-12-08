"""Smoke tests: repository integrity, model registry and exported artifacts.

Run from the repository root with the stdlib runner (no pytest needed):

    python -m unittest discover -s tests -v
"""

import unittest
from pathlib import Path

import joblib
import pandas as pd

from src.data_processing.clean import project_root
from src.models.baselines import build_models
from src.pipelines.experiment import CLASSES


class TestRepositoryLayout(unittest.TestCase):
    def test_project_root_resolves(self):
        self.assertTrue(project_root().is_dir())

    def test_key_reports_exist(self):
        reports = project_root() / "reports"
        for name in (
            "final_report.md",
            "comparative_report.md",
            "tables/experiment_comparison.csv",
            "tables/model_ranking.csv",
            "tables/per_class_gains.csv",
            "tables/hyperparameters.csv",
        ):
            self.assertTrue((reports / name).exists(), f"missing {name}")

    def test_feature_schema_has_network_group(self):
        schema = pd.read_csv(project_root() / "data" / "schemas" / "feature_schema.csv")
        self.assertEqual(len(schema), 86)
        self.assertEqual((schema["group"] == "network").sum(), 20)
        self.assertEqual((schema["group"] == "activity").sum(), 41)


class TestModelRegistry(unittest.TestCase):
    def test_build_models_returns_six_models(self):
        models = build_models()
        self.assertEqual(
            set(models),
            {"logistic_regression", "knn", "random_forest", "xgboost", "lightgbm", "mlp"},
        )
        for model in models.values():
            self.assertTrue(hasattr(model, "fit"))
            self.assertTrue(hasattr(model, "predict_proba"))

    def test_hyperparameter_table_complete(self):
        table = pd.read_csv(project_root() / "reports" / "tables" / "hyperparameters.csv")
        self.assertEqual(len(table), 24)  # 6 models x 2 cutoffs x 2 feature sets
        self.assertEqual(table["feature_set"].nunique(), 2)
        self.assertTrue((table["cv_macro_f1_mean"] > 0).all())

    def test_exported_bundles_load(self):
        models_dir = project_root() / "artifacts" / "models"
        manifest = pd.read_csv(models_dir / "manifest.csv")
        self.assertEqual(len(manifest), 6)  # 2 cutoffs x (before, after, gcn)
        for _, row in manifest.iterrows():
            bundle = joblib.load(models_dir / row["file"])
            self.assertEqual(bundle["classes"], CLASSES)
            self.assertEqual(bundle["model_name"], row["model_internal"])
            self.assertAlmostEqual(
                bundle["metrics"]["macro_f1"], row["macro_f1"], places=4
            )

    def test_bundle_preprocessor_and_model_aligned(self):
        models_dir = project_root() / "artifacts" / "models"
        manifest = pd.read_csv(models_dir / "manifest.csv")
        row = manifest.loc[
            (manifest["cutoff"] == 56) & (manifest["feature_set"] == "After SNA")
        ].iloc[0]
        bundle = joblib.load(models_dir / row["file"])
        expected_cols = 61 if row["model_internal"] == "gcn" else 81
        self.assertEqual(len(bundle["feature_cols"]), expected_cols)
        self.assertEqual(bundle["cutoff"], 56)
        self.assertEqual(bundle["feature_set"], "After SNA")
        if row["model_internal"] == "gcn":
            self.assertIn("model_state", bundle)
        else:
            self.assertIn("model", bundle)


if __name__ == "__main__":
    unittest.main()
