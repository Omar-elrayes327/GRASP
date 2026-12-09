"""Smoke tests: repository integrity, model registry and exported artifacts.

Run from the repository root with the stdlib runner (no pytest needed):

    python -m unittest discover -s tests -v
"""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import nbformat
import pandas as pd

from main import ASSESSMENT_COLUMNS, CUTOFFS, ML_NOTEBOOK, notebook_features, prepare_features
from src.data_processing.clean import project_root
from src.models.baselines import build_models

ML_OUTPUT = os.environ.get("GRASP_ML_OUTPUT")


class TestRepositoryLayout(unittest.TestCase):
    def test_project_root_resolves(self):
        self.assertTrue(project_root().is_dir())

    def test_key_reports_exist(self):
        reports = project_root() / "reports"
        for name in (
            "final/final_report.md",
            "tables/hyperparameters.csv",
            "comparative_report.md",
            "tables/experiment_comparison.csv",
            "tables/model_ranking.csv",
            "tables/per_class_gains.csv",
        ):
            self.assertTrue((reports / name).exists(), f"missing {name}")

    def test_hyperparameter_table_complete(self):
        table = pd.read_csv(project_root() / "reports" / "tables" / "hyperparameters.csv")
        self.assertEqual(len(table), 24)  # 6 models x 2 cutoffs x 2 feature sets
        self.assertEqual(table["feature_set"].nunique(), 2)
        self.assertTrue((table["cv_macro_f1_mean"] > 0).all())

    def test_feature_schema_has_network_group(self):
        schema = pd.read_csv(project_root() / "data" / "schemas" / "feature_schema.csv")
        self.assertEqual(len(schema), 86)
        self.assertEqual((schema["group"] == "network").sum(), 20)
        self.assertEqual((schema["group"] == "activity").sum(), 41)


class TestModelRegistry(unittest.TestCase):
    def test_notebook_configures_six_models(self):
        nbformat.validate(nbformat.read(ML_NOTEBOOK, as_version=4))
        models = build_models()
        self.assertEqual(
            set(models),
            {"logistic_regression", "knn", "random_forest", "xgboost", "lightgbm", "mlp"},
        )
        for model in models.values():
            self.assertTrue(hasattr(model, "fit"))
            self.assertTrue(hasattr(model, "predict_proba"))

    def test_prepares_both_feature_tables_for_notebook(self):
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            prepare_features(workspace)
            for cutoff in CUTOFFS:
                table = pd.read_csv(workspace / "data" / "processed" / f"features_day{cutoff}.csv")
                source = project_root() / "data" / "processed" / f"features_day{cutoff}.csv"
                original = pd.read_csv(source, nrows=0)
                temporal = [column for column in original if column.startswith("temp_")]
                self.assertFalse(any(column.startswith("temp_") for column in table))
                for column in temporal:
                    self.assertEqual(f"sr_{column}" in table, cutoff == 56)
                for column in ASSESSMENT_COLUMNS:
                    self.assertTrue(table[column].notna().any(), f"Day {cutoff}: {column}")


@unittest.skipUnless(ML_OUTPUT, "Set GRASP_ML_OUTPUT to a fresh --train-ml result")
class TestExportedRiskModels(unittest.TestCase):
    def test_exported_bundles_predict(self):
        output = Path(ML_OUTPUT)
        manifest = pd.read_csv(output / "artifacts" / "models" / "risk" / "manifest.csv")
        self.assertEqual(
            set(zip(manifest["day"], manifest["feature_set"])),
            {(day, mode) for day in CUTOFFS for mode in ("before_sna", "after_sna")},
        )
        for row in manifest.itertuples():
            with self.subTest(cutoff=row.day, feature_set=row.feature_set):
                bundle = joblib.load(output / row.file)
                self.assertEqual(bundle["cutoff"], row.day)
                self.assertEqual(bundle["feature_set"], row.feature_set)
                self.assertAlmostEqual(bundle["metrics"]["macro_f1"], row.macro_f1)

                source = project_root() / "data" / "processed" / f"features_day{row.day}.csv"
                columns = bundle["feature_cols"]
                if row.feature_set == "before_sna":
                    self.assertFalse(any(name.startswith(("ss_", "sr_", "temp_")) for name in columns))
                if row.day == 28:
                    self.assertFalse(any(name.startswith(("sr_temp_", "temp_")) for name in columns))
                features = notebook_features(pd.read_csv(source, nrows=2), row.day)[columns]
                transformed = bundle["preprocessor"].transform(features)
                model = bundle["model"]
                self.assertEqual(model.classes_.tolist(), [0, 1])
                probabilities = model.predict_proba(transformed)
                self.assertEqual(probabilities.shape, (2, 2))
                for total in probabilities.sum(axis=1):
                    self.assertAlmostEqual(total, 1.0)

    def test_predictions_and_split_match(self):
        output = Path(ML_OUTPUT) / "data" / "processed"
        split = pd.read_csv(output / "risk_train_val_test.csv")
        self.assertEqual(set(split["risk_split"]), {"train", "validation", "test"})
        self.assertEqual(split.groupby("id_student")["risk_split"].nunique().max(), 1)
        for day in CUTOFFS:
            predictions = pd.read_csv(output / f"risk_predictions_day{day}.csv")
            self.assertEqual(len(predictions), len(split))
            self.assertTrue(predictions["prob_at_risk"].between(0, 1).all())


if __name__ == "__main__":
    unittest.main()
