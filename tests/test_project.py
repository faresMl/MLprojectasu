"""Smoke tests for the end-to-end project (data, saved artifacts, inference).

Run from the project root:
    python -m unittest discover -s tests -v

Artifact tests are skipped automatically when the models have not been generated yet.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REG_DIR = ROOT / "src" / "regression"
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(REG_DIR))  # regression code imports its modules by top-level name

ART = ROOT / "artifacts"


def load_data():
    from src.common.common_preprocessing import prepare_common_data

    return prepare_common_data(ROOT / "data" / "raw" / "H2.csv")


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, cls.flags = load_data()

    def test_shape(self):
        self.assertEqual(self.df.shape, (79330, 31))

    def test_null_markers_converted(self):
        self.assertFalse(self.df["Agent"].astype(str).str.upper().eq("NULL").any())
        self.assertTrue(self.df["Agent"].isna().any())

    def test_rows_never_dropped(self):
        self.assertEqual(len(self.flags), len(self.df))

    def test_regression_copy_of_data_is_identical(self):
        a = (ROOT / "data" / "raw" / "H2.csv").read_bytes()
        b = (REG_DIR / "data" / "raw" / "H2.csv").read_bytes()
        self.assertEqual(a, b)


class TestLeakagePolicies(unittest.TestCase):
    def test_regression_excludes_outcomes(self):
        from adr_preprocessing import FEATURES

        for leak in ["ADR", "IsCanceled", "ReservationStatus", "ReservationStatusDate",
                     "AssignedRoomType", "BookingChanges"]:
            self.assertNotIn(leak, FEATURES)

    def test_classification_excludes_outcomes(self):
        from src.classification.preprocessing import FEATURES

        for leak in ["IsCanceled", "ReservationStatus", "ReservationStatusDate",
                     "AssignedRoomType", "BookingChanges"]:
            self.assertNotIn(leak, FEATURES)


class TestInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, _ = load_data()
        cls.sample = cls.df.sample(50, random_state=0)

    def test_regression_pipelines(self):
        from adr_preprocessing import CATEGORICAL_FEATURES, FEATURES
        import joblib

        paths = sorted((ART / "regression").glob("ADR_*_Pipeline.joblib"))
        if not paths:
            self.skipTest("ADR pipelines not generated (python -m app.build_adr_artifacts)")
        X = self.sample[FEATURES].copy()
        for c in CATEGORICAL_FEATURES:
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
        for p in paths:
            with self.subTest(p.name):
                pred = joblib.load(p).predict(X)
                self.assertEqual(len(pred), len(X))
                self.assertTrue(np.isfinite(pred).all())
                self.assertTrue((pred >= 0).all())

    def test_classification_pipelines(self):
        import joblib

        paths = sorted((ART / "classification").glob("*.joblib"))
        if not paths:
            self.skipTest("classification artifacts not generated")
        for p in paths:
            with self.subTest(p.name):
                art = joblib.load(p)
                prob = art["pipeline"].predict_proba(self.sample[art["features"]])[:, 1]
                self.assertTrue(((prob >= 0) & (prob <= 1)).all())

    def test_clustering_models(self):
        import joblib

        paths = [p for p in sorted(ART.glob("*.joblib")) if p.stem.split("_")[0] in ("kmeans", "gmm", "dbscan")]
        if not paths:
            self.skipTest("clustering artifacts not generated")
        rows = self.sample.copy()
        rows["TotalGuests"] = rows["Adults"] + rows["Children"].fillna(0) + rows["Babies"]
        rows["TotalNights"] = rows["StaysInWeekendNights"] + rows["StaysInWeekNights"]
        for p in paths:
            with self.subTest(p.name):
                art = joblib.load(p)
                data = rows.copy()
                for c in art["cat"]:
                    data[c] = data[c].astype("string").str.strip().astype(object).fillna("missing")
                data["ADR"] = data["ADR"].clip(upper=art["adr_cap"])
                X = np.hstack([art["scaler"].transform(data[art["num"]]),
                               art["encoder"].transform(data[art["cat"]])])
                if p.stem.startswith("dbscan"):
                    from src.clustering.baseline.model_c import predict_dbscan

                    labels = predict_dbscan(art["model"], X)
                else:
                    labels = art["model"].predict(X)
                self.assertEqual(len(labels), len(rows))


class TestProjectStructure(unittest.TestCase):
    """The packages in the required structure import and expose their pieces."""

    def test_regression_package(self):
        from src.regression.baseline.models import MODEL_LETTERS, create_model
        from src.regression.preprocessing import EXCLUDED_FEATURES, FEATURES
        from src.regression.tuned.models_tuned import APPROVED_PARAMETERS, tuned_model

        self.assertEqual(set(MODEL_LETTERS), {"decision_tree", "random_forest", "xgboost"})
        self.assertTrue(set(EXCLUDED_FEATURES).isdisjoint(FEATURES))
        for name in MODEL_LETTERS:
            self.assertEqual(create_model(name).random_state, 42)
            params = tuned_model(name).get_params()
            for key, value in APPROVED_PARAMETERS[name].items():
                self.assertEqual(params[key], value)

    def test_evaluation_outputs_match_team_results(self):
        summary = ROOT / "outputs" / "regression" / "ADR_Evaluation_Summary.csv"
        if not summary.exists():
            self.skipTest("run: python -m src.regression.evaluation")
        table = pd.read_csv(summary)
        self.assertEqual(len(table), 6)
        self.assertTrue(table["Matches_Team_Test"].all())

    def test_clustering_evaluation_output(self):
        summary = ROOT / "outputs" / "clustering" / "clustering_evaluation_summary.csv"
        if not summary.exists():
            self.skipTest("run: python -m src.clustering.evaluation")
        table = pd.read_csv(summary)
        self.assertEqual(set(table["Algorithm"]), {"K-Means", "GMM", "DBSCAN"})
        self.assertEqual(set(table["Version"]), {"Baseline", "Tuned"})


if __name__ == "__main__":
    unittest.main()
