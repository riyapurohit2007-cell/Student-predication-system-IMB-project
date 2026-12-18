"""Unit and integration tests for the Student Performance Prediction app."""

from __future__ import annotations

import unittest
from pathlib import Path

from app import DEFAULT_STUDENT, create_app
from ml_model import load_artifacts, predict_student, train_and_save


class StudentPredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        base_dir = Path(__file__).resolve().parent
        cls.bundle = train_and_save(
            base_dir / "student_data.csv",
            base_dir / "model_artifacts.json",
        )
        cls.client = create_app().test_client()

    def test_model_metrics_and_artifacts(self) -> None:
        loaded = load_artifacts(Path(__file__).resolve().parent / "model_artifacts.json")
        self.assertEqual(loaded["dataset_summary"]["total_students"], 395)
        self.assertGreater(loaded["models"]["with_grades"]["metrics"]["r2"], 0.75)
        self.assertIn("early_warning", loaded["models"])

    def test_predict_both_modes_and_clamping(self) -> None:
        res_full = predict_student(DEFAULT_STUDENT, self.bundle, mode="with_grades")
        self.assertGreaterEqual(res_full["predicted_g3"], 0.0)
        self.assertLessEqual(res_full["predicted_g3"], 20.0)
        self.assertIn(res_full["pass_fail"], {"Pass", "Fail"})
        self.assertEqual(len(res_full["top_factors"]), 6)

        high = dict(DEFAULT_STUDENT, G1=20, G2=20, failures=0, absences=0)
        res_high = predict_student(high, self.bundle, mode="with_grades")
        self.assertEqual(res_high["pass_fail"], "Pass")
        self.assertLessEqual(res_high["predicted_g3"], 20.0)

        res_early = predict_student(DEFAULT_STUDENT, self.bundle, mode="early_warning")
        self.assertEqual(res_early["mode"], "early_warning")
        self.assertGreaterEqual(res_early["predicted_g3"], 0.0)
        self.assertLessEqual(res_early["predicted_g3"], 20.0)

    def test_flask_routes(self) -> None:
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn(b"Student Performance Predictor", home.data)

        sample = self.client.get("/api/sample?preset=high")
        self.assertEqual(sample.status_code, 200)
        sample_json = sample.get_json()
        self.assertIn("student", sample_json)
        self.assertGreaterEqual(sample_json["actual_g3"], 16)

        pred = self.client.post(
            "/api/predict",
            json={"mode": "with_grades", "student": sample_json["student"]},
        )
        self.assertEqual(pred.status_code, 200)
        pred_json = pred.get_json()
        self.assertIn("predicted_g3", pred_json)

        bad_mode = self.client.post(
            "/api/predict",
            json={"mode": "unknown", "student": DEFAULT_STUDENT},
        )
        self.assertEqual(bad_mode.status_code, 400)

        bad_val = self.client.post(
            "/api/predict",
            json={"mode": "with_grades", "student": {"G1": 99}},
        )
        self.assertEqual(bad_val.status_code, 400)


if __name__ == "__main__":
    unittest.main()
