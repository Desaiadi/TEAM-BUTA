"""The Model Evaluations page with a small fake evaluation file, and without one."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from flask import Flask

from app import model_eval_ui as UI
from app.model_eval_ui import model_eval_ui
from src import config

BOROUGHS = ["Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island"]
PROBLEMS = ["heat/hot water", "pests"]


def fake_eval() -> dict:
    metrics = []
    for t in PROBLEMS:
        for b in BOROUGHS + ["Citywide"]:
            for m in ("gbm", "logit", "baseline"):
                few = b == "Staten Island" and t == "pests"
                v = None if few else 0.9
                metrics.append({"problem": t, "borough": b, "model": m, "n_buildings": 1000, "n_positives": 10 if few else 80,
                                "base_rate": 0.08, "reliable": not few, "auc": v, "auc_lo": v and 0.88, "auc_hi": v and 0.92,
                                "avg_precision": v and 0.4, "lift": v and 5.0, "brier": v and 0.05,
                                "calibration_ratio": None if m == "baseline" or few else 1.1,
                                "calibration_ratio_lo": None if m == "baseline" or few else 1.0,
                                "calibration_ratio_hi": None if m == "baseline" or few else 1.2,
                                "gain_over_baseline": None if m == "baseline" or few else 0.1,
                                "auc_differs": b == "Bronx", "calibration_differs": False,
                                "differs_from_city": b == "Bronx"})
    return {"study": {"study_id": config.STUDY_ID, "start": "2025-01-01", "end": "2026-10-31"}, "built": "2026-12-01",
            "n_train": 5000, "n_test": 5000, "n_boot": 200, "min_positives": 30, "problems": PROBLEMS,
            "models": {"gbm": "Gradient boosting", "logit": "Logistic regression", "baseline": "Had it before"},
            "boroughs": [{"code": b.upper(), "name": b, "n_buildings": 1000} for b in BOROUGHS],
            "n_cells": 10, "n_reliable": 9, "n_differs": 2, "n_auc_differs": 2, "n_calibration_differs": 0,
            "metrics": metrics, "calibration": {t: {b: {"pred": [0.1, 0.2], "obs": [0.1, 0.25]} for b in BOROUGHS} for t in PROBLEMS},
            "findings": [{"problem": t, "significant": False, "text": "No significant difference from citywide."} for t in PROBLEMS]}


class ModelEvalUITests(unittest.TestCase):
    def setUp(self):
        app = Flask(__name__, template_folder=str(Path(__file__).resolve().parents[1] / "app" / "templates"))
        app.config["TESTING"] = True
        app.register_blueprint(model_eval_ui)
        # Shared navigation links in the real application.
        app.add_url_rule("/", "index", lambda: "Explore")
        app.add_url_rule("/insights", "insights", lambda: "Insights")
        app.add_url_rule("/resolution", "resolution_ui.resolution_page", lambda: "")
        self.client = app.test_client()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        UI._cache.clear()

    def test_page_with_data(self):
        path = Path(self.tmp.name) / "app_model_eval.json"
        path.write_text(json.dumps(fake_eval()), encoding="utf-8")
        with patch.object(UI, "EVAL_FILE", path):
            response = self.client.get("/model-evaluations")
        self.assertEqual(response.status_code, 200)
        for b in BOROUGHS:
            self.assertIn(b.encode(), response.data)
        self.assertIn(b"too few cases", response.data)
        self.assertIn(b"Citywide results", response.data)
        self.assertIn(b'class="active">Model Evaluations', response.data.replace(b"\n         ", b" "))

    def test_page_without_data(self):
        with patch.object(UI, "EVAL_FILE", Path(self.tmp.name) / "missing.json"):
            response = self.client.get("/model-evaluations")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Run <code>python -m src.fairness</code>", response.data)

    def test_outdated_study_is_not_shown(self):
        path = Path(self.tmp.name) / "app_model_eval.json"
        path.write_text(json.dumps({**fake_eval(), "study": {"study_id": "old"}}), encoding="utf-8")
        with patch.object(UI, "EVAL_FILE", path):
            response = self.client.get("/model-evaluations")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"python -m src.fairness", response.data)
        self.assertIn(b"different study window", response.data)
        self.assertNotIn(b"eval-heat", response.data)


if __name__ == "__main__":
    unittest.main()
