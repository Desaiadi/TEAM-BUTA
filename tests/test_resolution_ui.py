"""Verify form submission, model wiring, and unavailable-model behavior."""
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from flask import Flask

from app.resolution_ui import resolution_ui


class ResolutionUITests(unittest.TestCase):
    def setUp(self):
        app = Flask(__name__, template_folder=str(Path(__file__).resolve().parents[1] / "app" / "templates"))
        app.config["TESTING"] = True
        app.register_blueprint(resolution_ui)
        # Shared navigation links in the real application.
        app.add_url_rule("/", "index", lambda: "Explore")
        app.add_url_rule("/insights", "insights", lambda: "Insights")
        app.add_url_rule("/model-evaluations", "model_eval_ui.model_eval_page", lambda: "")
        self.client = app.test_client()
        self.data = {"created_date": "2026-07-20T08:30", "agency": "HPD",
                     "complaint_type": "HEAT/HOT WATER", "borough": "BROOKLYN",
                     "incident_zip": "11226", "estimator": "random_forest"}
        self.bundle = {"input_catalog": {
            "choices": {"agency": ["HPD", "DSNY"], "complaint_type": ["HEAT/HOT WATER", "DIRTY CONDITION"],
                        "borough": ["BROOKLYN"], "incident_zip": ["11226"], "descriptor": ["ENTIRE BUILDING"],
                        "open_data_channel_type": ["ONLINE"], "location_type": ["RESIDENTIAL BUILDING"]},
            "complaints_by_agency": {"HPD": ["HEAT/HOT WATER"], "DSNY": ["DIRTY CONDITION"]}}}

    @patch("app.resolution_ui.load_predictor")
    def test_form_and_prediction(self, load):
        predictor = Mock()
        predictor.predict.return_value = {"estimated_hours": 24.5, "estimated_days": 1.02,
                                          "model": "random_forest"}
        bundle = self.bundle
        load.return_value = predictor, bundle
        self.assertEqual(self.client.get("/resolution").status_code, 200)
        response = self.client.post("/resolution", data=self.data)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"24.5 hours", response.data)
        self.assertIn(b"1.02 days", response.data)
        predictor.predict.assert_called_once_with(
            bundle, self.data["created_date"], estimator="random_forest", agency="HPD",
            complaint_type="HEAT/HOT WATER", borough="BROOKLYN", incident_zip="11226",
            descriptor=None, open_data_channel_type=None, location_type=None)

    @patch("app.resolution_ui.load_predictor")
    def test_invalid_inputs_do_not_predict(self, load):
        predictor = Mock()
        load.return_value = predictor, self.bundle
        for changes in ({"created_date": ""}, {"borough": "INVALID"},
                        {"incident_zip": "123"}, {"estimator": "unknown"},
                        {"agency": "random"}, {"complaint_type": "Heat water"},
                        {"agency": "DSNY"}, {"descriptor": "invented"}):
            with self.subTest(changes=changes):
                response = self.client.post("/resolution", data={**self.data, **changes})
                self.assertEqual(response.status_code, 400)
                self.assertIn(b"HEAT/HOT WATER", response.data)
        predictor.predict.assert_not_called()

    @patch("app.resolution_ui.load_predictor")
    def test_bad_timestamp_and_model_failures(self, load):
        predictor = Mock()
        load.return_value = predictor, self.bundle
        predictor.predict.side_effect = ValueError("could not parse timestamp")
        self.assertEqual(self.client.post("/resolution", data=self.data).status_code, 400)
        predictor.predict.side_effect = RuntimeError("internal model details")
        response = self.client.post("/resolution", data=self.data)
        self.assertEqual(response.status_code, 503)
        self.assertNotIn(b"internal model details", response.data)

    @patch("app.resolution_ui.load_predictor", side_effect=FileNotFoundError())
    def test_missing_model(self, load):
        response = self.client.get("/resolution")
        self.assertEqual(response.status_code, 503)
        self.assertIn(b"python -m src.resolution train", response.data)
        self.assertIn(b"disabled", response.data)


if __name__ == "__main__":
    unittest.main()
