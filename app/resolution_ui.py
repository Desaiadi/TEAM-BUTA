"""Web form for the existing recorded-closure predictor; loaded independently of housing data."""
from functools import lru_cache

from flask import Blueprint, current_app, render_template, request

from src import config

resolution_ui = Blueprint("resolution_ui", __name__)
FIELDS = {
    "complaint_type": "Complaint type",
    "agency": "Agency",
    "created_date": "Filing date and time (New York)",
    "descriptor": "Descriptor (optional)",
    "borough": "Borough",
    "incident_zip": "ZIP code (optional)",
    "open_data_channel_type": "Reporting channel (optional)",
    "location_type": "Location type (optional)",
}
ESTIMATORS = {
    "gradient_boosting": "Gradient boosting (default)",
    "linear_regression": "Linear regression",
    "decision_tree": "Decision tree",
    "random_forest": "Random forest",
}


@lru_cache(maxsize=1)
def load_predictor():
    # Only load the repository's trusted artifact, never a user-supplied path.
    import joblib
    from src import resolution

    bundle = joblib.load(resolution.MODEL)
    if bundle.get("metadata", {}).get("study_id") != config.STUDY_ID:
        raise ValueError("Outdated study model")
    if "input_catalog" not in bundle:
        raise ValueError("Model has no training input catalog; retrain")
    return resolution, bundle


@resolution_ui.route("/resolution", methods=["GET", "POST"])
def resolution_page():
    values = {key: request.form.get(key, "").strip() for key in FIELDS}
    for key in values:
        if key != "created_date":
            values[key] = values[key].upper()
    estimator = request.form.get("estimator", "gradient_boosting")
    result, error, unavailable, status = None, None, False, 200
    catalog = {"choices": {}, "complaints_by_agency": {}}
    try:
        predictor, bundle = load_predictor()
        catalog = bundle["input_catalog"]
    except Exception:
        current_app.logger.exception("311 closure predictor unavailable")
        unavailable = True
        error = ("The closure-time predictor is unavailable. Install requirements.txt, "
                 "run python -m src.resolution train, then restart the app.")
        status = 503
    else:
        if request.method == "POST":
            try:
                for key in ("created_date", "agency", "complaint_type", "borough"):
                    if not values[key]:
                        raise ValueError(f"Enter {FIELDS[key].lower()}.")
                if any(len(value) > 200 for value in values.values()):
                    raise ValueError("Keep each field under 200 characters.")
                if values["borough"] not in config.VALID_BOROUGHS:
                    raise ValueError("Select a valid NYC borough.")
                zipcode = values["incident_zip"]
                if zipcode and (len(zipcode) != 5 or not zipcode.isascii() or not zipcode.isdigit()):
                    raise ValueError("Enter a five-digit ZIP code.")
                if estimator not in ESTIMATORS:
                    raise ValueError("Select an available prediction model.")
                for key, choices in catalog["choices"].items():
                    if values[key] and values[key] not in choices:
                        raise ValueError(f"Select a supported {FIELDS[key].replace(' (optional)', '').lower()} from the list.")
                if values["complaint_type"] not in catalog["complaints_by_agency"].get(values["agency"], []):
                    raise ValueError("Select an agency observed for this complaint type in the training data.")
                result = predictor.predict(
                    bundle, values["created_date"], estimator=estimator,
                    **{key: value or None for key, value in values.items() if key != "created_date"})
            except (ValueError, TypeError, OverflowError) as exc:
                # Preserve actionable validation messages, but avoid exposing model internals.
                error = str(exc) if str(exc).startswith(("Enter ", "Select ", "Keep ", "Filing timestamp")) else (
                    "Check the filing date and request details. Use a valid New York local time.")
                status = 400
            except Exception:
                current_app.logger.exception("311 prediction failed")
                error = "The prediction could not be calculated. Try again or restart the app."
                status = 503
    return render_template("resolution.html", fields=FIELDS, values=values,
                           estimators=ESTIMATORS, estimator=estimator, result=result,
                           error=error, unavailable=unavailable, catalog=catalog), status
