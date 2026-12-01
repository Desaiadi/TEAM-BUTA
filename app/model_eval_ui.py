"""Model Evaluations page: the 7 housing risk models scored separately in each borough.

Reads data/processed/app_model_eval.json, built by `python -m src.fairness`.
The file is loaded lazily on the first request (and again if it is rebuilt),
so the rest of the app starts and works without it; if it is missing the page
explains which command builds it.
"""
from __future__ import annotations

import json

from flask import Blueprint, current_app, render_template

from src import config

model_eval_ui = Blueprint("model_eval_ui", __name__)

# Same path as src.fairness.EVAL_FILE; not imported from there so the app
# doesn't load scikit-learn just to read a JSON file.
EVAL_FILE = config.PROCESSED_DIR / "app_model_eval.json"
_cache: dict = {}


def load_eval() -> tuple[dict | None, str | None]:
    """The page data and None, or None and why it is unavailable ("missing" or "study")."""
    try:
        key = (str(EVAL_FILE), EVAL_FILE.stat().st_mtime)
    except OSError:
        return None, "missing"
    if _cache.get("key") != key:
        try:
            _cache.update(key=key, data=json.loads(EVAL_FILE.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            current_app.logger.exception("could not read %s", EVAL_FILE)
            return None, "missing"
    data = _cache["data"]
    if data.get("study", {}).get("study_id") != config.STUDY_ID:
        return None, "study"
    return data, None


def heat_rows(ev: dict, model: str = "gbm") -> list[dict]:
    """AUC table for the heatmap: one row per problem, one cell per borough, then the citywide value."""
    by_key = {(r["problem"], r["borough"]): r for r in ev["metrics"] if r["model"] == model}
    rows = []
    for t in ev["problems"]:
        cells = []
        for b in ev["boroughs"]:
            r = by_key.get((t, b["name"]), {})
            auc = r.get("auc")
            # Shade from 0.5 (coin flip, white) to 1.0 (perfect, full teal).
            shade = None if auc is None else round(max(0.0, min(1.0, (auc - 0.5) / 0.5)), 3)
            cells.append({**r, "shade": shade})
        rows.append({"problem": t, "cells": cells, "city": by_key.get((t, "Citywide"), {})})
    return rows


@model_eval_ui.get("/model-evaluations")
def model_eval_page():
    ev, reason = load_eval()
    return render_template("model_evaluations.html", ev=ev, reason=reason,
                           heat=heat_rows(ev) if ev else [])
