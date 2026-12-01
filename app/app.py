"""Team BUTA: the Flask app.

* ``/``                 Explore. Pick one building or two on the 3D map. "Check"
                        shows what to expect inside each building over four months (the
                        model's predictions, red flags, history, landlord, crime)
                        and the live 311 picture on the street around it.
* ``/building/<bbl>``   The full report for one building, as a page of its own.
* ``/insights``         The datasets, the findings and the model evaluation.
* ``/resolution``       Estimate recorded 311 closure time from request details.

Explore reads its building data from three JSON endpoints:

* ``/api/nearest?lat=&lng=``   the apartment building nearest a map click
* ``/api/search?q=``           address search, with each building's coordinates
* ``/api/building/<bbl>``      one building's report and chart series
* ``/api/street?alat=&alng=[&blat=&blng=][&r=]``   noise & sanitation within r m (100/200/500) of
                               one or two points, with a written comparison (src/street.py)

Its 311 data comes from NYC Open Data straight from the browser.

Run from the repository root:

    python app/app.py          # then open http://127.0.0.1:5050

Everything on the building side is precomputed, so the app only loads a few
files at startup and needs no models. That output is not in the repository; if
it is missing the app still starts, Explore keeps its map and live 311
comparison, and it explains which pipeline steps to run.
"""

from __future__ import annotations

import json
import logging
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from flask import Flask, abort, jsonify, redirect, render_template, request, url_for

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # lightweight configuration also used by the map-only view

log = logging.getLogger(__name__)
app = Flask(__name__)

from app.resolution_ui import resolution_ui
app.register_blueprint(resolution_ui)
from app.model_eval_ui import model_eval_ui; app.register_blueprint(model_eval_ui)

# Why the building data is unavailable, if it is: "deps" or "data".
# Explore's map and 311 comparison never depend on either.
DATA_STATUS: str | None = None

# A map click snaps to the nearest apartment building within this distance.
SNAP_METERS = 150
M_PER_DEG_LAT = 111_320


# ---------------------------------------------------------------- data (loaded once)
def load_buildings() -> SimpleNamespace | None:
    """Read the precomputed building tables, or return None if they aren't available.

    The pipeline's output is not in the repository and the analysis stack is a
    heavier install than the map needs, so both are treated as normal states
    the app reports rather than as crashes. Imports happen here, not at module
    level, so `/` serves with nothing but Flask and pandas installed.
    """
    global DATA_STATUS
    try:
        # These drag in scipy, scikit-learn, joblib and pyarrow, so they stay out
        # of the module's own imports.
        from src import address, report
        from src.app_data import ADDRESS_FILE, APP_FILE, BASE_RATES_FILE
        from src.features_housing import TARGET_TYPES, slug
        from src.insights import HISTORY_FILE, INSIGHTS_FILE
    except ImportError as exc:
        DATA_STATUS = "deps"
        log.warning("building data disabled, missing dependency: %s", exc)
        return None

    missing = [p for p in (APP_FILE, ADDRESS_FILE, BASE_RATES_FILE, INSIGHTS_FILE, HISTORY_FILE)
               if not p.exists()]
    if missing:
        DATA_STATUS = "data"
        log.warning("building data disabled, %d pipeline file(s) missing, first: %s",
                    len(missing), missing[0])
        return None

    study_file = config.PROCESSED_DIR / "study.json"
    if not study_file.exists() or json.loads(study_file.read_text()).get("study_id") != config.STUDY_ID:
        DATA_STATUS = "study"
        log.warning("building data disabled: rebuild the configured study window")
        return None

    try:
        buildings = pd.read_parquet(APP_FILE)
        # Every spelling of every building's address (PLUTO + HPD registration ranges)
        search_index = pd.read_parquet(ADDRESS_FILE).dropna(subset=["address"])
        history = pd.read_parquet(HISTORY_FILE).set_index("bbl")
    except ImportError as exc:                 # pandas needs pyarrow to read parquet
        DATA_STATUS = "deps"
        log.warning("building data disabled, cannot read parquet: %s", exc)
        return None

    insights_data = json.loads(INSIGHTS_FILE.read_text())
    if ("history_start" not in buildings or
            not buildings["history_start"].eq(config.HOUSING_WINDOWS["forecast"][0]).all() or
            insights_data.get("study", {}).get("study_id") != config.STUDY_ID):
        DATA_STATUS = "study"
        log.warning("building data disabled: rebuild app_data and insights for this study")
        return None

    buildings["zipcode"] = buildings["zipcode"].astype("string")
    search_index["zipcode"] = search_index["zipcode"].astype("string")
    units = buildings["unitsres"].sum()
    # Coordinates as plain arrays for the nearest-building lookup; a missing
    # coordinate becomes +inf so it can never be the nearest.
    lat = np.nan_to_num(buildings["latitude"].to_numpy(dtype=float), nan=np.inf)
    lon = np.nan_to_num(buildings["longitude"].to_numpy(dtype=float), nan=np.inf)
    return SimpleNamespace(
        buildings=buildings,
        by_bbl=buildings.set_index("bbl", drop=False),
        search_index=search_index,
        lat=lat,
        lon=lon,
        base_rates=json.loads(BASE_RATES_FILE.read_text()),
        city={
            # citywide complaints per 100 apartments, per problem type
            # (the same scale as the landlord rates)
            "ll_rate": {t: buildings[f"c_{slug(t)}"].sum() / units * 100 for t in TARGET_TYPES},
            "crime": {c[6:]: float(buildings[c].median())
                      for c in buildings.columns if c.startswith("crime_")
                      and pd.api.types.is_numeric_dtype(buildings[c]) and c != "crime_exposure_fraction"},
        },
        insights=insights_data,   # built by `python -m src.insights`
        history=history,
        history_years=sorted(history["year"].unique().tolist()),
        # Kept so the routes don't need the heavy imports themselves
        address=address,
        report=report,
        target_types=TARGET_TYPES,
    )


D = load_buildings()


def load_street():
    """The noise & sanitation index (src/street.py), or None if it isn't built.

    Independent of the building data: either can be missing without the other.
    """
    try:
        from src import street
    except ImportError as exc:
        log.warning("street profile disabled, missing dependency: %s", exc)
        return None
    if not (street.CLEAN_FILE.exists() and street.BUILDINGS_FILE.exists()):
        log.warning("street profile disabled: run `python -m src.street`")
        return None
    return street.StreetIndex.load()


STREET = load_street()


def building_charts(bbl: str, data: dict) -> dict:
    """Series for a building's charts, as plain lists."""
    years = D.history_years
    h = D.history.loc[[bbl]] if bbl in D.history.index else D.history.iloc[0:0]
    table = (h.pivot_table(index="year", columns="series", values="n", aggfunc="sum")
             .reindex(years).fillna(0))
    col = lambda name: [int(x) for x in table[name]] if name in table else [0] * len(years)
    return {
        "years": [str(y) + " Jan–Oct" for y in years],
        "complaints": {t: col(t) for t in D.target_types},
        "violations": {k: col(f"class {k}") for k in "ABC"},
        "risk": {"labels": [r["label"].split(" (")[0] for r in data["risks"]],
                 "building": [r["prob"] for r in data["risks"]],
                 "typical": [D.base_rates[r["type"]] for r in data["risks"]]},
        "landlord": {"labels": [r["label"].split(" (")[0] for r in data["landlord_rates"]],
                     "landlord": [None if pd.isna(r["landlord"]) else float(r["landlord"])
                                  for r in data["landlord_rates"]],
                     "city": [float(r["city"]) for r in data["landlord_rates"]]},
        "crime": {"labels": list(data["crime"]),
                  "here": [float(v["here"]) for v in data["crime"].values()],
                  "city": [float(v["city"]) for v in data["crime"].values()]},
    }


def building_payload(bbl: str) -> tuple[dict, list[dict], dict]:
    """One building's report, its landlord's nearby buildings, and its chart series."""
    row = D.by_bbl.loc[bbl]
    data = D.report.building_report(row, D.base_rates, D.city)
    for r in data["risks"]:
        r["typical"] = D.base_rates[r["type"]]   # the share of all buildings with it

    # The landlord's other buildings, for the map (nearest 150 within ~3 km)
    same = D.buildings[(D.buildings["landlord_id"] == row["landlord_id"])
                       & (D.buildings["bbl"] != bbl)]
    if row["portfolio_buildings"] > 1 and len(same):
        d = np.hypot(same["latitude"] - row["latitude"],
                     (same["longitude"] - row["longitude"]) * 0.76)
        same = same.assign(_d=d)[d < 0.03].nsmallest(150, "_d")
    else:
        same = same.iloc[0:0]
    others = [{"lat": r.latitude, "lon": r.longitude, "address": r.address, "bbl": r.bbl,
               "risk": float(r.overall_risk)} for r in same.itertuples()]
    return data, others, building_charts(bbl, data)


def jsonable(x):
    """Plain JSON values: numpy scalars unwrapped, NaN / NA / inf as null.

    Flask would write NaN as a bare token, which browsers refuse to parse.
    """
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float):
        return None if math.isnan(x) or math.isinf(x) else x
    if x is None or isinstance(x, (bool, int, str)):
        return x
    try:
        if pd.isna(x):
            return None
    except (TypeError, ValueError):
        pass
    return str(x)


# ---------------------------------------------------------------- pages
@app.get("/")
def index():
    """Explore: one or two buildings on the map, their reports, and the street around them."""
    return render_template("explore.html", data_ready=D is not None, reason=DATA_STATUS,
                           type_order=D.target_types if D is not None else [],
                           study_start=config.STUDY_START_DATE, study_end=config.STUDY_END_DATE,
                           study_end_exclusive=config.STUDY_END_EXCLUSIVE)


@app.get("/building/<bbl>")
def building(bbl: str):
    if D is None:
        return redirect(url_for("index"))
    if bbl not in D.by_bbl.index:
        abort(404)
    data, others, charts = building_payload(bbl)
    return render_template("building.html", b=data, others=others, charts=charts,
                           type_order=D.target_types)


@app.get("/insights")
def insights():
    if D is None:
        return redirect(url_for("index"))
    return render_template("insights.html", ins=D.insights, type_order=D.target_types)


# The building search used to have a page of its own; it now lives in Explore.
@app.get("/rent")
def rent():
    return redirect(url_for("index"))


@app.get("/search")
def search_page():
    return redirect(url_for("index"))


# ---------------------------------------------------------------- API
def _coords(bbl: str) -> tuple[float | None, float | None]:
    if bbl not in D.by_bbl.index:
        return None, None
    lat, lon = D.by_bbl.at[bbl, "latitude"], D.by_bbl.at[bbl, "longitude"]
    return (None, None) if pd.isna(lat) or pd.isna(lon) else (float(lat), float(lon))


@app.get("/api/search")
def api_search():
    if D is None:
        return jsonify([])
    hits = D.address.search(D.search_index, request.args.get("q", ""), limit=8)
    out = []
    for h in hits.itertuples():
        lat, lon = _coords(h.bbl)
        out.append({"bbl": h.bbl, "address": h.address, "borough": h.borough,
                    "zipcode": h.zipcode, "units": int(h.unitsres), "lat": lat, "lon": lon})
    return jsonify(jsonable(out))


@app.get("/api/nearest")
def api_nearest():
    """The apartment building nearest a point, if there is one within SNAP_METERS."""
    if D is None:
        return jsonify({"found": False, "reason": "no-data"})
    try:
        lat, lng = float(request.args["lat"]), float(request.args["lng"])
    except (KeyError, ValueError):
        abort(400)
    dy = (D.lat - lat) * M_PER_DEG_LAT
    dx = (D.lon - lng) * M_PER_DEG_LAT * math.cos(math.radians(lat))
    dist = np.hypot(dx, dy)
    i = int(np.argmin(dist))
    if not dist[i] <= SNAP_METERS:
        return jsonify({"found": False, "distance_m": None if math.isinf(dist[i]) else round(float(dist[i]))})
    row = D.buildings.iloc[i]
    return jsonify(jsonable({
        "found": True, "bbl": row["bbl"], "address": row["address"], "borough": row["borough"],
        "units": int(row["unitsres"]), "lat": row["latitude"], "lon": row["longitude"],
        "distance_m": round(float(dist[i])),
    }))


@app.get("/api/building/<bbl>")
def api_building(bbl: str):
    if D is None:
        return jsonify({"error": "building data is not built"}), 503
    if bbl not in D.by_bbl.index:
        abort(404)
    data, _, charts = building_payload(bbl)
    return jsonify(jsonable({"report": data, "charts": charts,
                             "url": url_for("building", bbl=bbl)}))


@app.get("/api/street")
def api_street():
    """Noise & sanitation within r m (100, 200 or 500) of one point (alat, alng) or two (+ blat, blng),
    with a written report: one paragraph for one point, a comparison for two."""
    if STREET is None:
        return jsonify({"error": "street data is not built"}), 503
    from src import street

    def point(k: str) -> tuple[float, float] | None:
        try:
            lat, lng = float(request.args[f"{k}lat"]), float(request.args[f"{k}lng"])
        except (KeyError, ValueError):
            return None
        b = config.NYC_BBOX
        if not (b["lat_min"] <= lat <= b["lat_max"] and b["lon_min"] <= lng <= b["lon_max"]):
            abort(400)
        return lat, lng

    a, b = point("a"), point("b")
    radius = request.args.get("r", config.STREET_RADIUS_M, type=int)
    if a is None or radius not in STREET.radii:
        abort(400)
    out = {"A": STREET.profile(*a, radius), "radius_m": radius, "caveat": street.caveat(radius)}
    if b is None:
        out["report"] = street.profile_report(out["A"], "This building")
    else:
        out["B"] = STREET.profile(*b, radius)
        out["distance_m"] = street.distance_m(out["A"], out["B"])
        out["report"] = street.compare_report(out["A"], out["B"], "Building A", "Building B")
    return jsonify(jsonable(out))


@app.template_filter("pct")
def pct(x):
    return "–" if x is None or pd.isna(x) else f"{x:.0%}"


@app.template_filter("num")
def num(x, digits=0):
    return "–" if x is None or pd.isna(x) else f"{x:,.{digits}f}"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if D is None:
        log.warning("No processed building data found. Explore's map and 311 comparison "
                    "work; it explains which pipeline steps to run for the building reports.")
    app.run(debug=False, port=5050)
