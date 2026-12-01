"""Does the housing model work equally well in every borough?

    python -m src.fairness      (after src.features_housing)

Complaints are reported events, and reporting habits may differ by borough. If
they do, a model trained on the whole city can rank buildings well in one
borough and badly in another, or over- or under-estimate risk in some of them.

* The 7 problem-type models are trained ONCE on the full training set, with the
  same settings and time split as src/insights.py (Jan–Jun 2025 history →
  Jul–Oct 2025 outcomes; tested on the matching 2026 windows).
* Only the TEST predictions are split by borough. For each problem × borough ×
  model (gradient boosting, logistic regression, "had it before" baseline) we
  compute AUC, average precision, lift, Brier score and the calibration ratio
  (mean predicted / observed rate), with bootstrap 95% confidence intervals.
* A borough "differs from citywide" only when its 95% interval excludes the
  citywide value. Boroughs with fewer than 30 positives are kept but not scored.

Writes:

  reports/model_by_borough.csv          one row per problem × borough × model (+ Citywide)
  data/processed/app_model_eval.json    everything the Model Evaluations page needs
  reports/figures/model_by_borough_auc.png, model_by_borough_calibration.png
"""

from __future__ import annotations

import json
import logging
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src import config
from src import features_housing as F
from src import model_housing as M

log = logging.getLogger(__name__)

EVAL_FILE = config.PROCESSED_DIR / "app_model_eval.json"
TABLE_FILE = config.REPORTS_DIR / "model_by_borough.csv"

# The feature tables store PLUTO's borough names in capitals.
BOROUGHS = {"MANHATTAN": "Manhattan", "BRONX": "Bronx", "BROOKLYN": "Brooklyn",
            "QUEENS": "Queens", "STATEN ISLAND": "Staten Island"}
CITYWIDE = "Citywide"
MODELS = {"gbm": "Gradient boosting", "logit": "Logistic regression", "baseline": "Had it before (baseline)"}
MIN_POSITIVES = 30
N_BOOT = 200
SEED = 0
CI_METRICS = ["auc", "avg_precision", "calibration_ratio", "gain_over_baseline"]


def _round(x, d=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)


# --------------------------------------------------------------------------
# Metrics for one group of buildings
# --------------------------------------------------------------------------
def group_metrics(y, p, kind: str = "model", min_positives: int = MIN_POSITIVES) -> dict:
    """Scores for one group: ranking (AUC), finding positives (AP, lift) and honesty (Brier, calibration).

    kind="baseline": `p` are history counts, not probabilities. AUC and AP rank by
    the counts; the Brier score uses had it = 1, else 0 (as model_housing.baseline_scores);
    the calibration ratio is not defined.
    """
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    n, pos = len(y), int(y.sum())
    out = {"n_buildings": n, "n_positives": pos, "base_rate": pos / n if n else np.nan,
           "reliable": pos >= min_positives and pos < n,
           "auc": np.nan, "avg_precision": np.nan, "lift": np.nan, "brier": np.nan, "calibration_ratio": np.nan}
    if not out["reliable"]:
        return out
    out["auc"] = roc_auc_score(y, p)
    out["avg_precision"] = average_precision_score(y, p)
    out["lift"] = out["avg_precision"] / out["base_rate"]
    out["brier"] = brier_score_loss(y, np.minimum(p, 1) if kind == "baseline" else p)
    if kind != "baseline":
        out["calibration_ratio"] = p.mean() / y.mean()
    return out


# Fast equivalents for the bootstrap (thousands of resamples). They give the same
# values as sklearn's roc_auc_score / average_precision_score, ties included
# (tests/test_fairness.py checks this).
def fast_auc(y, p) -> float:
    """AUC as the Mann–Whitney statistic on average ranks."""
    pos = y == 1
    n1 = pos.sum()
    n0 = len(y) - n1
    return (rankdata(p)[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def fast_ap(y, p) -> float:
    """Average precision: precision at each distinct threshold, weighted by the recall gained."""
    order = np.argsort(-p, kind="mergesort")
    ys, ps = y[order], p[order]
    last = np.r_[np.nonzero(np.diff(ps))[0], len(ps) - 1]      # last row of each tied score
    tps = np.cumsum(ys)[last]
    precision = tps / (last + 1)
    recall = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))


def calibration_ratio(y, p) -> float:
    """Mean predicted / observed rate: >1 overestimates risk, <1 underestimates."""
    return float(np.mean(p) / np.mean(y))


def gain_auc(y, p_model, p_base) -> float:
    """AUC the model adds over the "had it before" baseline, on the same buildings."""
    return fast_auc(y, p_model) - fast_auc(y, p_base)


BOOT_METRICS: dict[str, Callable] = {"auc": fast_auc, "avg_precision": fast_ap,
                                     "calibration_ratio": calibration_ratio, "gain_over_baseline": gain_auc}


def bootstrap_ci(y, p, metric: Callable, n_boot: int = N_BOOT, rng=None, level: float = 0.95) -> tuple[float, float]:
    """Percentile CI from resampling buildings with replacement.

    `p` is one score array or a tuple of them (e.g. model and baseline scores,
    resampled together). Resamples with a single class are skipped.
    """
    rng = rng if rng is not None else np.random.default_rng(SEED)
    y = np.asarray(y, dtype=int)
    ps = [np.asarray(a, dtype=float) for a in (p if isinstance(p, tuple) else (p,))]
    n, stats = len(y), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        stats.append(metric(yy, *[a[idx] for a in ps]))
    if not stats:
        return np.nan, np.nan
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(stats, [tail, 100 - tail])
    return float(lo), float(hi)


def calibration_bins(y, p, bins: int = 10) -> dict:
    """Mean predicted vs observed rate in quantile bins of the predicted probability."""
    p = np.asarray(p, dtype=float)
    band = pd.qcut(p, bins, duplicates="drop")
    cal = pd.DataFrame({"pred": p, "obs": np.asarray(y, dtype=float)}).groupby(band, observed=True).mean()
    return {"pred": [_round(x) for x in cal["pred"]], "obs": [_round(x) for x in cal["obs"]]}


# --------------------------------------------------------------------------
# Predictions (trained once, citywide) and the per-borough table
# --------------------------------------------------------------------------
def fit_predictions(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Test scores per problem and model; same models and settings as src/insights.py."""
    cols = F.feature_columns(train)
    X_tr, X_te = M.to_matrix(train, cols), M.to_matrix(test, cols)
    preds = {}
    for t in F.TARGET_TYPES:
        s = F.slug(t)
        y_tr = train[f"y_{s}"]
        gbm = M.make_model("gbm").fit(X_tr, y_tr)
        logit = M.make_model("logit").fit(X_tr.fillna(0), y_tr)
        preds[t] = {"gbm": gbm.predict_proba(X_te)[:, 1],
                    "logit": logit.predict_proba(X_te.fillna(0))[:, 1],
                    "baseline": test[f"c_{s}"].to_numpy(dtype=float)}      # as M.baseline_scores
        log.info("fitted %s", t)
    return preds


def _outside(value, lo, hi) -> bool:
    return bool(not np.isnan(lo) and not np.isnan(value) and (value < lo or value > hi))


def evaluate_by_group(test: pd.DataFrame, preds: dict, group_col: str = "borough", n_boot: int = N_BOOT,
                      seed: int = SEED, min_positives: int = MIN_POSITIVES) -> pd.DataFrame:
    """One row per problem × group × model, plus a Citywide row per problem × model.

    Every CI in one problem × group cell uses the same resampled buildings
    (a fresh generator with the same seed), so the model and the baseline are
    compared on identical resamples.
    """
    groups = test[group_col].astype("string")
    names = [g for g in BOROUGHS if g in set(groups.dropna())] + sorted(set(groups.dropna()) - set(BOROUGHS))
    rows = []
    for t in preds:
        y_all = test[f"y_{F.slug(t)}"].to_numpy(dtype=int)
        city = {m: group_metrics(y_all, p, "baseline" if m == "baseline" else "model", min_positives)
                for m, p in preds[t].items()}
        for m in city:
            city[m]["gain_over_baseline"] = (city[m]["auc"] - city["baseline"]["auc"]) if m != "baseline" else np.nan
            rows.append({"problem": t, "borough": CITYWIDE, "model": m, **city[m]})
        for g in names:
            mask = (groups == g).fillna(False).to_numpy()
            y = y_all[mask]
            base = preds[t]["baseline"][mask]
            for m, p_all in preds[t].items():
                kind = "baseline" if m == "baseline" else "model"
                p = p_all[mask]
                r = {"problem": t, "borough": BOROUGHS.get(g, g), "model": m,
                     **group_metrics(y, p, kind, min_positives)}
                r["gain_over_baseline"] = np.nan
                if r["reliable"] and m != "baseline":
                    r["gain_over_baseline"] = r["auc"] - roc_auc_score(y, base)
                for k in CI_METRICS:
                    r[f"{k}_lo"] = r[f"{k}_hi"] = np.nan
                    if not r["reliable"] or (m == "baseline" and k in ("calibration_ratio", "gain_over_baseline")):
                        continue
                    args = (p, base) if k == "gain_over_baseline" else p
                    r[f"{k}_lo"], r[f"{k}_hi"] = bootstrap_ci(y, args, BOOT_METRICS[k], n_boot,
                                                              np.random.default_rng(seed))
                r["auc_differs"] = _outside(city[m]["auc"], r["auc_lo"], r["auc_hi"])
                r["calibration_differs"] = _outside(city[m]["calibration_ratio"], r["calibration_ratio_lo"],
                                                    r["calibration_ratio_hi"])
                r["differs_from_city"] = r["auc_differs"] or r["calibration_differs"]
                rows.append(r)
        log.info("scored %s by %s", t, group_col)
    table = pd.DataFrame(rows)
    for k in ("auc_differs", "calibration_differs", "differs_from_city"):
        table[k] = table[k].fillna(False).astype(bool)
    lead = ["problem", "borough", "model", "n_buildings", "n_positives", "base_rate", "reliable"]
    return table[lead + [c for c in table.columns if c not in lead]]


def calibration_curves(test: pd.DataFrame, preds: dict, group_col: str = "borough", model: str = "gbm",
                       min_positives: int = MIN_POSITIVES) -> dict:
    """{problem: {borough: {pred, obs}}} for the chosen model; boroughs with too few cases are left out."""
    groups = test[group_col].astype("string")
    out = {}
    for t in preds:
        y_all = test[f"y_{F.slug(t)}"].to_numpy(dtype=int)
        p_all = preds[t][model]
        out[t] = {CITYWIDE: calibration_bins(y_all, p_all)}
        for g in BOROUGHS:
            mask = (groups == g).fillna(False).to_numpy()
            if mask.any() and y_all[mask].sum() >= min_positives:
                out[t][BOROUGHS[g]] = calibration_bins(y_all[mask], p_all[mask])
    return out


# --------------------------------------------------------------------------
# Plain-English findings
# --------------------------------------------------------------------------
def findings(table: pd.DataFrame, model: str = "gbm") -> list[dict]:
    """One short paragraph per problem type, stating a borough difference only when it is significant."""
    out = []
    for t in table["problem"].unique():
        rows = table[(table["problem"] == t) & (table["model"] == model)]
        city = rows[rows["borough"] == CITYWIDE].iloc[0]
        b = rows[rows["borough"] != CITYWIDE]
        ok, few = b[b["reliable"]], b.loc[~b["reliable"], "borough"].tolist()
        parts = []
        cal = ok[ok["calibration_differs"]]
        if len(cal):
            # The flagged borough furthest from the citywide ratio, described against 1.0 and against citywide.
            r = cal.loc[np.log(cal["calibration_ratio"] / city["calibration_ratio"]).abs().idxmax()]
            ratio, c = r["calibration_ratio"], city["calibration_ratio"]
            direction = "overestimates" if ratio > 1 else "underestimates"
            relative = "further from" if abs(np.log(ratio)) > abs(np.log(c)) else "closer to"
            parts.append(f"Calibration differs most from citywide in {r['borough']}: the model {direction} risk there, "
                         f"predicting {ratio:.2f}× the observed rate (95% CI {r['calibration_ratio_lo']:.2f}–"
                         f"{r['calibration_ratio_hi']:.2f}), {relative} 1.0 than the {c:.2f}× citywide.")
        else:
            parts.append("Calibration: no significant difference from citywide in any borough.")
        weak = ok[ok["auc_differs"] & (ok["auc"] < city["auc"])]
        if len(weak):
            r = weak.loc[weak["auc"].idxmin()]
            parts.append(f"Ranking is weakest in {r['borough']} (AUC {r['auc']:.3f}, 95% CI {r['auc_lo']:.3f}–"
                         f"{r['auc_hi']:.3f}, against {city['auc']:.3f} citywide).")
        else:
            parts.append("Ranking: no borough is significantly worse than citywide.")
        if few:
            parts.append(f"Too few cases to judge in {', '.join(few)}.")
        out.append({"problem": t, "significant": bool(len(cal) or len(weak)), "text": " ".join(parts)})
    return out


# --------------------------------------------------------------------------
# Figures (for the notebook and slides)
# --------------------------------------------------------------------------
def plot_auc_by_borough(table: pd.DataFrame, model: str = "gbm"):
    """Test AUC per problem type and borough, with 95% CIs and the citywide value as a grey tick."""
    import matplotlib.pyplot as plt
    rows = table[table["model"] == model]
    problems, boroughs = list(rows["problem"].unique()), list(BOROUGHS.values())
    colors = ["#142e32", "#178570", "#d87844", "#a97a26", "#6b7f99"]
    fig, ax = plt.subplots(figsize=(13, 5))
    w = 0.8 / len(boroughs)
    x = np.arange(len(problems))
    for j, b in enumerate(boroughs):
        r = rows[rows["borough"] == b].set_index("problem").reindex(problems)
        err = np.vstack([r["auc"] - r["auc_lo"], r["auc_hi"] - r["auc"]])
        ax.bar(x + (j - 2) * w, r["auc"], w, yerr=err, capsize=2, color=colors[j], label=b,
               error_kw={"elinewidth": 1, "ecolor": "#333333"})
    city = rows[rows["borough"] == CITYWIDE].set_index("problem").reindex(problems)["auc"]
    ax.hlines(city, x - 0.42, x + 0.42, color="#8a9a94", linewidth=2.5, label="Citywide")
    ax.set_xticks(x, problems)
    ax.set_ylim(0.5, 1)
    ax.set_ylabel("Test AUC (Jul–Oct 2026)")
    ax.set_title(f"{MODELS[model]}: AUC by borough, with 95% bootstrap intervals", loc="left", fontweight="bold")
    ax.legend(ncol=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    return fig


def plot_calibration_by_borough(table: pd.DataFrame, model: str = "gbm"):
    """Calibration ratio (mean predicted / observed) per problem and borough; 1.0 = honest."""
    import matplotlib.pyplot as plt
    rows = table[(table["model"] == model)]
    problems, boroughs = list(rows["problem"].unique()), list(BOROUGHS.values())
    fig, axes = plt.subplots(1, len(problems), figsize=(16, 4.2), sharey=True)
    for ax, t in zip(np.atleast_1d(axes), problems):
        r = rows[(rows["problem"] == t) & (rows["borough"] != CITYWIDE)].set_index("borough").reindex(boroughs)
        y = np.arange(len(boroughs))
        err = np.vstack([r["calibration_ratio"] - r["calibration_ratio_lo"],
                         r["calibration_ratio_hi"] - r["calibration_ratio"]])
        colors = ["#d87844" if d else "#178570" for d in r["calibration_differs"].fillna(False)]
        ax.errorbar(r["calibration_ratio"], y, xerr=err, fmt="none", ecolor="#555555", elinewidth=1, capsize=2)
        ax.scatter(r["calibration_ratio"], y, color=colors, zorder=3)
        ax.axvline(1, color="#8a9a94", linestyle="--", linewidth=1)
        city = rows[(rows["problem"] == t) & (rows["borough"] == CITYWIDE)]["calibration_ratio"].iloc[0]
        ax.axvline(city, color="#8a9a94", linewidth=2, alpha=0.6)
        ax.set_title(t, fontsize=11)
        ax.set_yticks(y, boroughs)
        ax.invert_yaxis()
        ax.set_xlabel("predicted / observed")
    fig.suptitle("Calibration by borough (dashed: honest = 1.0; grey line: citywide; orange: differs from citywide)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Build the files
# --------------------------------------------------------------------------
def _records(table: pd.DataFrame) -> list[dict]:
    out = []
    for r in table.to_dict("records"):
        out.append({k: (_round(v) if isinstance(v, (float, np.floating)) else
                        bool(v) if isinstance(v, (bool, np.bool_)) else
                        int(v) if isinstance(v, (np.integer,)) else v) for k, v in r.items()})
    return out


def page_data(table: pd.DataFrame, curves: dict, train: pd.DataFrame, test: pd.DataFrame,
              n_boot: int = N_BOOT) -> dict:
    """Everything the Model Evaluations page reads, as plain JSON values."""
    from src.study import metadata
    counts = test["borough"].astype("string").value_counts()
    gbm = table[(table["model"] == "gbm") & (table["borough"] != CITYWIDE)]
    return {
        "study": metadata(), "built": pd.Timestamp.today().strftime("%Y-%m-%d"),
        "n_train": int(len(train)), "n_test": int(len(test)), "n_boot": n_boot, "min_positives": MIN_POSITIVES,
        "problems": list(table["problem"].unique()), "models": MODELS,
        "boroughs": [{"code": g, "name": n, "n_buildings": int(counts.get(g, 0))} for g, n in BOROUGHS.items()],
        "n_cells": int(len(gbm)), "n_reliable": int(gbm["reliable"].sum()),
        "n_differs": int(gbm["differs_from_city"].sum()),
        "n_auc_differs": int(gbm["auc_differs"].sum()), "n_calibration_differs": int(gbm["calibration_differs"].sum()),
        "metrics": _records(table), "calibration": curves, "findings": findings(table),
    }


def check_against_insights(table: pd.DataFrame) -> None:
    """Sanity check: citywide GBM AUC here should match the Data & model page."""
    from src.insights import INSIGHTS_FILE
    if not INSIGHTS_FILE.exists():
        return
    perf = {r["type"]: r["auc_gbm"] for r in json.loads(INSIGHTS_FILE.read_text())["model"]["performance"]}
    city = table[(table["model"] == "gbm") & (table["borough"] == CITYWIDE)].set_index("problem")["auc"]
    gaps = {t: abs(round(city[t], 4) - perf[t]) for t in city.index if t in perf}
    if max(gaps.values(), default=0) > 1e-4:
        log.warning("citywide GBM AUC differs from app_insights.json: %s", gaps)
    else:
        log.info("citywide GBM AUC matches the Data & model page for all %d problem types", len(gaps))


def build(n_boot: int = N_BOOT) -> dict:
    from src import plots
    train = pd.read_parquet(str(F.FEATURES_FILE).format(window="train"))
    test = pd.read_parquet(str(F.FEATURES_FILE).format(window="test"))
    preds = fit_predictions(train, test)
    table = evaluate_by_group(test, preds, "borough", n_boot=n_boot)
    check_against_insights(table)
    curves = calibration_curves(test, preds)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLE_FILE, index=False)
    data = page_data(table, curves, train, test, n_boot)
    EVAL_FILE.write_text(json.dumps(data), encoding="utf-8")
    import matplotlib.pyplot as plt
    for fig, name in ((plot_auc_by_borough(table), "model_by_borough_auc"),
                      (plot_calibration_by_borough(table), "model_by_borough_calibration")):
        plots.save(fig, name)
        plt.close(fig)
    log.info("saved %s, %s and two figures", TABLE_FILE.name, EVAL_FILE.name)
    return data


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    build()
