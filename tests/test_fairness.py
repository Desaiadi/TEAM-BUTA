"""Per-borough model evaluation (src/fairness.py) on synthetic data only."""
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src import fairness as FA
from src.features_housing import slug


def synthetic(sizes: dict, scale: dict | None = None, problems=("heat/hot water", "pests"), seed=0):
    """Test frame + predictions. `scale[borough]` multiplies that borough's predictions (miscalibration)."""
    rng = np.random.default_rng(seed)
    frames, preds = [], {t: {"gbm": [], "logit": [], "baseline": []} for t in problems}
    for borough, n in sizes.items():
        f = pd.DataFrame({"borough": [borough] * n})
        for t in problems:
            p = rng.uniform(0.02, 0.3, n)
            y = (rng.random(n) < p).astype("int8")
            f[f"y_{slug(t)}"] = y
            k = (scale or {}).get(borough, 1.0)
            preds[t]["gbm"].append(np.clip(p * k, 0, 1))
            preds[t]["logit"].append(np.clip(p * k + rng.normal(0, 0.02, n), 0.001, 1))
            preds[t]["baseline"].append(rng.poisson(p * 3).astype(float))
        frames.append(f)
    preds = {t: {m: np.concatenate(v) for m, v in d.items()} for t, d in preds.items()}
    return pd.concat(frames, ignore_index=True), preds


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_perfect_and_random_auc(self):
        y = (self.rng.random(5000) < 0.2).astype(int)
        self.assertEqual(FA.group_metrics(y, y.astype(float))["auc"], 1.0)
        self.assertAlmostEqual(FA.group_metrics(y, self.rng.random(5000))["auc"], 0.5, delta=0.03)

    def test_calibration_ratio(self):
        p = self.rng.uniform(0.02, 0.3, 50_000)
        y = (self.rng.random(50_000) < p).astype(int)
        self.assertAlmostEqual(FA.group_metrics(y, p)["calibration_ratio"], 1.0, delta=0.03)
        self.assertAlmostEqual(FA.group_metrics(y, 2 * p)["calibration_ratio"], 2.0, delta=0.06)

    def test_lift_is_ap_over_base_rate(self):
        p = self.rng.random(3000)
        y = (self.rng.random(3000) < p * 0.3).astype(int)
        m = FA.group_metrics(y, p)
        self.assertAlmostEqual(m["lift"], m["avg_precision"] / m["base_rate"])

    def test_too_few_positives(self):
        y = np.zeros(1000, dtype=int)
        y[:29] = 1
        m = FA.group_metrics(y, self.rng.random(1000))
        self.assertFalse(m["reliable"])
        for k in ("auc", "avg_precision", "lift", "brier", "calibration_ratio"):
            self.assertTrue(np.isnan(m[k]), k)
        self.assertEqual(m["n_positives"], 29)

    def test_baseline_has_no_calibration_ratio(self):
        y = (self.rng.random(2000) < 0.2).astype(int)
        m = FA.group_metrics(y, self.rng.poisson(1, 2000).astype(float), kind="baseline")
        self.assertTrue(np.isnan(m["calibration_ratio"]))
        self.assertFalse(np.isnan(m["brier"]))

    def test_fast_metrics_match_sklearn_with_ties(self):
        y = (self.rng.random(4000) < 0.15).astype(int)
        for p in (self.rng.random(4000), self.rng.poisson(1.5, 4000).astype(float)):
            self.assertAlmostEqual(FA.fast_auc(y, p), roc_auc_score(y, p), places=10)
            self.assertAlmostEqual(FA.fast_ap(y, p), average_precision_score(y, p), places=10)

    def test_bootstrap_ci(self):
        p = self.rng.random(3000)
        y = (self.rng.random(3000) < p * 0.4).astype(int)
        point = roc_auc_score(y, p)
        lo, hi = FA.bootstrap_ci(y, p, FA.fast_auc, 100, np.random.default_rng(0))
        self.assertLessEqual(lo, hi)
        self.assertTrue(lo <= point <= hi)
        self.assertEqual((lo, hi), FA.bootstrap_ci(y, p, FA.fast_auc, 100, np.random.default_rng(0)))

    def test_calibration_bins(self):
        p = self.rng.uniform(0, 0.5, 5000)
        y = (self.rng.random(5000) < p).astype(int)
        bins = FA.calibration_bins(y, p)
        self.assertEqual(len(bins["pred"]), 10)
        self.assertEqual(bins["pred"], sorted(bins["pred"]))


class ByBoroughTests(unittest.TestCase):
    SIZES = {"BROOKLYN": 8000, "QUEENS": 6000, "MANHATTAN": 5000, "BRONX": 4000, "STATEN ISLAND": 3000}

    def test_one_row_per_problem_borough_model(self):
        test, preds = synthetic(self.SIZES)
        table = FA.evaluate_by_group(test, preds, n_boot=20)
        self.assertEqual(len(table), 2 * (5 + 1) * 3)
        self.assertEqual(set(table["borough"]), set(FA.BOROUGHS.values()) | {FA.CITYWIDE})
        self.assertEqual(set(table["model"]), {"gbm", "logit", "baseline"})
        self.assertFalse(table.duplicated(["problem", "borough", "model"]).any())

    def test_honest_boroughs_do_not_differ(self):
        test, preds = synthetic(self.SIZES)
        table = FA.evaluate_by_group(test, preds, n_boot=100)
        gbm = table[(table["model"] == "gbm") & (table["borough"] != FA.CITYWIDE)]
        self.assertFalse(gbm["calibration_differs"].any())

    def test_miscalibrated_borough_differs(self):
        test, preds = synthetic(self.SIZES, scale={"BRONX": 2.0})
        table = FA.evaluate_by_group(test, preds, n_boot=100)
        bronx = table[(table["model"] == "gbm") & (table["borough"] == "Bronx")]
        self.assertTrue(bronx["calibration_differs"].all())
        self.assertTrue(bronx["differs_from_city"].all())
        self.assertTrue((bronx["calibration_ratio"] > 1.5).all())
        text = FA.findings(table)[0]["text"]
        self.assertIn("Calibration differs most from citywide in Bronx: the model overestimates risk", text)
        self.assertIn("further from 1.0 than", text)

    def test_small_borough_is_kept_but_unreliable(self):
        test, preds = synthetic({**self.SIZES, "STATEN ISLAND": 60})
        table = FA.evaluate_by_group(test, preds, n_boot=20)
        si = table[table["borough"] == "Staten Island"]
        self.assertEqual(len(si), 2 * 3)
        self.assertFalse(si["reliable"].any())
        self.assertTrue(si["auc"].isna().all())
        self.assertFalse(si["differs_from_city"].any())
        self.assertIn("Too few cases to judge in Staten Island", FA.findings(table)[0]["text"])

    def test_gain_over_baseline(self):
        test, preds = synthetic(self.SIZES)
        table = FA.evaluate_by_group(test, preds, n_boot=20).set_index(["problem", "borough", "model"])
        key = ("pests", "Queens")
        self.assertAlmostEqual(table.loc[key + ("gbm",), "gain_over_baseline"],
                               table.loc[key + ("gbm",), "auc"] - table.loc[key + ("baseline",), "auc"])
        self.assertTrue(np.isnan(table.loc[key + ("baseline",), "gain_over_baseline"]))


if __name__ == "__main__":
    unittest.main()
