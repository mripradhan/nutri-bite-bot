"""Unit tests for the Revision 4 model-comparison statistics (no MIMIC data needed)."""
import os
import sys

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "clinical-models"))
from model_comparison_stats import (corrected_resampled_ttest, delong_paired, holm,  # noqa: E402
                                    paired_cluster_bootstrap)


def test_holm_matches_hand_computation():
    # sorted 0.01, 0.03, 0.04 -> 3*0.01, max(0.03, 2*0.03), max(0.06, 1*0.04)
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    adj = holm([0.5, np.nan, 0.01])
    assert np.isnan(adj[1]) and adj[2] == pytest.approx(0.02) and adj[0] == pytest.approx(0.5)


def test_nadeau_bengio_matches_formula_and_is_wider_than_plain_t():
    d = np.array([0.010, 0.020, 0.000, 0.015, 0.005, 0.012, 0.008, 0.018, 0.002])
    r = corrected_resampled_ttest(d, n_train=200.0, n_test=100.0)
    se = np.sqrt((1 / 9 + 0.5) * d.var(ddof=1))
    assert r["t"] == pytest.approx(d.mean() / se)
    plain_se = d.std(ddof=1) / np.sqrt(9)
    assert (r["ci95"][1] - r["ci95"][0]) > 2 * 2.306 * plain_se * 0.999  # corrected CI is wider
    assert r["df"] == 8


def test_delong_auc_matches_sklearn_and_null_is_one():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    a = y + rng.normal(0, 1.0, 400)
    b = y + rng.normal(0, 0.5, 400)
    r = delong_paired(y, a, b)
    assert r["auc_a"] == pytest.approx(roc_auc_score(y, a))
    assert r["auc_b"] == pytest.approx(roc_auc_score(y, b))
    assert r["diff"] > 0 and r["p"] < 0.001 and r["ci95"][0] > 0
    same = delong_paired(y, a, a)
    assert same["diff"] == 0 and same["p"] == pytest.approx(1.0)


def test_delong_handles_ties():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    a = np.array([0.1, 0.4, 0.4, 0.8, 0.4, 0.9, 0.2, 0.4])
    b = np.array([0.2, 0.3, 0.6, 0.7, 0.3, 0.6, 0.1, 0.5])
    r = delong_paired(y, a, b)
    assert r["auc_a"] == pytest.approx(roc_auc_score(y, a))
    assert r["auc_b"] == pytest.approx(roc_auc_score(y, b))


def test_paired_bootstrap_point_estimates_and_null():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 600)
    groups = rng.integers(0, 200, 600)
    a = np.where(rng.random(600) < 0.6, y, rng.integers(0, 3, 600))
    b = np.where(rng.random(600) < 0.8, y, rng.integers(0, 3, 600))
    r = paired_cluster_bootstrap(y, a, b, groups, n_boot=300, seed=0)
    assert r["f1_macro"]["a"] == pytest.approx(f1_score(y, a, average="macro"))
    assert r["balanced_accuracy"]["b"] == pytest.approx(balanced_accuracy_score(y, b))
    assert r["f1_macro"]["ci95"][0] > 0 and r["f1_macro"]["p"] < 0.05
    same = paired_cluster_bootstrap(y, a, a, groups, n_boot=100, seed=0)
    assert same["f1_macro"]["diff"] == 0 and same["f1_macro"]["p"] == 1.0
