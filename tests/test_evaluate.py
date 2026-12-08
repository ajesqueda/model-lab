"""The statistics behind the results, checked against simulation."""

import numpy as np
import pytest

from model_lab.data import SAMPLES, sample
from model_lab.evaluate import (
    analyze,
    coefficient_table,
    degree_sweep,
    diagnose,
    mse,
    retrain_many,
    split,
)
from model_lab.models import design, fit


def data(kind="curve", n=150, noise=0.5, seed=3):
    s = sample(kind, n, noise, seed)
    return np.array(s["x"]), np.array(s["y"]), s["truth"]


def test_split_is_60_20_20_disjoint_and_repeatable():
    tr, va, te = split(100, seed=1)
    assert (len(tr), len(va), len(te)) == (60, 20, 20)
    assert len(set(tr) | set(va) | set(te)) == 100
    assert all(np.array_equal(a, b) for a, b in zip(split(100, 1), (tr, va, te), strict=True))
    assert not np.array_equal(split(100, 2)[0], tr)


def test_winner_has_the_lowest_validation_loss_and_only_it_gets_a_test_loss():
    x, y, truth = data()
    specs = [{"kind": "mean"}, {"kind": "linear"}, {"kind": "polynomial", "degree": 2},
             {"kind": "knn", "k": 3}]
    r = analyze(x, y, specs, seed=0, truth=truth)
    vals = [row["val"] for row in r["results"]]
    assert r["winner"] == int(np.argmin(vals))
    assert [row["test"] is not None for row in r["results"]] == [
        i == r["winner"] for i in range(len(specs))]


def test_the_test_rows_never_influence_the_choice():
    x, y, truth = data()
    specs = [{"kind": "linear"}, {"kind": "polynomial", "degree": 2},
             {"kind": "polynomial", "degree": 9}]
    _, _, te = split(len(x), 0)
    poisoned = y.copy()
    poisoned[te] += 1000  # wreck the test rows
    a, b = analyze(x, y, specs, seed=0), analyze(x, poisoned, specs, seed=0)
    assert a["winner"] == b["winner"]
    for ra, rb in zip(a["results"], b["results"], strict=True):
        assert ra["train"] == rb["train"] and ra["val"] == rb["val"]
    assert a["sweep"] == b["sweep"]


def test_training_loss_always_favours_the_most_flexible_degree():
    """Polynomials are nested, so training loss can only fall as the degree grows."""
    x, y, _ = data(n=200)
    tr, va, _ = split(len(x), 0)
    s = degree_sweep(x, y, tr, va)
    assert all(b <= a + 1e-9 for a, b in zip(s["train"], s["train"][1:], strict=False))
    assert s["chosen_by_training"] == max(s["degrees"])
    # validation drops sharply until degree 2 (the truth is a quadratic), then is flat:
    # which degree past 2 "wins" by a hair is luck with 40 validation rows
    val = np.array(s["val"])
    assert val[0] > 10 * val.min() and val[1] > 5 * val.min()
    assert val[2] <= 1.1 * val.min()


@pytest.mark.parametrize("train, val, floor, verdict", [
    (4.0, 4.2, 0.25, "bias"),          # close together, both far above the noise
    (0.10, 0.60, 0.25, "variance"),    # validation much worse than training
    (0.18, 0.28, 0.25, "variance"),    # gap first: validation 1.5x training
    (0.24, 0.27, 0.25, "near"),        # at the noise floor
    (0.30, 0.35, 0.25, "a reasonable"),
])
def test_diagnosis_rules(train, val, floor, verdict):
    assert diagnose(train, val, floor)["verdict"].startswith(verdict)


@pytest.mark.parametrize("spec", [{"kind": "linear"}, {"kind": "polynomial", "degree": 2},
                                  {"kind": "polynomial", "degree": 9}])
def test_bias2_plus_variance_plus_noise_matches_the_simulated_error(spec):
    """The course's identity: E[(y − ŷ)²] = bias² + variance + σ², by Monte Carlo."""
    kind, noise, n = "curve", 0.5, 90
    f = SAMPLES[kind]
    grid = np.linspace(f.low, f.high, 60)
    parts = retrain_many(spec, np.zeros(n), np.zeros(n), grid, seed=11, runs=400,
                         truth={"kind": kind, "noise": noise})
    # independent simulation: fresh training set, fresh noisy y at the grid points
    rng = np.random.default_rng(99)
    errs = []
    for _ in range(400):
        xs = rng.uniform(f.low, f.high, n)
        m = fit(spec, xs, f.truth(xs) + rng.normal(0, noise, n))
        y_new = f.truth(grid) + rng.normal(0, noise, len(grid))
        errs.append(np.mean((y_new - m.predict(grid)) ** 2))
    predicted = parts["bias2"] + parts["variance"] + noise**2
    assert predicted == pytest.approx(np.mean(errs), rel=0.08)


def test_a_too_simple_model_is_mostly_bias_a_too_flexible_one_mostly_variance():
    truth = {"kind": "curve", "noise": 0.5}
    grid = np.linspace(-3, 4, 60)
    simple = retrain_many({"kind": "linear"}, np.zeros(40), np.zeros(40), grid, 1,
                          runs=150, truth=truth)
    wiggly = retrain_many({"kind": "polynomial", "degree": 12}, np.zeros(40), np.zeros(40),
                          grid, 1, runs=150, truth=truth)
    assert simple["bias2"] > 10 * simple["variance"]
    assert wiggly["variance"] > 10 * wiggly["bias2"]


def test_coefficient_covariance_matches_many_refits():
    """σ²(XᵀX)⁻¹ against the spread of 2,000 refits on fixed x's (the note's check)."""
    rng = np.random.default_rng(5)
    x = rng.uniform(0, 10, 40)
    X = design(x, 1)
    beta, sigma = np.array([2.0, 1.5]), 1.3
    coefs = np.array([np.linalg.lstsq(X, X @ beta + rng.normal(0, sigma, 40), rcond=None)[0]
                      for _ in range(2000)])
    theory = sigma**2 * np.linalg.inv(X.T @ X)
    assert np.allclose(np.cov(coefs.T), theory, rtol=0.12, atol=1e-4)
    # the table estimates σ² from residuals, and labels row 0 as the intercept
    m = fit({"kind": "linear"}, x, X @ beta + rng.normal(0, sigma, 40))
    t = coefficient_table(m, x, X @ beta + rng.normal(0, sigma, 40))
    assert t["names"] == ["intercept", "x"]
    assert t["sigma2"] == pytest.approx(sigma**2, rel=0.5)


def test_prediction_uncertainty_is_smallest_near_the_mean_and_grows_outside():
    x, y, truth = data(kind="line", n=120)
    r = analyze(x, y, [{"kind": "linear"}], seed=0, truth=truth)
    grid, band = np.array(r["insight"]["grid"]), np.array(r["insight"]["band"])
    tr, _, _ = split(len(x), 0)
    lowest = grid[np.argmin(band)]
    assert abs(lowest - x[tr].mean()) < 0.1 * np.ptp(x)
    lo, hi = r["insight"]["train_range"]
    inside = band[(grid >= lo) & (grid <= hi)].max()
    assert band[0] > inside and band[-1] > inside


def test_nearly_duplicate_columns_are_flagged():
    x, y, truth = data(kind="line", n=200)
    r = analyze(x, y, [{"kind": "polynomial", "degree": 12}], seed=0, truth=truth)
    assert r["insight"]["coefficients"]["warning"]
    r1 = analyze(x, y, [{"kind": "linear"}], seed=0, truth=truth)
    assert r1["insight"]["coefficients"]["warning"] is None


def test_real_data_reports_variance_but_not_bias():
    x, y, _ = data()
    r = analyze(x, y, [{"kind": "polynomial", "degree": 3}], seed=0, truth=None)
    boot = r["insight"]["bootstrap"]
    assert boot["variance"] > 0 and boot["bias2"] is None
    assert "decomposition" not in r["insight"]
    assert "estimated" in r["noise_floor_source"]


def test_mse():
    assert mse([1, 2, 3], [1, 2, 5]) == pytest.approx(4 / 3)
