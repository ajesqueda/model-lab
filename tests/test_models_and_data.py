import numpy as np
import pytest

from model_lab.data import DataError, clean, noise_estimate, parse_csv, sample, summary
from model_lab.models import ModelError, fit, term_names, validate

rng = np.random.default_rng(0)


# --- data -------------------------------------------------------------------------------

def test_samples_have_the_requested_size_and_known_truth():
    s = sample("wave", n=80, noise=0.3, seed=2)
    assert len(s["x"]) == len(s["y"]) == 80
    assert s["truth"] == {"kind": "wave", "noise": 0.3}
    assert sample("wave", 80, 0.3, 2) == s  # same seed, same data


@pytest.mark.parametrize("kw", [{"kind": "spiral"}, {"n": 5}, {"noise": -1}])
def test_bad_sample_requests(kw):
    with pytest.raises(DataError):
        sample(**({"kind": "line"} | kw))


def test_csv_keeps_numeric_columns_and_blank_cells():
    text = "a,b,label\n1,2,x\n2,,y\n3,6,z\n"
    out = parse_csv(text)
    assert out["columns"] == ["a", "b"] and out["rows"] == 3
    assert out["data"]["b"] == [2.0, None, 6.0]


def test_csv_with_semicolons_and_tabs():
    assert parse_csv("a;b\n1;2\n3;4\n")["columns"] == ["a", "b"]
    assert parse_csv("a\tb\n1\t2\n3\t4\n")["columns"] == ["a", "b"]


@pytest.mark.parametrize("text, message", [
    ("only_header\n", "header row and at least one"),
    ("a,name\n1,x\n2,y\n", "two numeric columns"),
    ("x" * 2_000_001, "larger than"),
])
def test_csv_errors(text, message):
    with pytest.raises(DataError, match=message):
        parse_csv(text)


def test_clean_drops_incomplete_rows_and_needs_enough_left():
    x = list(range(25)) + [None]
    y = list(range(25)) + [1.0]
    xs, ys, dropped = clean(x, y)
    assert len(xs) == 25 and dropped == 1
    with pytest.raises(DataError, match="at least 20"):
        clean(list(range(10)), list(range(10)))
    with pytest.raises(DataError, match="same value"):
        clean([3.0] * 30, list(range(30)))


def test_noise_estimate_needs_no_model():
    x = rng.uniform(0, 10, 4000)
    y = np.sin(x) * 3 + rng.normal(0, 0.7, 4000)
    assert noise_estimate(x, y) == pytest.approx(0.49, rel=0.08)


def test_summary():
    s = summary(list(range(30)), [2 * v for v in range(30)])
    assert s["n"] == 30 and s["correlation"] == pytest.approx(1.0)
    assert s["y"]["mean"] == pytest.approx(29.0)


# --- models -----------------------------------------------------------------------------

def test_polynomial_recovers_an_exact_curve():
    x = np.linspace(-2, 3, 30)
    y = 1 - 2 * x + 0.5 * x**2
    m = fit({"kind": "polynomial", "degree": 2}, x, y)
    assert np.allclose(m.coef, [1, -2, 0.5])
    assert term_names(2) == ["intercept", "x", "x^2"]


def test_linear_is_degree_one():
    x, y = rng.normal(size=40), rng.normal(size=40)
    a = fit({"kind": "linear"}, x, y).predict(x)
    b = fit({"kind": "polynomial", "degree": 1}, x, y).predict(x)
    assert np.allclose(a, b)


def test_ridge_between_the_polynomial_and_the_mean():
    x = rng.uniform(-2, 2, 60)
    y = x**3 + rng.normal(0, 0.3, 60)
    poly = fit({"kind": "polynomial", "degree": 5}, x, y).predict(x)
    assert np.allclose(fit({"kind": "ridge", "degree": 5, "lam": 0}, x, y).predict(x), poly,
                       atol=1e-6)
    flat = fit({"kind": "ridge", "degree": 5, "lam": 1e6}, x, y).predict(x)
    assert np.allclose(flat, y.mean(), atol=0.05)


def test_knn_extremes():
    x = rng.uniform(0, 1, 30)
    y = rng.normal(size=30)
    assert np.allclose(fit({"kind": "knn", "k": 1}, x, y).predict(x), y)  # memorizes
    assert np.allclose(fit({"kind": "knn", "k": 30}, x, y).predict(x), y.mean())


def test_mean_model():
    assert np.allclose(fit({"kind": "mean"}, [1, 2, 3], [2, 4, 9]).predict([0, 10]), 5)


@pytest.mark.parametrize("spec", [{"kind": "polynomial", "degree": 13},
                                  {"kind": "ridge", "degree": 0},
                                  {"kind": "ridge", "lam": -1},
                                  {"kind": "knn", "k": 0},
                                  {"kind": "knn", "k": 99},
                                  {"kind": "forest"}])
def test_bad_model_choices(spec):
    with pytest.raises(ModelError):
        validate(spec, n_train=50)
