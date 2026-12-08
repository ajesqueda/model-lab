"""Train / validation / test, model selection, and the insight for one chosen model.

The rules from the course, enforced in code:
- every model is fit on the training rows only;
- the winner is the lowest VALIDATION loss (training loss always favours the most
  flexible model);
- the test loss is computed for the winner only, once, and never used to choose.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from .data import SAMPLES, noise_estimate
from .models import MAX_DEGREE, Fitted, design, fit, term_names

SPLIT = (0.6, 0.2, 0.2)
GRID_POINTS = 200
BOOTSTRAP_RUNS = 200


def mse(y, yhat) -> float:
    return float(np.mean((np.asarray(y, float) - np.asarray(yhat, float)) ** 2))


def split(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shuffle the row numbers and cut them 60 / 20 / 20."""
    order = np.random.default_rng(seed).permutation(n)
    a, b = round(n * SPLIT[0]), round(n * (SPLIT[0] + SPLIT[1]))
    return order[:a], order[a:b], order[b:]


def _finite(v: float | None) -> float | None:
    return v if v is not None and math.isfinite(v) else None


def diagnose(train: float, val: float, floor: float | None) -> dict:
    """Bias, variance, or done: the course's rules, with the thresholds written down.

    Checked in this order, because a big train/validation gap is the clearest signal:
    - variance: validation is well above training (more than 1.5×, and the gap is
      bigger than a quarter of the noise floor), even if validation looks small
    - near the floor: validation within 25% of the noise floor
    - bias: training and validation close together but both well above the floor
    """
    gap = val - train
    floor = floor if floor and floor > 0 else None
    if val > 1.5 * max(train, 1e-12) and (floor is None or gap > 0.25 * floor):
        verdict, advice = "variance (overfitting)", (
            "The model does much better on the rows it was fit to than on new ones. "
            "Get more data, choose a simpler model, or add regularization (ridge).")
    elif floor is not None and val <= 1.25 * floor:
        verdict, advice = "near the noise floor", (
            "Validation loss is about as low as the noise allows. A more complex model "
            "won't help; only better inputs (new features, more precise measurements) can.")
    elif floor is None or val > 1.5 * floor:
        verdict, advice = "bias (underfitting)", (
            "Training and validation losses are close, but both are high. The model "
            "is too simple for the pattern: try a more flexible model or better features.")
    else:
        verdict, advice = "a reasonable fit", (
            "Training and validation agree and sit near the noise level.")
    return {"verdict": verdict, "advice": advice, "gap": gap}


def degree_sweep(x, y, tr, va, max_degree: int = MAX_DEGREE) -> dict:
    """Training and validation loss for polynomials of degree 0, 1, 2, …"""
    top = min(max_degree, len(tr) - 2)
    degrees, train, val = [], [], []
    for d in range(top + 1):
        m = fit({"kind": "polynomial", "degree": d}, x[tr], y[tr])
        degrees.append(d)
        train.append(mse(y[tr], m.predict(x[tr])))
        val.append(mse(y[va], m.predict(x[va])))
    pick_val = int(np.argmin(val))
    pick_train = int(np.argmin(train))
    return {"degrees": degrees, "train": train, "val": val,
            "chosen_by_validation": degrees[pick_val], "chosen_by_training": degrees[pick_train]}


def coefficient_table(m: Fitted, x_tr: np.ndarray, y_tr: np.ndarray) -> dict | None:
    """σ̂²(XᵀX)⁻¹ for a least-squares polynomial: standard errors and the covariance.

    σ̂² = RSS / (n − p) on the training rows. Row/column i of the covariance belongs to
    coefficient i (intercept first), and off-diagonal entries are covariances.
    """
    if m.kind not in ("linear", "polynomial"):
        return None
    X = design(x_tr, len(m.coef) - 1)
    n, p = X.shape
    if n <= p:
        return None
    resid = y_tr - X @ m.coef
    sigma2 = float(resid @ resid / (n - p))
    xtx_inv = np.linalg.pinv(X.T @ X)
    cov = sigma2 * xtx_inv
    names = term_names(p - 1)
    return {
        "sigma2": sigma2,
        "names": names,
        "coef": m.coef.tolist(),
        "se": np.sqrt(np.clip(np.diag(cov), 0, None)).tolist(),
        "cov": cov.tolist(),
        "condition_number": float(np.linalg.cond(X)),
        "_cov": cov,
    }


def prediction_band(m: Fitted, table: dict | None, grid: np.ndarray) -> list | None:
    """Standard error of the fitted curve at each new x₀: √(x₀ᵀ C x₀)."""
    if table is None:
        return None
    X0 = design(grid, len(m.coef) - 1)
    var = np.einsum("ij,jk,ik->i", X0, table["_cov"], X0)
    return np.sqrt(np.clip(var, 0, None)).tolist()


def retrain_many(spec: dict, x_tr, y_tr, grid, seed: int, runs: int = BOOTSTRAP_RUNS,
                 truth: dict | None = None) -> dict:
    """Train the same model many times and compare the fits: variance, and bias².

    - Generated sample (true curve and noise known): every run gets a FRESH training
      set drawn from the true curve, exactly the course's definition. The average fit's
      squared distance from the true curve is bias², the runs' spread is variance.
    - Your own data: fresh data doesn't exist, so each run resamples the training rows
      with replacement (the bootstrap). That estimates variance; bias needs the true
      curve, so it isn't reported (the train/validation pattern is the evidence).
    """
    rng = np.random.default_rng(seed + 1)
    known = truth is not None and truth.get("kind") in SAMPLES
    f = SAMPLES[truth["kind"]] if known else None
    preds = np.empty((runs, len(grid)))
    for r in range(runs):
        if known:
            xs = rng.uniform(f.low, f.high, size=len(x_tr))
            ys = f.truth(xs) + rng.normal(0.0, float(truth.get("noise", 0.0)), size=len(x_tr))
        else:
            idx = rng.integers(0, len(x_tr), size=len(x_tr))
            xs, ys = x_tr[idx], y_tr[idx]
        try:
            preds[r] = fit(spec, xs, ys).predict(grid)
        except (ValueError, np.linalg.LinAlgError):
            preds[r] = np.nan
    preds = preds[np.all(np.isfinite(preds), axis=1)]
    variance = float(preds.var(axis=0).mean()) if len(preds) > 1 else None
    bias2 = (float(np.mean((preds.mean(axis=0) - f.truth(grid)) ** 2))
             if known and len(preds) else None)
    return {"variance": variance, "bias2": bias2, "runs": len(preds),
            "method": "fresh samples from the true curve" if known
            else "bootstrap resamples of the training rows"}


def analyze(x, y, specs: list[dict], seed: int = 0, focus: int | None = None,
            truth: dict | None = None) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    tr, va, te = split(len(x), seed)
    f_true = None
    floor_source = "estimated from the data (no model needed)"
    floor = noise_estimate(x, y)
    if truth and truth.get("kind") in SAMPLES:
        f_true = SAMPLES[truth["kind"]].truth
        floor = float(truth.get("noise", 0.0)) ** 2
        floor_source = "known: this sample was generated with that noise"

    rows = []
    for i, spec in enumerate(specs):
        m = fit(spec, x[tr], y[tr])
        rows.append({"index": i, "label": m.label, "spec": spec,
                     "train": mse(y[tr], m.predict(x[tr])),
                     "val": mse(y[va], m.predict(x[va])), "test": None, "_model": m})
    winner = min(rows, key=lambda r: r["val"])
    winner["test"] = mse(y[te], winner["_model"].predict(x[te]))  # the one and only look

    chosen = rows[winner["index"] if focus is None else focus]
    m = chosen["_model"]
    span = x.max() - x.min()
    grid = np.linspace(x.min() - 0.25 * span, x.max() + 0.25 * span, GRID_POINTS)
    table = coefficient_table(m, x[tr], y[tr])
    band = prediction_band(m, table, grid)
    boot = retrain_many(chosen["spec"], x[tr], y[tr],
                        np.linspace(x[tr].min(), x[tr].max(), 60), seed, truth=truth)
    insight = {
        "label": chosen["label"],
        "diagnosis": diagnose(chosen["train"], chosen["val"], floor),
        "grid": grid.tolist(),
        "curve": m.predict(grid).tolist(),
        "band": band,
        "truth_curve": f_true(grid).tolist() if f_true else None,
        "train_range": [float(x[tr].min()), float(x[tr].max())],
        "bootstrap": boot,
    }
    if boot["bias2"] is not None and boot["variance"] is not None:
        insight["decomposition"] = {"bias2": boot["bias2"], "variance": boot["variance"],
                                    "noise": floor,
                                    "expected": boot["bias2"] + boot["variance"] + floor}
    if table:
        table = {k: v for k, v in table.items() if not k.startswith("_")}
        table["warning"] = (
            "The columns of this model (x, x², x³, …) are nearly duplicates of each other, "
            "so the coefficients are unstable even when the curve looks fine."
            if table["condition_number"] > 1e8 else None)
        insight["coefficients"] = table

    for r in rows:
        r.pop("_model")
    return {
        "split": {"train": len(tr), "validation": len(va), "test": len(te), "seed": seed},
        "noise_floor": floor, "noise_floor_source": floor_source,
        "results": rows, "winner": winner["index"], "focus": chosen["index"],
        "sweep": degree_sweep(x, y, tr, va),
        "insight": insight,
        "points": {"train": tr.tolist(), "validation": va.tolist(), "test": te.tolist()},
    }


def score_custom(predict: Callable[[np.ndarray], np.ndarray], x, y, seed: int,
                 specs: list[dict]) -> dict:
    """Score an uploaded model on the same split, next to the built-in models.

    An uploaded model was trained elsewhere, so its "training" loss here is just its
    loss on these rows. The test loss is shown only if it wins on validation.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    tr, va, te = split(len(x), seed)
    yhat = np.asarray(predict(x), float)
    if yhat.shape != x.shape or not np.all(np.isfinite(yhat)):
        raise ValueError("the model must return one finite number for every row")
    custom = {"train": mse(y[tr], yhat[tr]), "val": mse(y[va], yhat[va])}
    best_builtin = min(
        ((mse(y[va], fit(s, x[tr], y[tr]).predict(x[va])), s) for s in specs),
        key=lambda pair: pair[0],  # compare losses only (two specs can't be ordered)
    ) if specs else None
    wins = best_builtin is None or custom["val"] < best_builtin[0]
    custom["test"] = mse(y[te], yhat[te]) if wins else None
    custom["wins"] = wins
    custom["best_builtin_val"] = best_builtin[0] if best_builtin else None
    span = x.max() - x.min()
    grid = np.linspace(x.min() - 0.25 * span, x.max() + 0.25 * span, GRID_POINTS)
    custom["grid"] = grid.tolist()
    curve = np.asarray(predict(grid), float)
    custom["curve"] = [_finite(float(v)) for v in curve]
    return custom
