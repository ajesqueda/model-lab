"""The generic models: a mean baseline, polynomials (linear is degree 1), ridge and k-NN.

Each one is fit on x and y arrays and predicts for new x. Polynomials are fit by least
squares on the columns 1, x, x², …, so their coefficients mean what they say, and the
same design matrix gives the coefficient covariance σ²(XᵀX)⁻¹ in evaluate.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MAX_DEGREE = 12


class ModelError(ValueError):
    pass


def design(x: np.ndarray, degree: int) -> np.ndarray:
    """Columns 1, x, x², …, x^degree (the 1 is the intercept)."""
    return np.vander(np.asarray(x, float), degree + 1, increasing=True)


def term_names(degree: int) -> list[str]:
    return ["intercept"] + ["x" if d == 1 else f"x^{d}" for d in range(1, degree + 1)]


@dataclass
class Fitted:
    kind: str
    label: str
    params: dict
    coef: np.ndarray | None = None  # polynomial coefficients, lowest degree first
    x_train: np.ndarray = field(default_factory=lambda: np.empty(0))
    y_train: np.ndarray = field(default_factory=lambda: np.empty(0))
    _ridge: tuple | None = None

    def predict(self, x) -> np.ndarray:
        x = np.asarray(x, float)
        if self.kind == "mean":
            return np.full(len(x), self.params["value"])
        if self.kind in ("linear", "polynomial"):
            return design(x, len(self.coef) - 1) @ self.coef
        if self.kind == "ridge":
            mean, scale, beta, intercept, degree = self._ridge
            return ((design(x, degree)[:, 1:] - mean) / scale) @ beta + intercept
        if self.kind == "knn":
            k = self.params["k"]
            dist = np.abs(x[:, None] - self.x_train[None, :])
            nearest = np.argsort(dist, axis=1, kind="stable")[:, :k]
            return self.y_train[nearest].mean(axis=1)
        raise ModelError(f"unknown model {self.kind!r}")


def validate(spec: dict, n_train: int) -> dict:
    """Check a model choice from the page and fill in defaults."""
    kind = spec.get("kind")
    if kind == "mean":
        return {"kind": "mean"}
    if kind == "linear":
        return {"kind": "linear"}
    if kind == "polynomial":
        degree = int(spec.get("degree", 3))
        if not 0 <= degree <= MAX_DEGREE:
            raise ModelError(f"polynomial degree must be 0 to {MAX_DEGREE}")
        if degree + 1 > n_train:
            raise ModelError(f"degree {degree} needs more than {n_train} training rows")
        return {"kind": "polynomial", "degree": degree}
    if kind == "ridge":
        degree = int(spec.get("degree", 8))
        lam = float(spec.get("lam", 1.0))
        if not 1 <= degree <= MAX_DEGREE:
            raise ModelError(f"ridge degree must be 1 to {MAX_DEGREE}")
        if not 0 <= lam <= 1e6:
            raise ModelError("the ridge penalty must be between 0 and 1,000,000")
        return {"kind": "ridge", "degree": degree, "lam": lam}
    if kind == "knn":
        k = int(spec.get("k", 5))
        if not 1 <= k <= n_train:
            raise ModelError(f"k must be between 1 and the {n_train} training rows")
        return {"kind": "knn", "k": k}
    raise ModelError(f"unknown model {kind!r}")


def label(spec: dict) -> str:
    kind = spec["kind"]
    return {
        "mean": "Mean only (baseline)",
        "linear": "Linear",
        "polynomial": f"Polynomial, degree {spec.get('degree')}",
        "ridge": f"Ridge, degree {spec.get('degree')}, λ = {spec.get('lam', 0):g}",
        "knn": f"{spec.get('k')}-nearest neighbours",
    }[kind]


def fit(spec: dict, x, y) -> Fitted:
    x, y = np.asarray(x, float), np.asarray(y, float)
    spec = validate(spec, len(x))
    kind = spec["kind"]
    if kind == "mean":
        return Fitted("mean", label(spec), {"value": float(y.mean())})
    if kind in ("linear", "polynomial"):
        degree = 1 if kind == "linear" else spec["degree"]
        coef = np.linalg.lstsq(design(x, degree), y, rcond=None)[0]
        return Fitted(kind, label(spec), {"degree": degree}, coef=coef)
    if kind == "ridge":
        degree, lam = spec["degree"], spec["lam"]
        raw = design(x, degree)[:, 1:]
        mean, scale = raw.mean(axis=0), raw.std(axis=0)
        scale[scale == 0] = 1.0
        z = (raw - mean) / scale
        beta = np.linalg.solve(z.T @ z + lam * np.eye(degree), z.T @ (y - y.mean()))
        return Fitted("ridge", label(spec), spec, _ridge=(mean, scale, beta, y.mean(), degree))
    return Fitted("knn", label(spec), spec, x_train=x, y_train=y)
