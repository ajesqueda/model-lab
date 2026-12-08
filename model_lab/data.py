"""Getting data in: built-in samples, CSV text, cleaning, and a summary.

Everything works on one input column x and one target column y, so every result can
be drawn as a scatter plot with the fitted curve on top.
"""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

MIN_ROWS = 20  # a 60/20/20 split still leaves 4 rows each for validation and test
MAX_ROWS = 50_000
MAX_CSV_BYTES = 2_000_000


class DataError(ValueError):
    """The data can't be used; the message says why, in plain words."""


@dataclass(frozen=True)
class Sample:
    title: str
    low: float
    high: float
    truth: Callable[[np.ndarray], np.ndarray]


SAMPLES: dict[str, Sample] = {
    "line": Sample("A noisy straight line", 0.0, 10.0, lambda x: 1.5 * x + 2.0),
    "curve": Sample("A noisy curve (quadratic)", -3.0, 4.0, lambda x: 0.5 * x**2 - 2.0 * x + 1.0),
    "wave": Sample("A noisy wave (sine plus trend)", 0.0, 2 * math.pi,
                   lambda x: np.sin(1.5 * x) + 0.3 * x),
}


def sample(kind: str, n: int = 120, noise: float = 0.5, seed: int = 7) -> dict:
    """n points with y = f(x) + Normal(0, noise²) for a known f."""
    if kind not in SAMPLES:
        raise DataError(f"unknown sample {kind!r}; choose one of {sorted(SAMPLES)}")
    if not MIN_ROWS <= n <= 5000:
        raise DataError(f"choose between {MIN_ROWS} and 5000 points")
    if not 0 <= noise <= 100:
        raise DataError("noise must be between 0 and 100")
    spec = SAMPLES[kind]
    rng = np.random.default_rng(seed)
    x = rng.uniform(spec.low, spec.high, size=n)
    y = spec.truth(x) + rng.normal(0.0, noise, size=n)
    return {"x": x.tolist(), "y": y.tolist(), "x_name": "x", "y_name": "y",
            "title": spec.title, "truth": {"kind": kind, "noise": noise}}


def parse_csv(text: str) -> dict:
    """The numeric columns of a CSV with a header row.

    A column counts as numeric when every non-empty cell parses as a number. Empty
    cells become missing values, dropped later only for the two columns chosen.
    """
    if len(text.encode("utf-8")) > MAX_CSV_BYTES:
        raise DataError(f"the CSV is larger than {MAX_CSV_BYTES // 1_000_000} MB")
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.reader(io.StringIO(text), dialect))
    rows = [r for r in rows if any(cell.strip() for cell in r)]
    if len(rows) < 2:
        raise DataError("the CSV needs a header row and at least one row of data")
    header, body = [h.strip() or f"column {i + 1}" for i, h in enumerate(rows[0])], rows[1:]
    if len(body) > MAX_ROWS:
        raise DataError(f"the CSV has more than {MAX_ROWS:,} rows")
    columns: dict[str, list[float | None]] = {}
    for i, name in enumerate(header):
        values: list[float | None] = []
        for row in body:
            cell = row[i].strip() if i < len(row) else ""
            if cell == "":
                values.append(None)
                continue
            try:
                number = float(cell)
            except ValueError:
                break
            values.append(number if math.isfinite(number) else None)
        else:
            if any(v is not None for v in values):
                columns[name] = values
    if len(columns) < 2:
        raise DataError("the CSV needs at least two numeric columns (one for x, one for y)")
    return {"columns": list(columns), "data": columns, "rows": len(body)}


def clean(x, y) -> tuple[np.ndarray, np.ndarray, int]:
    """Drop rows where x or y is missing; return x, y and how many rows were dropped."""
    x = np.array([np.nan if v is None else v for v in x], dtype=float)
    y = np.array([np.nan if v is None else v for v in y], dtype=float)
    if x.shape != y.shape:
        raise DataError("x and y must have the same number of rows")
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if len(x) < MIN_ROWS:
        raise DataError(f"at least {MIN_ROWS} complete rows are needed; found {len(x)}")
    if len(x) > MAX_ROWS:
        raise DataError(f"at most {MAX_ROWS:,} rows")
    if np.ptp(x) == 0:
        raise DataError("x has the same value in every row, so nothing can be learned from it")
    return x, y, int((~keep).sum())


def noise_estimate(x: np.ndarray, y: np.ndarray) -> float:
    """An estimate of the noise variance σ² that needs no model (Rice's estimator).

    Sort by x; neighbours then sit on almost the same point of the true curve, so the
    difference of their y's is mostly noise: Var(y₂ − y₁) ≈ 2σ².
    """
    order = np.argsort(x, kind="stable")
    d = np.diff(y[order])
    return float(np.sum(d**2) / (2 * len(d)))


def summary(x, y) -> dict:
    x, y, dropped = clean(x, y)

    def describe(v: np.ndarray) -> dict:
        return {"mean": float(v.mean()), "median": float(np.median(v)), "std": float(v.std()),
                "min": float(v.min()), "max": float(v.max())}

    r = float(np.corrcoef(x, y)[0, 1]) if np.std(y) > 0 else 0.0
    return {"n": len(x), "dropped": dropped, "x": describe(x), "y": describe(y),
            "correlation": r, "noise_variance_estimate": noise_estimate(x, y)}
