"""Pure-stdlib / numpy statistics with explicit denominators and paired tests."""
from __future__ import annotations

import math
from typing import Iterable, Sequence
import numpy as np


def percentiles(xs: Sequence[float], qs: Iterable[float] = (50, 95)) -> dict[str, float]:
    arr = np.asarray([float(x) for x in xs], dtype=float)
    if arr.size == 0:
        return {f"p{q}": 0.0 for q in qs}
    return {f"p{int(q)}": float(np.percentile(arr, q)) for q in qs}


def mean_std(xs: Sequence[float]) -> dict[str, float]:
    arr = np.asarray([float(x) for x in xs], dtype=float)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "n": 0}
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0, "n": int(arr.size)}


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> dict[str, float | int]:
    """Two-sided exact McNemar test on paired binary outcomes a vs b."""
    if len(a) != len(b):
        raise ValueError("Paired arrays must have identical length")
    b01 = sum(1 for x, y in zip(a, b) if not x and y)  # b succeeds, a fails
    c10 = sum(1 for x, y in zip(a, b) if x and not y)  # a succeeds, b fails
    n = b01 + c10
    if n == 0:
        p = 1.0
    else:
        tail = sum(math.comb(n, k) for k in range(0, min(b01, c10) + 1)) / (2 ** n)
        p = min(1.0, 2.0 * tail)
    return {"b_only": b01, "a_only": c10, "discordant": n, "p_exact": p}


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for i in range(n_boot):
        means[i] = arr[rng.integers(0, arr.size, size=arr.size)].mean()
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    aa, bb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if aa.size != bb.size or aa.size == 0:
        return {"diff_mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    n = aa.size
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = (aa[idx] - bb[idx]).mean()
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"diff_mean": float((aa - bb).mean()), "ci_lo": float(lo), "ci_hi": float(hi)}
