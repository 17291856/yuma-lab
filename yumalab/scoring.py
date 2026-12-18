"""Example scoring functions: measured miner quality -> one validator's weights.

A subnet's own scoring function has the same shape: it takes a vector of
per-miner measurements (higher is better) and returns non-negative weights.
yuma-lab normalises the result, so the scale does not matter.
"""
from __future__ import annotations

import numpy as np


def linear(m: np.ndarray) -> np.ndarray:
    """Weight proportional to the measurement (clipped at 0)."""
    return np.clip(m, 0.0, None)


def shifted_linear(m: np.ndarray) -> np.ndarray:
    """Weight proportional to how far a miner is above the worst miner."""
    return m - m.min()


def softmax(m: np.ndarray, temperature: float = 0.1) -> np.ndarray:
    z = (m - m.max()) / max(temperature, 1e-9)
    return np.exp(z)


def top_k(m: np.ndarray, k: int = 3) -> np.ndarray:
    """Equal weight to the k best measurements, zero elsewhere."""
    w = np.zeros_like(m, dtype=float)
    w[np.argsort(-m, kind="stable")[:k]] = 1.0
    return w


def winner_take_all(m: np.ndarray) -> np.ndarray:
    return top_k(m, 1)


def rank_power(m: np.ndarray, power: float = 2.0) -> np.ndarray:
    """Weight by rank (worst = 0) raised to a power; ignores the scale of m."""
    r = np.argsort(np.argsort(m, kind="stable"), kind="stable").astype(float)
    return r ** power


def dedup_linear(m: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Linear, but identical measurements share one weight (a simple anti-copy rule).

    Real subnets detect copies by comparing outputs, not scores; this stands in
    for that check inside the simulator, where copied outputs have exactly the
    copied miner's measurement.
    """
    w = np.clip(m, 0.0, None).astype(float)
    out = np.zeros_like(w)
    seen: dict[float, list[int]] = {}
    for j, v in enumerate(np.round(m / max(tol, 1e-12)) * tol):
        seen.setdefault(float(v), []).append(j)
    for idx in seen.values():
        out[idx[0]] = w[idx[0]]  # first UID keeps it, later copies get nothing
    return out


BUILTIN = {
    "linear": linear,
    "shifted_linear": shifted_linear,
    "softmax": softmax,
    "top_k": top_k,
    "winner_take_all": winner_take_all,
    "rank_power": rank_power,
    "dedup_linear": dedup_linear,
}
