"""Template: plug your subnet's scoring rule into yuma-lab.

`score` receives one validator's measurements of every miner this epoch
(higher = better) and returns non-negative weights. Replace the body with the
logic your validator really uses, then run:

    python -m yumalab audit --score-fn examples.my_subnet:score
"""
import numpy as np


def score(measurements: np.ndarray) -> np.ndarray:
    # example: square the gap above the median, and give tied scores to one UID only
    m = np.asarray(measurements, dtype=float)
    w = np.clip(m - np.median(m), 0.0, None) ** 2
    _, first = np.unique(np.round(m, 9), return_index=True)
    keep = np.zeros_like(w)
    keep[first] = w[first]
    return keep
