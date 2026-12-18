"""Reference Yuma Consensus epoch (YC2-style), written for readability.

This follows the published description of Yuma Consensus: stake-weighted
median consensus per miner, weight clipping, rank/incentive/trust, EMA bonds
and dividends. It is a model for testing designs, not a bit-exact copy of
subtensor's fixed-point code. Parameters that differ between chain versions
(kappa, bond EMA rate, bonds penalty, emission split) are all configurable.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-12


@dataclass(frozen=True)
class YumaParams:
    kappa: float = 0.5          # stake fraction that must agree for consensus
    bond_alpha: float = 0.1     # weight of the new bond in the EMA (1 - bonds_moving_average)
    bonds_penalty: float = 1.0  # 1.0: bonds built from clipped weights, 0.0: from raw weights
    miner_share: float = 0.41
    validator_share: float = 0.41
    owner_share: float = 0.18

    def __post_init__(self):
        if not 0.0 < self.kappa <= 1.0:
            raise ValueError("kappa must be in (0, 1]")
        if not 0.0 < self.bond_alpha <= 1.0:
            raise ValueError("bond_alpha must be in (0, 1]")
        if not 0.0 <= self.bonds_penalty <= 1.0:
            raise ValueError("bonds_penalty must be in [0, 1]")
        total = self.miner_share + self.validator_share + self.owner_share
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"emission shares must sum to 1, got {total}")


@dataclass
class EpochResult:
    weights: np.ndarray            # row-normalised weights used (validators x miners)
    consensus: np.ndarray          # per-miner consensus weight
    clipped: np.ndarray            # weights clipped at consensus
    rank: np.ndarray
    incentive: np.ndarray          # sums to 1 over miners (or all zero)
    trust: np.ndarray              # fraction of each miner's support that survived clipping
    validator_trust: np.ndarray    # fraction of each validator's weight that survived clipping
    bonds: np.ndarray              # column-normalised EMA bonds
    dividends: np.ndarray          # sums to 1 over validators (or all zero)
    miner_emission: np.ndarray     # share of the epoch's total emission
    validator_emission: np.ndarray
    owner_emission: float
    extra: dict = field(default_factory=dict)


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.clip(np.asarray(v, dtype=float), 0.0, None)
    s = v.sum()
    return v / s if s > EPS else np.zeros_like(v)


def normalize_rows(W: np.ndarray) -> np.ndarray:
    W = np.clip(np.asarray(W, dtype=float), 0.0, None)
    s = W.sum(axis=1, keepdims=True)
    out = np.zeros_like(W)
    np.divide(W, s, out=out, where=s > EPS)
    return out


def normalize_cols(M: np.ndarray) -> np.ndarray:
    s = M.sum(axis=0, keepdims=True)
    out = np.zeros_like(M)
    np.divide(M, s, out=out, where=s > EPS)
    return out


def consensus_weights(W: np.ndarray, S: np.ndarray, kappa: float) -> np.ndarray:
    """Largest c per column such that validators holding >= kappa of stake set W_ij >= c."""
    W = np.asarray(W, dtype=float)
    S = normalize(S)
    n_val, n_min = W.shape
    out = np.zeros(n_min)
    for j in range(n_min):
        order = np.argsort(-W[:, j], kind="stable")
        cum = np.cumsum(S[order])
        k = int(np.searchsorted(cum, kappa - 1e-12))
        if k < n_val:
            out[j] = W[order[k], j]
    return out


def epoch(W: np.ndarray, S: np.ndarray, B_prev: np.ndarray | None = None,
          params: YumaParams = YumaParams()) -> EpochResult:
    W = normalize_rows(W)
    S = normalize(S)
    n_val, n_min = W.shape
    if S.shape != (n_val,):
        raise ValueError(f"stake has shape {S.shape}, expected ({n_val},)")

    C = consensus_weights(W, S, params.kappa)
    Wc = np.minimum(W, C[None, :])

    rank = S @ Wc
    incentive = normalize(rank)
    support = S @ W
    trust = np.zeros(n_min)
    np.divide(rank, support, out=trust, where=support > EPS)
    vtrust = Wc.sum(axis=1)

    Wb = (1.0 - params.bonds_penalty) * W + params.bonds_penalty * Wc
    delta = normalize_cols(S[:, None] * Wb)
    if B_prev is None or B_prev.shape != delta.shape:
        bonds = delta
    else:
        bonds = normalize_cols(params.bond_alpha * delta + (1.0 - params.bond_alpha) * B_prev)

    dividends = normalize(bonds @ incentive)
    return EpochResult(
        weights=W, consensus=C, clipped=Wc, rank=rank, incentive=incentive,
        trust=trust, validator_trust=vtrust, bonds=bonds, dividends=dividends,
        miner_emission=incentive * params.miner_share,
        validator_emission=dividends * params.validator_share,
        owner_emission=params.owner_share,
    )
