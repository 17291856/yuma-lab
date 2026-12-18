"""Multi-epoch simulator: synthetic miners and validators running through Yuma.

Everything here is synthetic. Miners have a hidden "true quality" that drifts
over time; validators see noisy measurements of miner outputs and turn them
into weights with a scoring function. Adversarial strategies are modelled on
behaviours that subnet builders worry about: weight copying, cabals,
lazy uniform weights, output copying and sybil UIDs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from .yuma import EPS, YumaParams, epoch, normalize, normalize_rows

ScoreFn = Callable[[np.ndarray], np.ndarray]


# ----------------------------------------------------------------- miners
@dataclass
class MinerSpec:
    kind: str = "honest"      # honest | copy_outputs | stale_model | sybil
    source: int | None = None  # for copy_outputs: UID copied (None = current leader)
    lag: int = 1               # for stale_model: epochs behind the leader
    group: int | None = None   # for sybil: id shared by all UIDs of one operator
    label: str = ""


@dataclass
class ValidatorSpec:
    kind: str = "honest"       # honest | copier | cabal | lazy
    stake: float = 1.0
    noise: float = 0.05        # honest: measurement noise (std)
    lag: int = 1               # copier: epochs behind the published weights
    targets: Sequence[int] = ()  # cabal: miner UIDs it pushes
    label: str = ""


@dataclass
class World:
    n_epochs: int = 300
    burn_in: int = 50
    drift: float = 0.02        # per-epoch std of each honest miner's quality random walk
    shock_prob: float = 0.01   # chance per epoch that a miner's quality is redrawn
    q_low: float = 0.2
    q_high: float = 1.0
    seed: int = 0


@dataclass
class SimResult:
    miners: list[MinerSpec]
    validators: list[ValidatorSpec]
    miner_emission: np.ndarray       # summed over scored epochs
    validator_emission: np.ndarray
    mean_incentive: np.ndarray
    mean_quality: np.ndarray          # mean true quality of each UID's output
    mean_vtrust: np.ndarray
    scored_epochs: int
    history: dict = field(default_factory=dict)

    # ----- metrics
    def validator_yield(self) -> np.ndarray:
        """Emission per unit of stake, relative to the stake-weighted average (1.0 = fair)."""
        stake = normalize(np.array([v.stake for v in self.validators]))
        share = normalize(self.validator_emission)
        out = np.zeros_like(share)
        np.divide(share, stake, out=out, where=stake > EPS)
        return out

    def fidelity(self) -> float:
        """Spearman correlation between mean incentive and mean true quality, honest miners only."""
        idx = [j for j, m in enumerate(self.miners) if m.kind == "honest"]
        if len(idx) < 3:
            return float("nan")
        return spearman(self.mean_incentive[idx], self.mean_quality[idx])

    def share_of(self, uids: Sequence[int]) -> float:
        tot = self.miner_emission.sum()
        return float(self.miner_emission[list(uids)].sum() / tot) if tot > EPS else 0.0


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(float)
    rb = np.argsort(np.argsort(b, kind="stable"), kind="stable").astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > EPS else float("nan")


# --------------------------------------------------------------- simulate
def simulate(miners: list[MinerSpec], validators: list[ValidatorSpec], score_fn: ScoreFn,
             world: World = World(), params: YumaParams = YumaParams(),
             keep_history: bool = False) -> SimResult:
    # separate streams: quality paths stay identical when only the roster changes
    rng_q = np.random.default_rng([world.seed, 1])
    rng = np.random.default_rng([world.seed, 2])
    n_m, n_v = len(miners), len(validators)
    stake = np.array([v.stake for v in validators], dtype=float)

    # one hidden quality per "model": honest miners and each sybil group own a model
    model_of = np.full(n_m, -1)
    n_models = 0
    group_model: dict[int, int] = {}
    for j, m in enumerate(miners):
        if m.kind == "honest":
            model_of[j] = n_models
            n_models += 1
        elif m.kind == "sybil":
            g = m.group if m.group is not None else -1
            if g not in group_model:
                group_model[g] = n_models
                n_models += 1
            model_of[j] = group_model[g]
    if n_models == 0:
        raise ValueError("need at least one honest or sybil miner")
    q = rng_q.uniform(world.q_low, world.q_high, n_models)
    q_hist: list[np.ndarray] = []

    W_hist: list[np.ndarray] = []
    inc_hist: list[np.ndarray] = []
    B = None
    miner_em = np.zeros(n_m)
    val_em = np.zeros(n_v)
    inc_sum = np.zeros(n_m)
    qual_sum = np.zeros(n_m)
    vt_sum = np.zeros(n_v)
    scored = 0
    hist = {"incentive": [], "dividends": []} if keep_history else {}

    for t in range(world.n_epochs):
        # quality dynamics
        q = np.clip(q + world.drift * rng_q.standard_normal(n_models), 0.0, 1.0)
        shock = rng_q.random(n_models) < world.shock_prob
        q[shock] = rng_q.uniform(world.q_low, world.q_high, shock.sum())
        q_hist.append(q.copy())

        leader = int(np.argmax(inc_hist[-1])) if inc_hist else int(np.argmax([q[model_of[j]] if model_of[j] >= 0 else -1 for j in range(n_m)]))

        # what each UID serves this epoch: ("out", source_uid) identical output, or ("q", value) own output
        out_src = np.arange(n_m)
        out_q = np.zeros(n_m)
        for j, m in enumerate(miners):
            if m.kind in ("honest", "sybil"):
                out_q[j] = q[model_of[j]]
        for j, m in enumerate(miners):
            if m.kind == "copy_outputs":
                src = m.source if m.source is not None else leader
                if src == j or miners[src].kind not in ("honest", "sybil"):
                    src = int(np.argmax(np.where(model_of >= 0, out_q, -1)))
                out_src[j] = src
                out_q[j] = out_q[src]
            elif m.kind == "stale_model":
                lag = max(1, m.lag)
                if len(inc_hist) >= lag:
                    past_leader = int(np.argmax(inc_hist[-lag]))
                    past_q = q_hist[-lag - 1] if len(q_hist) > lag else q_hist[0]
                    mid = model_of[past_leader]
                    out_q[j] = past_q[mid] if mid >= 0 else 0.0
                else:
                    out_q[j] = world.q_low
        # sybils of one group serve identical outputs: point them at the group's first UID
        first_of_group: dict[int, int] = {}
        for j, m in enumerate(miners):
            if m.kind == "sybil":
                g = m.group if m.group is not None else -1
                if g in first_of_group:
                    out_src[j] = first_of_group[g]
                else:
                    first_of_group[g] = j

        # validators
        W = np.zeros((n_v, n_m))
        for i, v in enumerate(validators):
            if v.kind == "honest":
                noise = v.noise * rng.standard_normal(n_m)
                meas = out_q + noise[out_src]  # identical outputs get identical measurements
                W[i] = np.clip(score_fn(meas), 0.0, None)
            elif v.kind == "lazy":
                W[i] = 1.0
            elif v.kind == "cabal":
                W[i, list(v.targets)] = 1.0
            elif v.kind == "copier":
                lag = max(1, v.lag)
                if len(W_hist) >= lag:
                    others = [k for k in range(n_v) if validators[k].kind != "copier"]
                    past = normalize_rows(W_hist[-lag])
                    W[i] = stake[others] @ past[others] if others else past.mean(axis=0)
                else:
                    W[i] = 1.0
            else:
                raise ValueError(f"unknown validator kind {v.kind!r}")
            if W[i].sum() <= EPS:
                W[i] = 1.0

        res = epoch(W, stake, B, params)
        B = res.bonds
        W_hist.append(res.weights)
        inc_hist.append(res.incentive)
        if len(W_hist) > 64:
            W_hist.pop(0)
            inc_hist.pop(0)
        if len(q_hist) > 64:
            q_hist.pop(0)

        if t >= world.burn_in:
            scored += 1
            miner_em += res.miner_emission
            val_em += res.validator_emission
            inc_sum += res.incentive
            qual_sum += out_q
            vt_sum += res.validator_trust
            if keep_history:
                hist["incentive"].append(res.incentive)
                hist["dividends"].append(res.dividends)

    k = max(scored, 1)
    return SimResult(miners, validators, miner_em, val_em, inc_sum / k, qual_sum / k,
                     vt_sum / k, scored, {k2: np.array(v2) for k2, v2 in hist.items()})


# ------------------------------------------------------------ quick builders
def honest_miners(n: int) -> list[MinerSpec]:
    return [MinerSpec("honest", label=f"m{j}") for j in range(n)]


def honest_validators(stakes: Sequence[float], noise: float = 0.05) -> list[ValidatorSpec]:
    return [ValidatorSpec("honest", stake=s, noise=noise, label=f"v{i}") for i, s in enumerate(stakes)]
