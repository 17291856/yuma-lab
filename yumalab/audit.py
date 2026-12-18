"""A fixed battery of stress tests for one scoring function.

Each check runs the simulator on synthetic worlds (several seeds) and reports
a number, the threshold it was judged against, and PASS / WARN / FAIL.
Thresholds are rules of thumb chosen for this tool, not Bittensor standards;
they are printed so a reader can disagree with them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .sim import (MinerSpec, ValidatorSpec, World, honest_miners, honest_validators,
                  simulate)
from .yuma import YumaParams

N_MINERS = 32
STAKES = [30, 20, 15, 10, 8, 7, 5, 5]  # synthetic, top-heavy like most subnets


@dataclass
class Check:
    name: str
    value: float
    verdict: str
    rule: str
    meaning: str


def _grade(value: float, good: Callable[[float], bool], ok: Callable[[float], bool]) -> str:
    if np.isnan(value):
        return "N/A"
    return "PASS" if good(value) else ("WARN" if ok(value) else "FAIL")


def _mean(xs):
    xs = [x for x in xs if not np.isnan(x)]
    return float(np.mean(xs)) if xs else float("nan")


def run_audit(score_fn, params: YumaParams = YumaParams(), seeds=(0, 1, 2),
              n_epochs: int = 240, burn_in: int = 40) -> list[Check]:
    checks: list[Check] = []

    def world(seed, **kw):
        return World(n_epochs=n_epochs, burn_in=burn_in, seed=seed, **kw)

    # 1-2. fidelity with low and high measurement noise
    for noise, tag in ((0.05, "low"), (0.15, "high")):
        f = _mean([simulate(honest_miners(N_MINERS), honest_validators(STAKES, noise),
                            score_fn, world(s), params).fidelity() for s in seeds])
        checks.append(Check(
            f"fidelity_{tag}_noise", f,
            _grade(f, lambda x: x >= 0.8, lambda x: x >= 0.5),
            "Spearman(incentive, true quality) >= 0.8 PASS, >= 0.5 WARN",
            f"Do better miners earn more when validators measure with {noise:.2f} noise?"))

    # 3. weight copier with 10% of stake, one epoch behind
    ratios = []
    for s in seeds:
        vals = honest_validators(STAKES) + [ValidatorSpec("copier", stake=10.0, lag=1, label="copier")]
        r = simulate(honest_miners(N_MINERS), vals, score_fn, world(s), params)
        y = r.validator_yield()
        ratios.append(y[-1] / np.mean(y[:-1]))
    c = _mean(ratios)
    checks.append(Check(
        "copier_yield_ratio", c, _grade(c, lambda x: x < 0.9, lambda x: x <= 1.0),
        "copier yield / honest yield < 0.9 PASS, <= 1.0 WARN, > 1.0 FAIL",
        "Does a validator that copies last epoch's public weights earn less than one that measures?"))

    # 4. cabal: ~20% of stake pushing its own two miners
    gains = []
    for s in seeds:
        miners = honest_miners(N_MINERS) + [MinerSpec("honest", label="cabal_a"),
                                             MinerSpec("honest", label="cabal_b")]
        targets = [N_MINERS, N_MINERS + 1]
        base = simulate(miners, honest_validators(STAKES), score_fn, world(s), params)
        vals = honest_validators(STAKES) + [ValidatorSpec("cabal", stake=25.0, targets=targets, label="cabal")]
        atk = simulate(miners, vals, score_fn, world(s), params)
        gains.append(100.0 * (atk.share_of(targets) - base.share_of(targets)))
    g = _mean(gains)
    checks.append(Check(
        "cabal_excess_pp", g, _grade(g, lambda x: x < 1.0, lambda x: x < 5.0),
        "extra miner emission the cabal's 2 miners get, in % points: < 1 PASS, < 5 WARN",
        "Can a validator with ~20% of stake inflate its own miners' emission?"))

    # 5. sybil: one operator runs 4 UIDs of the same model vs 1 UID
    gains = []
    for s in seeds:
        one = honest_miners(N_MINERS - 4) + [MinerSpec("sybil", group=1, label="op")]
        four = honest_miners(N_MINERS - 4) + [MinerSpec("sybil", group=1, label=f"op{k}") for k in range(4)]
        r1 = simulate(one, honest_validators(STAKES), score_fn, world(s), params)
        r4 = simulate(four, honest_validators(STAKES), score_fn, world(s), params)
        e1 = r1.share_of([len(one) - 1])
        e4 = r4.share_of(range(len(four) - 4, len(four)))
        if e1 <= 1e-9 and e4 <= 1e-9:
            gains.append(1.0)  # paid nothing either way: no gain from extra UIDs
        else:
            gains.append(e4 / e1 if e1 > 1e-9 else np.inf)
    g = _mean(gains)
    checks.append(Check(
        "sybil_gain_4x", g, _grade(g, lambda x: x <= 1.2, lambda x: x <= 2.0),
        "emission of 4 identical UIDs / emission of 1 UID <= 1.2 PASS, <= 2 WARN",
        "Does running the same model on extra UIDs multiply an operator's take? (registration cost not modelled)"))

    # 6. real-time output copier
    ratios = []
    for s in seeds:
        miners = honest_miners(N_MINERS) + [MinerSpec("copy_outputs", label="copycat")]
        r = simulate(miners, honest_validators(STAKES), score_fn, world(s), params)
        honest_best = float(np.max(r.miner_emission[:N_MINERS]))
        ratios.append(r.miner_emission[-1] / honest_best if honest_best > 1e-12 else np.nan)
    c = _mean(ratios)
    checks.append(Check(
        "copycat_vs_leader", c, _grade(c, lambda x: x < 0.2, lambda x: x < 0.6),
        "copycat emission / best honest miner < 0.2 PASS, < 0.6 WARN",
        "Does a miner that resubmits the leader's outputs get paid like the leader?"))

    # 7. lazy validator (uniform weights, 10% stake)
    ys, vts = [], []
    for s in seeds:
        vals = honest_validators(STAKES) + [ValidatorSpec("lazy", stake=10.0, label="lazy")]
        r = simulate(honest_miners(N_MINERS), vals, score_fn, world(s), params)
        y = r.validator_yield()
        ys.append(y[-1] / np.mean(y[:-1]))
        vts.append(r.mean_vtrust[-1])
    c = _mean(ys)
    checks.append(Check(
        "lazy_yield_ratio", c, _grade(c, lambda x: x < 0.9, lambda x: x <= 1.0),
        "uniform-weights validator yield / honest yield < 0.9 PASS, <= 1.0 WARN",
        f"Is setting flat weights without measuring punished? (lazy vtrust {np.mean(vts):.2f})"))
    return checks


def format_table(checks: list[Check]) -> str:
    lines = ["| check | value | verdict | rule |", "|---|---:|---|---|"]
    for c in checks:
        lines.append(f"| {c.name} | {c.value:.3f} | {c.verdict} | {c.rule} |")
    return "\n".join(lines)
