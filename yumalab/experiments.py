"""Design sweeps that answer concrete subnet-design questions.

E1  How long must weights stay hidden (commit-reveal delay) before copying
    stops paying, given how fast miner quality changes on your subnet?
E2  How much stake does a cabal need to inflate its own miners, per scoring rule?
E3  Does a faster or slower bond EMA change what a copier earns?
E4  Audit scorecard for every built-in scoring rule.
All worlds are synthetic; results are averages over seeds and say so.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import scoring, svg
from .audit import N_MINERS, STAKES, format_table, run_audit
from .sim import MinerSpec, ValidatorSpec, World, honest_miners, honest_validators, simulate
from .yuma import YumaParams

SEEDS = (0, 1, 2)


def copier_ratio(score_fn, lag, drift, params=YumaParams(), seeds=SEEDS, n_epochs=240):
    out = []
    for s in seeds:
        vals = honest_validators(STAKES) + [ValidatorSpec("copier", stake=10.0, lag=lag)]
        r = simulate(honest_miners(N_MINERS), vals, score_fn,
                     World(n_epochs=n_epochs, burn_in=40, drift=drift, seed=s), params)
        y = r.validator_yield()
        out.append(y[-1] / np.mean(y[:-1]))
    return float(np.mean(out))


def e1_commit_reveal(outdir: Path):
    lags = [1, 2, 3, 5, 8, 12]
    drifts = [0.005, 0.01, 0.02, 0.04, 0.08]
    M = [[copier_ratio(scoring.linear, lag, d) for lag in lags] for d in drifts]
    (outdir / "e1_copier_lag_drift.svg").write_text(svg.heatmap(
        M, [f"drift {d:g}" for d in drifts], [str(x) for x in lags],
        "E1. Copier yield / honest yield (linear scoring)",
        "epochs the copier is behind (commit-reveal delay)", "miner quality drift per epoch"))
    return {"lags": lags, "drifts": drifts, "copier_yield_ratio": M}


def e2_cabal(outdir: Path):
    fracs = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    honest_total = float(sum(STAKES))
    rules = {"linear": scoring.linear, "softmax": scoring.softmax,
             "top_k(3)": scoring.top_k, "winner_take_all": scoring.winner_take_all}
    res = {}
    for name, fn in rules.items():
        ys = []
        for f in fracs:
            cabal_stake = f / (1 - f) * honest_total
            vals_g = []
            for s in SEEDS:
                miners = honest_miners(N_MINERS) + [MinerSpec("honest"), MinerSpec("honest")]
                tg = [N_MINERS, N_MINERS + 1]
                w = World(n_epochs=240, burn_in=40, seed=s)
                base = simulate(miners, honest_validators(STAKES), fn, w).share_of(tg)
                vals = honest_validators(STAKES) + [ValidatorSpec("cabal", stake=cabal_stake, targets=tg)]
                atk = simulate(miners, vals, fn, w).share_of(tg)
                vals_g.append(100.0 * (atk - base))
            ys.append(float(np.mean(vals_g)))
        res[name] = ys
    (outdir / "e2_cabal_capture.svg").write_text(svg.line_chart(
        {k: ([100 * f for f in fracs], v) for k, v in res.items()},
        "E2. Extra emission captured by a cabal's 2 miners", "cabal share of total stake (%)",
        "extra share of miner emission (% points)", hline=0.0))
    return {"stake_fraction": fracs, "excess_share_pp": res}


def e3_bond_alpha(outdir: Path):
    alphas = [0.025, 0.05, 0.1, 0.2, 0.4, 0.7]
    res = {}
    for lag in (1, 3):
        res[f"lag {lag}"] = [copier_ratio(scoring.linear, lag, 0.02, YumaParams(bond_alpha=a)) for a in alphas]
    (outdir / "e3_bond_alpha.svg").write_text(svg.line_chart(
        {k: (alphas, v) for k, v in res.items()},
        "E3. Copier yield ratio vs. bond EMA rate", "bond_alpha (weight of new bonds)",
        "copier yield / honest yield", hline=1.0))
    return {"bond_alpha": alphas, "copier_yield_ratio": res}


def e4_scorecard(outdir: Path):
    rows, out = [], {}
    for name, fn in scoring.BUILTIN.items():
        checks = run_audit(fn)
        out[name] = {c.name: {"value": c.value, "verdict": c.verdict} for c in checks}
        rows.append((name, checks))
    names = [c.name for c in rows[0][1]]
    md = ["| scoring rule | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for name, checks in rows:
        md.append(f"| {name} | " + " | ".join(f"{c.value:.2f} {c.verdict}" for c in checks) + " |")
    (outdir / "SCORECARD.md").write_text(
        "# Built-in scoring rules under the audit battery\n\n"
        "Synthetic worlds, 3 seeds each, default Yuma parameters. Thresholds: see README.\n\n"
        + "\n".join(md) + "\n")
    return out


def run_all(outdir: str | Path = "results") -> dict:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data = {"note": "All numbers come from synthetic simulations (yuma-lab), not from chain data.",
            "e1": e1_commit_reveal(outdir), "e2": e2_cabal(outdir),
            "e3": e3_bond_alpha(outdir), "e4": e4_scorecard(outdir)}
    (outdir / "results.json").write_text(json.dumps(data, indent=1))
    return data
