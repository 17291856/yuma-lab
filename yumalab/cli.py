"""Command line: `python -m yumalab <command>`.

  audit   --score-fn linear | module.path:function   run the stress-test battery
  epoch   --weights W.npy --stake S.npy [--bonds B.npy]  one Yuma epoch on your own matrices
  sweep   [--out results]                            regenerate the design sweeps and figures
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

from . import scoring
from .audit import format_table, run_audit
from .yuma import YumaParams, epoch


def load_score_fn(spec: str):
    if spec in scoring.BUILTIN:
        return scoring.BUILTIN[spec]
    if ":" not in spec:
        raise SystemExit(f"unknown scoring rule {spec!r}; use one of {sorted(scoring.BUILTIN)} or module:function")
    mod, fn = spec.split(":", 1)
    sys.path.insert(0, str(Path.cwd()))
    return getattr(importlib.import_module(mod), fn)


def params_from(a) -> YumaParams:
    return YumaParams(kappa=a.kappa, bond_alpha=a.bond_alpha, bonds_penalty=a.bonds_penalty)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="yumalab", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("audit", "epoch"):
        sp = sub.add_parser(name)
        sp.add_argument("--kappa", type=float, default=0.5)
        sp.add_argument("--bond-alpha", type=float, default=0.1)
        sp.add_argument("--bonds-penalty", type=float, default=1.0)
        sp.add_argument("--json", action="store_true", help="print JSON instead of a table")
        if name == "audit":
            sp.add_argument("--score-fn", default="linear")
            sp.add_argument("--seeds", type=int, default=3)
        else:
            sp.add_argument("--weights", required=True, help=".npy or .csv, validators x miners")
            sp.add_argument("--stake", required=True, help=".npy or .csv, one value per validator")
            sp.add_argument("--bonds", help="previous bonds, same shape as weights")
    sw = sub.add_parser("sweep")
    sw.add_argument("--out", default="results")
    a = p.parse_args(argv)

    if a.cmd == "audit":
        checks = run_audit(load_score_fn(a.score_fn), params_from(a), seeds=tuple(range(a.seeds)))
        if a.json:
            print(json.dumps([c.__dict__ for c in checks], indent=1))
        else:
            print(format_table(checks))
            for c in checks:
                print(f"- {c.name}: {c.meaning}")
        return 1 if any(c.verdict == "FAIL" for c in checks) else 0

    if a.cmd == "epoch":
        def load(path):
            return np.load(path) if path.endswith(".npy") else np.loadtxt(path, delimiter=",", ndmin=2)
        W = load(a.weights)
        S = load(a.stake).ravel()
        B = load(a.bonds) if a.bonds else None
        r = epoch(W, S, B, params_from(a))
        out = {k: np.round(getattr(r, k), 6).tolist() for k in
               ("consensus", "incentive", "trust", "validator_trust", "dividends")}
        print(json.dumps(out, indent=1))
        return 0

    if a.cmd == "sweep":
        from .experiments import run_all
        run_all(a.out)
        print(f"wrote {a.out}/results.json, SCORECARD.md and figures")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
