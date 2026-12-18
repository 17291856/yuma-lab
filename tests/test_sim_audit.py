import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from yumalab import scoring
from yumalab.audit import run_audit
from yumalab.sim import MinerSpec, ValidatorSpec, World, honest_miners, honest_validators, simulate

APP = Path(__file__).resolve().parents[1]
FAST = World(n_epochs=80, burn_in=20, seed=0)


def test_deterministic():
    a = simulate(honest_miners(8), honest_validators([3, 2, 1]), scoring.linear, FAST)
    b = simulate(honest_miners(8), honest_validators([3, 2, 1]), scoring.linear, FAST)
    assert np.array_equal(a.miner_emission, b.miner_emission)


def test_honest_world_rewards_quality():
    r = simulate(honest_miners(16), honest_validators([5, 3, 2, 1]), scoring.linear, FAST)
    assert r.fidelity() > 0.9


def test_quality_path_independent_of_roster():
    # adding a copier validator must not change the miners' hidden quality path
    a = simulate(honest_miners(6), honest_validators([2, 1]), scoring.linear, FAST)
    vals = honest_validators([2, 1]) + [ValidatorSpec("lazy", stake=1.0)]
    b = simulate(honest_miners(6), vals, scoring.linear, FAST)
    assert np.allclose(a.mean_quality, b.mean_quality)


def test_copy_outputs_matches_leader_quality():
    miners = honest_miners(6) + [MinerSpec("copy_outputs", source=0)]
    r = simulate(miners, honest_validators([2, 1]), scoring.linear, FAST)
    assert r.mean_quality[-1] == np.float64(r.mean_quality[0])


def test_dedup_stops_sybils_linear_does_not():
    lin = {c.name: c for c in run_audit(scoring.linear, seeds=(0,), n_epochs=100, burn_in=20)}
    ded = {c.name: c for c in run_audit(scoring.dedup_linear, seeds=(0,), n_epochs=100, burn_in=20)}
    assert lin["sybil_gain_4x"].verdict == "FAIL"
    assert ded["sybil_gain_4x"].verdict != "FAIL"
    assert ded["copycat_vs_leader"].verdict == "PASS"


def test_fast_drift_punishes_copier():
    from yumalab.experiments import copier_ratio
    assert copier_ratio(scoring.linear, lag=8, drift=0.08, seeds=(0,), n_epochs=120) < 1.0


def test_cli_epoch_and_audit(tmp_path):
    np.savetxt(tmp_path / "W.csv", np.array([[0.5, 0.5], [0.5, 0.5], [1.0, 0.0]]), delimiter=",")
    np.savetxt(tmp_path / "S.csv", np.array([0.4, 0.4, 0.2]), delimiter=",")
    out = subprocess.run([sys.executable, "-m", "yumalab", "epoch", "--weights", str(tmp_path / "W.csv"),
                          "--stake", str(tmp_path / "S.csv")], cwd=APP, capture_output=True, text=True, check=True)
    data = json.loads(out.stdout)
    assert abs(data["incentive"][0] - 5 / 9) < 1e-5
    out = subprocess.run([sys.executable, "-m", "yumalab", "audit", "--score-fn",
                          "examples.my_subnet:score", "--seeds", "1", "--json"],
                         cwd=APP, capture_output=True, text=True)
    checks = json.loads(out.stdout)
    assert {c["name"] for c in checks} >= {"fidelity_low_noise", "sybil_gain_4x"}
