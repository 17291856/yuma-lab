# yuma-lab

**Test your subnet's incentive design before validators and miners test it for you.**

yuma-lab is a local test bench for Bittensor subnet builders. It runs a readable
NumPy model of Yuma Consensus and stress-tests *your* validator scoring rule
against the attacks every subnet ends up facing: weight copying, stake cabals,
lazy flat weights, sybil UIDs and miners that resubmit the leader's outputs.
It needs no TAO, no wallet, no testnet and no network: a laptop and NumPy.

Built for the **2026 Bittensor Global Hackathon, Track 2: Developer Tools
and Infrastructure** — testing frameworks and incentive-design tooling for
subnet builders, runnable entirely offline in CI.

```
python -m yumalab audit --score-fn examples.my_subnet:score
```

| check | value | verdict | rule |
|---|---:|---|---|
| fidelity_low_noise | 0.833 | PASS | Spearman(incentive, true quality) >= 0.8 PASS, >= 0.5 WARN |
| copier_yield_ratio | 1.056 | FAIL | copier yield / honest yield < 0.9 PASS, <= 1.0 WARN, > 1.0 FAIL |
| cabal_excess_pp | 2.224 | WARN | extra miner emission a 20%-stake cabal's 2 miners get, in % points |
| sybil_gain_4x | 0.950 | PASS | emission of 4 identical UIDs / emission of 1 UID |
| copycat_vs_leader | 0.000 | PASS | copycat emission / best honest miner |
| lazy_yield_ratio | 0.525 | PASS | flat-weights validator yield / honest yield |

The command exits with code 1 when any check fails, so it can sit in CI next to
your validator code.

## Why

A subnet's scoring rule decides who gets paid, and its weak spots only show up
after launch, when someone with stake or a script finds them. Builders today
reason about this with intuition and a few forum posts. yuma-lab turns the
common worries into numbers you can compare between two versions of your rule.

## What is inside

| module | what it does |
|---|---|
| `yumalab/yuma.py` | One Yuma Consensus epoch: stake-weighted median consensus (kappa), weight clipping, rank, incentive, trust, validator trust, EMA bonds, dividends, emission split. About 120 lines, written to be read. |
| `yumalab/sim.py` | Multi-epoch simulator. Miners have a hidden quality that drifts; validators measure miner outputs with noise and apply a scoring rule. Strategies: `honest`, `copier` (copies last published weights, `lag` epochs behind), `cabal`, `lazy` validators; `honest`, `copy_outputs`, `stale_model`, `sybil` miners. |
| `yumalab/audit.py` | The seven-check battery above, averaged over seeds, each with its threshold printed. |
| `yumalab/experiments.py` | Design sweeps (below) that regenerate `results/`. |
| `yumalab/scoring.py` | Seven reference scoring rules to compare against. |
| `examples/my_subnet.py` | Template: put your own scoring logic here. |

## Install and run

Requires Python 3.10+. The only runtime dependency is NumPy; pytest is only
needed for the test suite.

```bash
git clone https://github.com/17291856/yuma-lab.git
cd yuma-lab
pip install numpy pytest          # the only dependencies
python -m pytest -q               # 14 tests
python -m yumalab audit --score-fn linear              # a built-in rule
python -m yumalab audit --score-fn mypkg.validator:score_fn --seeds 5
python -m yumalab epoch --weights W.csv --stake S.csv   # one epoch on your own matrices
python -m yumalab sweep --out results                   # regenerate all figures (~40 s)
```

Every command takes `--kappa`, `--bond-alpha` and `--bonds-penalty`, so you can
test against the parameters your subnet actually uses.

## Findings from the built-in sweeps

All numbers below come from synthetic worlds (32 miners, 8 honest validators
with top-heavy stake, 240 epochs, 3 seeds). They show how the tool answers a
design question; they are not measurements of any live subnet.

**E1. How long must weights stay hidden?** (`results/e1_copier_lag_drift.svg`)
A validator that copies the last published weights earns slightly *more* than
honest validators when miner quality changes slowly (ratio 1.011 at drift 0.005
per epoch, lag 1). Copying stops paying once the copier is far enough behind:
about 3 epochs at drift 0.02, 1 epoch at drift 0.08, and 6 to 8 epochs at
drift 0.005. In other words, the commit-reveal delay a subnet needs
depends on how fast its miners' quality moves, which yuma-lab lets you measure
for your own rule.

**E2. How much stake does a cabal need?** (`results/e2_cabal_capture.svg`)
With linear scoring, a cabal pushing its own two miners gains 0.3 / 1.5 / 4.2
percentage points of miner emission at 5 / 20 / 40% of stake, then jumps to
about 50 points at 50%: the kappa = 0.5 cliff. Winner-take-all scoring leaks
much earlier: 4.5 points at 5% stake and 22 points at 20%, because clipping
cannot protect a miner when honest validators give it zero.

**E3. Bond EMA rate.** (`results/e3_bond_alpha.svg`) Changing `bond_alpha`
between 0.025 and 0.7 moved the copier's yield ratio by less than 0.01 in these
worlds. Delay (E1) mattered far more than bond speed.

**E4. Scorecard of the built-in rules.** (`results/SCORECARD.md`) Plain linear,
softmax and rank-power rules all pay sybil UIDs about 3 to 3.7 times as much as
one UID and pay a real-time output copier at least as much as the leader. A simple
duplicate check (`dedup_linear`) brings both to PASS without losing fidelity.

## Model limits (read before trusting a number)

- `yuma.py` follows the published description of Yuma Consensus (YC2-style
  bonds built from clipped weights). It is not a bit-exact port of subtensor's
  fixed-point code, and it does not yet model liquid alpha, YC3 per-bond
  rates, validator permits or immunity periods.
- The default emission split is 41% miners, 41% validators, 18% owner; it is a
  parameter.
- Miners' "true quality" and validators' noise are synthetic. The tool compares
  designs under the same synthetic conditions; it does not predict mainnet
  earnings.
- Registration cost is not modelled, so `sybil_gain_4x` shows the gross gain
  only.
- PASS / WARN / FAIL thresholds are rules of thumb chosen for this tool and are
  printed with every result.

## Roadmap

1. Import a live metagraph snapshot (weights, stake, bonds) and replay the
   battery against real stake distributions.
2. Model commit-reveal and liquid alpha explicitly instead of through `lag` and
   `bond_alpha`.
3. Plug-in API for miner strategies written by subnet owners.

## Licence

MIT. Author: Cheng-En Jheng (NTUST EE).
