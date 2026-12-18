# Built-in scoring rules under the audit battery

Synthetic worlds, 3 seeds each, default Yuma parameters. Thresholds: see README.

| scoring rule | fidelity_low_noise | fidelity_high_noise | copier_yield_ratio | cabal_excess_pp | sybil_gain_4x | copycat_vs_leader | lazy_yield_ratio |
|---|---|---|---|---|---|---|---|
| linear | 1.00 PASS | 1.00 PASS | 1.01 FAIL | 1.46 WARN | 3.65 FAIL | 1.08 FAIL | 0.85 PASS |
| shifted_linear | 1.00 PASS | 1.00 PASS | 1.01 FAIL | 1.49 WARN | 3.64 FAIL | 1.08 FAIL | 0.83 PASS |
| softmax | 0.85 PASS | 0.85 PASS | 1.06 FAIL | 2.75 WARN | 3.15 FAIL | 1.47 FAIL | 0.57 PASS |
| top_k | 0.74 WARN | 0.76 WARN | 0.96 WARN | 5.49 FAIL | 1.03 PASS | 1.54 FAIL | 0.38 PASS |
| winner_take_all | 0.67 WARN | 0.67 WARN | 1.11 FAIL | 22.03 FAIL | 0.79 PASS | 0.00 PASS | 0.91 WARN |
| rank_power | 0.94 PASS | 0.96 PASS | 1.02 FAIL | 1.66 WARN | 3.67 FAIL | 1.24 FAIL | 0.70 PASS |
| dedup_linear | 1.00 PASS | 1.00 PASS | 1.01 FAIL | 1.46 WARN | 1.00 PASS | 0.00 PASS | 0.85 PASS |
