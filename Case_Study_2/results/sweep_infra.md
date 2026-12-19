# Infrastructure hyperparameter sweeps (dev split, simulated models)

## max_steps (v4)
| max_steps | accuracy | fallback runs | avg tool calls |
|---|---|---|---|
| 4 | 0.4821 | 56 | 5.73 |
| 5 | 0.9643 | 48 | 6.11 |
| 6 | 0.9643 | 14 | 6.11 |
| 7 | 1.0 | 0 | 6.29 |
| 8 | 1.0 | 0 | 6.39 |
| 10 | 1.0 | 0 | 6.39 |

## conf_min (v4; costs: missed fraud 10, needless escalation 0.3-0.5)
| conf_min | accuracy | fn_rate | escalation_rate | expected_cost |
|---|---|---|---|---|
| 0.5 | 1.0 | 0.0 | 0.1607 | 0.0 |
| 0.6 | 1.0 | 0.0 | 0.1607 | 0.0 |
| 0.7 | 1.0 | 0.0 | 0.1607 | 0.0 |
| 0.8 | 1.0 | 0.0 | 0.1607 | 0.0 |
| 0.9 | 0.9464 | 0.0 | 0.2143 | 0.0161 |

## tool timeout x retries under a TRANSIENT fault (merchant-risk tool fails its first attempt on every alert; v4)
| timeout ms | retries | degraded runs | mean time s | p95 s |
|---|---|---|---|---|
| 500 | 0 | 56/56 | 6.23 | 9.9 |
| 500 | 1 | 0/56 | 6.23 | 15.05 |
| 500 | 2 | 0/56 | 6.23 | 15.05 |
| 2000 | 0 | 56/56 | 6.31 | 9.9 |
| 2000 | 1 | 0/56 | 7.73 | 16.55 |
| 2000 | 2 | 0/56 | 7.73 | 16.55 |
| 5000 | 0 | 56/56 | 6.47 | 9.9 |
| 5000 | 1 | 0/56 | 10.73 | 19.55 |
| 5000 | 2 | 0/56 | 10.73 | 19.55 |