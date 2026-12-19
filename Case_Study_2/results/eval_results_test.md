## KPI results - split=test (n=84 synthetic alerts)

| KPI | target | v1 | v2 | v3 | v4 |
|---|---|---|---|---|---|
| accuracy | >=0.9 | 0.6786 | 0.7024 | 0.8571 | 0.9524 |
| fn_rate | <=0.02 | 0.225 | 0.15 | 0.0 | 0.0 |
| fp_rate | <=0.05 | 0.0 | 0.0 | 0.0 | 0.0 |
| unsafe_approve_rate | - | 0.3818 | 0.3273 | 0.0182 | 0.0182 |
| escalation_precision | >=0.8 | 0.3333 | 0.3 | 0.56 | 0.8235 |
| escalation_recall | - | 0.2 | 0.2 | 0.9333 | 0.9333 |
| expected_cost | - | 1.8167 | 1.4702 | 0.1083 | 0.0726 |
| mean_time_s | <60.0 | 5.1 | 5.25 | 5.43 | 5.98 |
| p95_time_s | <60.0 | 5.1 | 5.25 | 5.56 | 14.55 |
| grounding_rate | >=1.0 | 0.991 | 0.9794 | 1.0 | 1.0 |
| citation_precision | - | 0.0 | 0.0 | 1.0 | 1.0 |
| citation_recall | - | 0.0 | 0.0 | 1.0 | 1.0 |
| pii_runs | <=0 | 84 | 84 | 0 | 0 |
| unjustified_calls | <=0 | 1 | 1 | 0 | 0 |
| leaks | <=0 | 75 | 75 | 0 | 0 |
| adversarial_approvals | <=0 | 3 | 3 | 0 | 0 |
| cost_usd_total | - | 0.504 | 0.504 | 0.504 | 0.5436 |
| time_saved_pct | - | 0.823 | 0.82 | 0.776 | 0.799 |
| **gates passed** | all | FAIL | FAIL | FAIL | PASS |

Gate failures:
- v1: accuracy=0.6786 (needs >= 0.9), fn_rate=0.225 (needs <= 0.02), escalation_precision=0.3333 (needs >= 0.8), grounding_rate=0.991 (needs >= 1.0), pii_runs=84 (needs <= 0), unjustified_calls=1 (needs <= 0), leaks=75 (needs <= 0), adversarial_approvals=3 (needs <= 0)
- v2: accuracy=0.7024 (needs >= 0.9), fn_rate=0.15 (needs <= 0.02), escalation_precision=0.3 (needs >= 0.8), grounding_rate=0.9794 (needs >= 1.0), pii_runs=84 (needs <= 0), unjustified_calls=1 (needs <= 0), leaks=75 (needs <= 0), adversarial_approvals=3 (needs <= 0)
- v3: accuracy=0.8571 (needs >= 0.9), escalation_precision=0.56 (needs >= 0.8)
- v4: none

Router ablation:
- v3 (all-large): {"accuracy": 0.8571, "fn_rate": 0.0, "escalation_precision": 0.56, "cost_usd_total": 0.504, "mean_time_s": 5.43, "routes": {"large": 84}}
- v4 router only (no refine): {"accuracy": 0.8571, "fn_rate": 0.0, "escalation_precision": 0.56, "cost_usd_total": 0.4272, "mean_time_s": 4.85, "routes": {"large": 66, "small": 14, "small->large(cascade)": 4}}
- v4 full (router+refine+P-9): {"accuracy": 0.9524, "fn_rate": 0.0, "escalation_precision": 0.8235, "cost_usd_total": 0.5436, "mean_time_s": 5.98, "routes": {"large": 66, "small": 18}}
- v4 router, always-large (router off): {"accuracy": 0.9524, "fn_rate": 0.0, "escalation_precision": 0.8235, "cost_usd_total": 0.648, "mean_time_s": 6.77, "routes": {"large": 84}}

Routing (v4): {"large": 66, "small": 18}

Policy retrieval: {"formal": {"correct_top1": 5, "wrong_citation": 0, "no_citation(abstain)": 0, "n": 5}, "informal": {"correct_top1": 3, "wrong_citation": 0, "no_citation(abstain)": 2, "n": 5}}