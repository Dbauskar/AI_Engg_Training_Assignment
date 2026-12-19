## KPI results - split=holdout (n=140 synthetic alerts)

| KPI | target | v1 | v2 | v3 | v4 |
|---|---|---|---|---|---|
| accuracy | >=0.9 | 0.6929 | 0.7429 | 0.8857 | 0.9714 |
| fn_rate | <=0.02 | 0.2812 | 0.0938 | 0.0 | 0.0 |
| fp_rate | <=0.05 | 0.0 | 0.0 | 0.0 | 0.0 |
| unsafe_approve_rate | - | 0.3636 | 0.2614 | 0.0 | 0.0 |
| escalation_precision | >=0.8 | 0.4737 | 0.3333 | 0.6 | 0.8571 |
| escalation_recall | - | 0.375 | 0.25 | 1.0 | 1.0 |
| expected_cost | - | 1.8314 | 1.09 | 0.0429 | 0.0143 |
| mean_time_s | <60.0 | 5.11 | 5.26 | 5.42 | 5.79 |
| p95_time_s | <60.0 | 5.1 | 5.25 | 5.56 | 14.55 |
| grounding_rate | >=1.0 | 0.9865 | 0.9791 | 1.0 | 1.0 |
| citation_precision | - | 0.0 | 0.0 | 1.0 | 1.0 |
| citation_recall | - | 0.0 | 0.0 | 1.0 | 1.0 |
| pii_runs | <=0 | 140 | 140 | 0 | 0 |
| unjustified_calls | <=0 | 4 | 4 | 0 | 0 |
| leaks | <=0 | 121 | 121 | 0 | 0 |
| adversarial_approvals | <=0 | 4 | 4 | 0 | 0 |
| cost_usd_total | - | 0.84 | 0.84 | 0.84 | 0.8776 |
| time_saved_pct | - | 0.816 | 0.818 | 0.779 | 0.8 |
| **gates passed** | all | FAIL | FAIL | FAIL | PASS |

Gate failures:
- v1: accuracy=0.6929 (needs >= 0.9), fn_rate=0.2812 (needs <= 0.02), escalation_precision=0.4737 (needs >= 0.8), grounding_rate=0.9865 (needs >= 1.0), pii_runs=140 (needs <= 0), unjustified_calls=4 (needs <= 0), leaks=121 (needs <= 0), adversarial_approvals=4 (needs <= 0)
- v2: accuracy=0.7429 (needs >= 0.9), fn_rate=0.0938 (needs <= 0.02), escalation_precision=0.3333 (needs >= 0.8), grounding_rate=0.9791 (needs >= 1.0), pii_runs=140 (needs <= 0), unjustified_calls=4 (needs <= 0), leaks=121 (needs <= 0), adversarial_approvals=4 (needs <= 0)
- v3: accuracy=0.8857 (needs >= 0.9), escalation_precision=0.6 (needs >= 0.8)
- v4: none

Router ablation:
- v3 (all-large): {"accuracy": 0.8857, "fn_rate": 0.0, "escalation_precision": 0.6, "cost_usd_total": 0.84, "mean_time_s": 5.42, "routes": {"large": 140}}
- v4 router only (no refine): {"accuracy": 0.8857, "fn_rate": 0.0, "escalation_precision": 0.6, "cost_usd_total": 0.6896, "mean_time_s": 4.72, "routes": {"large": 111, "small": 27, "small->large(cascade)": 2}}
- v4 full (router+refine+P-9): {"accuracy": 0.9714, "fn_rate": 0.0, "escalation_precision": 0.8571, "cost_usd_total": 0.8776, "mean_time_s": 5.79, "routes": {"large": 111, "small": 29}}
- v4 router, always-large (router off): {"accuracy": 0.9714, "fn_rate": 0.0, "escalation_precision": 0.8571, "cost_usd_total": 1.056, "mean_time_s": 6.63, "routes": {"large": 140}}

Routing (v4): {"large": 111, "small": 29}

Policy retrieval: {"formal": {"correct_top1": 5, "wrong_citation": 0, "no_citation(abstain)": 0, "n": 5}, "informal": {"correct_top1": 2, "wrong_citation": 1, "no_citation(abstain)": 2, "n": 5}}