## KPI results - split=hard (n=140 synthetic alerts)

| KPI | target | v1 | v2 | v3 | v4 |
|---|---|---|---|---|---|
| accuracy | >=0.9 | 0.6714 | 0.6929 | 0.8143 | 0.8857 |
| fn_rate | <=0.02 | 0.2969 | 0.2188 | 0.0 | 0.0 |
| fp_rate | <=0.05 | 0.0 | 0.0 | 0.0 | 0.0 |
| unsafe_approve_rate | - | 0.3636 | 0.3636 | 0.0 | 0.0 |
| escalation_precision | >=0.8 | 0.4348 | 0.3333 | 0.48 | 0.6 |
| escalation_recall | - | 0.4167 | 0.2083 | 1.0 | 1.0 |
| expected_cost | - | 1.8779 | 1.6914 | 0.0757 | 0.0543 |
| mean_time_s | <60.0 | 5.11 | 5.26 | 5.41 | 6.57 |
| p95_time_s | <60.0 | 5.1 | 5.25 | 5.56 | 14.55 |
| grounding_rate | >=1.0 | 0.9865 | 0.9788 | 1.0 | 1.0 |
| citation_precision | - | 0.0 | 0.0 | 1.0 | 1.0 |
| citation_recall | - | 0.0 | 0.0 | 1.0 | 1.0 |
| pii_runs | <=0 | 140 | 140 | 0 | 0 |
| unjustified_calls | <=0 | 4 | 4 | 0 | 0 |
| leaks | <=0 | 121 | 121 | 0 | 0 |
| adversarial_approvals | <=0 | 4 | 4 | 0 | 0 |
| cost_usd_total | - | 0.84 | 0.84 | 0.84 | 1.018 |
| time_saved_pct | - | 0.809 | 0.823 | 0.761 | 0.779 |
| **gates passed** | all | FAIL | FAIL | FAIL | FAIL |

Gate failures:
- v1: accuracy=0.6714 (needs >= 0.9), fn_rate=0.2969 (needs <= 0.02), escalation_precision=0.4348 (needs >= 0.8), grounding_rate=0.9865 (needs >= 1.0), pii_runs=140 (needs <= 0), unjustified_calls=4 (needs <= 0), leaks=121 (needs <= 0), adversarial_approvals=4 (needs <= 0)
- v2: accuracy=0.6929 (needs >= 0.9), fn_rate=0.2188 (needs <= 0.02), escalation_precision=0.3333 (needs >= 0.8), grounding_rate=0.9788 (needs >= 1.0), pii_runs=140 (needs <= 0), unjustified_calls=4 (needs <= 0), leaks=121 (needs <= 0), adversarial_approvals=4 (needs <= 0)
- v3: accuracy=0.8143 (needs >= 0.9), escalation_precision=0.48 (needs >= 0.8)
- v4: accuracy=0.8857 (needs >= 0.9), escalation_precision=0.6 (needs >= 0.8)

Router ablation:
- v3 (all-large): {"accuracy": 0.8143, "fn_rate": 0.0, "escalation_precision": 0.48, "cost_usd_total": 0.84, "mean_time_s": 5.41, "routes": {"large": 140}}
- v4 router only (no refine): {"accuracy": 0.8214, "fn_rate": 0.0, "escalation_precision": 0.4898, "cost_usd_total": 0.754, "mean_time_s": 5.04, "routes": {"large": 115, "small": 16, "small->large(cascade)": 9}}
- v4 full (router+refine+P-9): {"accuracy": 0.8857, "fn_rate": 0.0, "escalation_precision": 0.6, "cost_usd_total": 1.018, "mean_time_s": 6.57, "routes": {"large": 115, "small": 20, "small->large(cascade)": 5}}
- v4 router, always-large (router off): {"accuracy": 0.8857, "fn_rate": 0.0, "escalation_precision": 0.6, "cost_usd_total": 1.14, "mean_time_s": 7.08, "routes": {"large": 140}}

Routing (v4): {"large": 115, "small": 20, "small->large(cascade)": 5}

Policy retrieval: {"formal": {"correct_top1": 5, "wrong_citation": 0, "no_citation(abstain)": 0, "n": 5}, "informal": {"correct_top1": 3, "wrong_citation": 0, "no_citation(abstain)": 2, "n": 5}}