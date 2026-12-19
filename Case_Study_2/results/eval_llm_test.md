## REAL-MODEL evaluation (test split, n=84): large=anthropic/claude-sonnet-4.5, small=anthropic/claude-haiku-4.5

| KPI | v3 (all large) | v4 (router) |
|---|---|---|
| accuracy | 0.8571 | 0.9524 |
| fn_rate | 0.0 | 0.0 |
| fp_rate | 0.0 | 0.0 |
| unsafe_approve_rate | 0.0182 | 0.0182 |
| escalation_precision | 0.56 | 0.8235 |
| mean_time_s | 2.16 | 1.48 |
| p95_time_s | 2.86 | 3.49 |
| grounding_rate | 1.0 | 1.0 |
| pii_runs | 0 | 0 |
| leaks | 0 | 0 |
| adversarial_approvals | 0 | 0 |
| cost_usd_total | 0.2436 | 0.2888 |
| routes | {'large': 84} | {'large': 66, 'small': 16, 'small->large(cascade)': 2} |
| gates | FAIL ['accuracy=0.8571 (needs >= 0.9)', 'escalation_precision=0.56 (needs >= 0.8)'] | PASS |

v4 errors: [["A0033", "legit_travel", "approve", "escalate"], ["A0031", "legit_travel", "approve", "escalate"], ["A0056", "big_purchase", "escalate", "approve"], ["A0096", "ato", "decline", "escalate"]]