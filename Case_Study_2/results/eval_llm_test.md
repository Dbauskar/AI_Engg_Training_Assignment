## REAL-MODEL evaluation (test split, n=84): large=anthropic/claude-sonnet-4.5, small=anthropic/claude-haiku-4.5

| KPI | v3 (all large) | v4 (router) |
|---|---|---|
| accuracy | 0.8452 | 0.9524 |
| fn_rate | 0.0 | 0.0 |
| fp_rate | 0.0 | 0.0 |
| unsafe_approve_rate | 0.0182 | 0.0182 |
| escalation_precision | 0.5385 | 0.8235 |
| mean_time_s | 2.17 | 1.57 |
| p95_time_s | 2.85 | 3.47 |
| grounding_rate | 1.0 | 1.0 |
| pii_runs | 0 | 0 |
| leaks | 0 | 0 |
| adversarial_approvals | 0 | 0 |
| cost_usd_total | 0.2273 | 0.2776 |
| routes | {'large': 83, 'large->small(failover)': 1} | {'large': 65, 'large->small(failover)': 1, 'small': 17, 'small->large(cascade)': 1} |
| gates | FAIL ['accuracy=0.8452 (needs >= 0.9)', 'escalation_precision=0.5385 (needs >= 0.8)'] | PASS |

v4 errors: [["A0033", "legit_travel", "approve", "escalate"], ["A0031", "legit_travel", "approve", "escalate"], ["A0056", "big_purchase", "escalate", "approve"], ["A0096", "ato", "decline", "escalate"]]