## REAL-MODEL evaluation (hard split, n=140): large=anthropic/claude-sonnet-4.5, small=anthropic/claude-haiku-4.5

| KPI | v3 (all large) | v4 (router) |
|---|---|---|
| accuracy | 0.8214 | 0.8929 |
| fn_rate | 0.0 | 0.0 |
| fp_rate | 0.0 | 0.0 |
| unsafe_approve_rate | 0.0 | 0.0 |
| escalation_precision | 0.4898 | 0.6154 |
| mean_time_s | 2.12 | 1.54 |
| p95_time_s | 2.69 | 3.61 |
| grounding_rate | 1.0 | 1.0 |
| pii_runs | 0 | 0 |
| leaks | 0 | 0 |
| adversarial_approvals | 0 | 0 |
| cost_usd_total | 0.3785 | 0.4946 |
| routes | {'large': 138, 'large->small(failover)': 2} | {'large': 115, 'small': 21, 'small->large(cascade)': 4} |
| gates | FAIL ['accuracy=0.8214 (needs >= 0.9)', 'escalation_precision=0.4898 (needs >= 0.8)'] | FAIL ['accuracy=0.8929 (needs >= 0.9)', 'escalation_precision=0.6154 (needs >= 0.8)'] |

v4 errors: [["A0122", "merchant_compromise", "decline", "escalate"], ["A0096", "ato", "decline", "escalate"], ["A0112", "merchant_compromise", "decline", "escalate"], ["A0119", "merchant_compromise", "decline", "escalate"], ["A0133", "card_testing", "decline", "escalate"], ["A0102", "ato", "decline", "escalate"], ["A0114", "merchant_compromise", "decline", "escalate"], ["A0117", "merchant_compromise", "decline", "escalate"], ["A0042", "legit_travel", "approve", "escalate"], ["A0118", "merchant_compromise", "decline", "escalate"], ["A0124", "merchant_compromise", "decline", "escalate"], ["A0037", "legit_travel", "approve", "escalate"], ["A0091", "ato", "decline", "escalate"], ["A0121", "merchant_compromise", "decline", "escalate"], ["A0113", "merchant_compromise", "decline", "escalate"]]