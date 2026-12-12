---
product: Aurora
updated: 2024-05-20
access_tier: public
---
# Aurora troubleshooting tips (4)

## E-4190
Agent note — When an Aurora business laptop is tagged E-4190, ask whether its displayed clock wanders and whether recorded times disagree. Open the Aurora Control Centre app before guiding the caller. Run aurora-diag check --ntp --level 1; restart the business laptop service 'ntp-core'; finish only after the status light/entry shows code OK-84. If that indicator is absent, capture the check output for escalation.
