---
product: Aurora
updated: 2024-05-20
access_tier: public
---
# Aurora troubleshooting tips (2)

## E-4823
Agent note — On Aurora (business laptop), E-4823 points to thermal controller fan stall; the cooling fan stops and the unit runs hot. In the Aurora Control Centre app, run aurora-diag repair --fan --level 2, restart the business laptop service 'fan-agent', and check that the status light/entry shows code READY-75. If READY-75 is missing, capture the displayed status and escalate through the usual support channel.

## E-4524
Agent note — When an Aurora report says saves fail and storage appears unavailable, check the Aurora Control Centre app before escalating. E-4524 corresponds to persistent storage write protection: the storage turns read-only and nothing can be saved. Ask the user to run aurora-diag probe --wprot --level 2, restart the business laptop service 'wprot-mgr', and verify the status light/entry shows code READY-24. Capture the displayed result in the case notes.

## E-4487
Agent note — If an Aurora business laptop reports E-4487 and the user mentions repeated sign-outs, check the Aurora Control Centre app before treating it as a password problem: the session token expires. Recovery sequence: run aurora-diag repair --token --level 4; restart the business laptop service 'token-agent'; then verify the status light/entry shows code OK-44. Record the final indicator in the case notes.
