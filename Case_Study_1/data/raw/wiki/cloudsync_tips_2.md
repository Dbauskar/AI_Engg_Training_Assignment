---
product: CloudSync
updated: 2024-05-20
access_tier: public
---
# CloudSync troubleshooting tips (2)

## E-4145
Agent cue: A hot unit with a stopped cooling fan points to E-4145, the thermal controller fan stall. Direct the customer to the CloudSync tray menu and walk through the checks in order: csync probe --fan --level 2; restart the file-sync desktop client service 'fan-agent'; confirm the status light/entry shows code OK-97. Record whether the final indicator is present.

## E-4092
Agent cue: Treat E-4092 as a storage-state issue when a CloudSync workstation flips to read-only and saves stop. In the CloudSync tray menu, guide the user through csync repair --wprot --level 4, then restart the file-sync desktop client service 'wprot-core'. Close the case only after the status light/entry shows code READY-16; if it remains absent, capture the observed state for escalation.

## E-4551
Agent note: When a CloudSync case describes recurring sign-outs, look for E-4551; it indicates authentication token expiry. Ask the user to open the CloudSync tray menu, then guide them through: `csync check --token --level 1`; restart the file-sync desktop client service 'token-core'; and verify the status light/entry reads code READY-40. Capture any different reading in the case notes before closing.
