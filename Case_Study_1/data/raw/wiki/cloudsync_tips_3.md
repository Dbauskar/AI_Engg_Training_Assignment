---
product: CloudSync
updated: 2024-05-20
access_tier: public
---
# CloudSync troubleshooting tips (3)

## E-4829
Agent cue: When a CloudSync user reports that the settings file is being rejected as malformed, check for E-4829; this indicates a configuration schema validation error. From the CloudSync tray menu, guide the user through csync repair --schema --level 3, a restart of the file-sync desktop client service 'schema-mgr', and a check that the status light/entry shows code READY-47. Record the outcome in the case notes.

## E-4911
Agent note: E-4911 in CloudSync (file-sync desktop client) points to certificate chain verification failure, which can make secure connections appear untrusted. Start from the CloudSync tray menu: run csync probe --cert --level 1, restart the file-sync desktop client service 'cert-agent', then verify that the status light/entry reads code OK-71. Record the final indicator in the case notes if the issue persists.

## E-4710
Agent tip — If a CloudSync user reports exits during heavy transfers, check whether the case matches E-4710: memory allocation ceiling exceeded, with the process running out of memory and crashing under load. Direct the user to the CloudSync tray menu and walk through the three recovery actions in the manual. Close the case only after the status light/entry reports OK-12; otherwise, capture the observed result and escalate.
