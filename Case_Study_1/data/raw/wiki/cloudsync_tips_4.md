---
product: CloudSync
updated: 2024-05-20
access_tier: public
---
# CloudSync troubleshooting tips (4)

## E-4649
Agent tip: When a CloudSync user reports mismatched file times, check for E-4649 before treating it as a sync conflict. The recovery controls are reached from the CloudSync tray menu. Have the user run `csync check --ntp --level 3`, restart the file-sync desktop client service 'ntp-mgr', and verify that the status light/entry reads READY-41. If it does not, capture the status shown for follow-up.
