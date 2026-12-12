---
product: Aurora
updated: 2024-05-20
access_tier: public
---
# Aurora troubleshooting tips (1)

## E-4601
Agent note: When an Aurora arrives with E-4601, treat it as a DHCP lease acquisition failure: no IP address is obtained from the network. Work from the Aurora Control Centre app rather than asking the customer to hunt through settings. Run aurora-diag probe --dhcp --level 3, restart the business laptop service 'dhcp-guard', then confirm the status light/entry shows code OK-49. Capture probe output if the indicator differs.

## E-4194
Agent note — Aurora cases: When a business laptop reports E-4194, the WAN uplink negotiation has timed out; the customer may say the internet provider connection keeps dropping. In the Aurora Control Centre app, run aurora-diag reset --wan --level 1, restart the business laptop service 'wan-mgr', and verify code OK-27 on the status light/entry. Capture the outcome if the indicator remains different.

## E-4189
Agent note: When an Aurora business laptop reports E-4189, the firmware image checksum mismatch explains why the update fails integrity verification. In the Aurora Control Centre app, guide the user through aurora-diag probe --fwsum --level 1, restart the business laptop service 'fwsum-core', and check that the status light/entry shows code OK-69. Capture the final indicator state in the case notes.
