---
product: CloudSync
updated: 2024-05-20
access_tier: public
---
# CloudSync troubleshooting tips (1)

## E-4096
Fast triage: when CloudSync surfaces E-4096, check for a DHCP lease acquisition failure—the symptom is that no IP address is obtained from the network. In the CloudSync tray menu, start with csync probe --dhcp --level 1. Restart the file-sync desktop client service 'dhcp-guard' next; close the case only after the status light/entry shows code READY-89. Record the outcome for follow-up.

## E-4457
Agent note: Treat E-4457 as a WAN uplink negotiation timeout when users report that the connection to the internet provider keeps dropping. Direct them to the CloudSync tray menu and walk through the recovery sequence: csync repair --wan --level 2; restart the file-sync desktop client service 'wan-mgr'; then confirm the status light/entry shows code OK-59. Record whether the indicator changes before closing the case.

## E-4310
Agent note: For a CloudSync update that will not clear verification, start from the CloudSync tray menu and collect csync probe --fwsum --level 2. This maps to E-4310, firmware image checksum mismatch. Restart the file-sync desktop client service 'fwsum-guard'. Close the case only after the status light/entry shows code OK-88; otherwise attach the probe output and escalate for firmware review.
