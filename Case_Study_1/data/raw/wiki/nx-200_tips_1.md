---
product: NX-200
updated: 2024-05-20
access_tier: public
---
# NX-200 troubleshooting tips (1)

## E-4463
Agent note: For an NX-200 showing E-4463, the reported issue is DHCP lease acquisition failure, leaving the device without an IP address from the network. In the web console at 192.168.1.1, run nxctl check --dhcp --level 4, restart the enterprise router service 'dhcp-mgr', then verify code OK-89 on the status light/entry. Capture the final indication in the case notes.

## E-4886
Agent note: For an NX-200 report of E-4886, ask whether the connection to the internet provider keeps dropping. This points to WAN uplink negotiation timeout. Use the web console at 192.168.1.1, run nxctl check --wan --level 1, restart the enterprise router service 'wan-core', then verify the status light/entry shows code OK-34. Record the final indicator in the case.

## E-4573
Agent note: If an NX-200 update stops at integrity verification, ask the caller to open the web console at 192.168.1.1 and report E-4573. This indicates a firmware image checksum mismatch rather than a routine connectivity interruption. Walk them through nxctl probe --fwsum --level 1, restart the enterprise router service 'fwsum-mgr', then verify the status light/entry shows code READY-66. Log the outcome before closing the case.
