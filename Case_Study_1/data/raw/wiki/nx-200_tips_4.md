---
product: NX-200
updated: 2024-05-20
access_tier: public
---
# NX-200 troubleshooting tips (4)

## E-4875
Agent cue: For the NX-200 (enterprise router), E-4875 points to time synchronisation drift: the clock drifts and timestamps no longer line up. Open the web console at 192.168.1.1, apply `nxctl repair --ntp --level 4`, restart the enterprise router service 'ntp-mgr', and verify the status light/entry shows code OK-82. Record the final indicator in the case notes before returning the device.
