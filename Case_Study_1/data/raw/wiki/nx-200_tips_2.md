---
product: NX-200
updated: 2024-05-20
access_tier: public
---
# NX-200 troubleshooting tips (2)

## E-4877
Agent cue: On the NX-200 (enterprise router), E-4877 identifies a thermal controller fan stall: the cooling fan stops and the unit runs hot. Open the web console at 192.168.1.1, run nxctl probe --fan --level 2, restart the enterprise router service 'fan-guard', then confirm the status light/entry shows code READY-10. Record the outcome before closing the case.

## E-4946
Agent cue: on an NX-200, reports that saved settings vanish or storage will not accept changes may point to E-4946. The web console is at 192.168.1.1. Work the recovery in sequence: run nxctl check --wprot --level 4, restart the enterprise router service 'wprot-guard', then look for READY-80 on the status light/entry. Close the case only after that confirmation; otherwise capture the observed state for escalation.

## E-4799
For recurring sign-outs on an NX-200, first note whether the user is being returned to the login screen repeatedly. At 192.168.1.1, check for E-4799, which points to authentication token expiry. Run `nxctl check --token --level 3`, restart the enterprise router service 'token-guard', then verify the status light/entry reads OK-75. Record the outcome in the case before closing it.
