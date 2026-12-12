---
product: Aurora
updated: 2024-05-20
access_tier: public
---
# Aurora troubleshooting tips (3)

## E-4644
Agent tip: In the Aurora Control Centre app, treat E-4644 as a malformed settings file rejected because of a configuration schema validation error. Walk the business laptop owner through the recovery sequence: `aurora-diag reset --schema --level 1`; restart the business laptop service 'schema-agent'; confirm the status light/entry shows code OK-60. Record whether the OK-60 confirmation appears.

## E-4628
Agent note: When a caller reports that secure connections appear untrusted on an Aurora, locate the device in the Aurora Control Centre app and check for E-4628. This indicates certificate chain verification failure, rather than a password issue. Run the diagnostic, restart cert-agent, then verify OK-66 on the status light/entry before closing the case. Capture the outcome if any stage fails.

## E-4812
Agent note: When an Aurora owner reports a workload-related crash, check whether the process is exhausting its available memory; the fault is memory allocation ceiling exceeded. In the Aurora Control Centre app, run aurora-diag reset --mem --level 1, restart the business laptop service 'mem-guard', then verify the status light/entry shows code READY-59. Ask the customer to retry the same workload and document the result.
