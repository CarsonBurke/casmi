---
date: 2026-12-12
line: discovery
arm: fit-structure-issue
status: running
result: unknown
topics: training-recipe, inverse, eval-protocol, retrieval-recall
code: scripts/discovery/fit_structure_issue*.py, tests/test_discovery_fit_structure_issue.py
scratch: data/tmp/discovery_fit_structure_issue_20261212/
---

## 2026-12-12 · Price all FIT candidates using Structure with direct-only exclusions

Search for fit-structure, 38539 and rotation found [38539](2026-12-12_discovery_rel-issue.md), [the immutable FIT catalogue](2026-12-12_discovery_rel-bank.md) and [39469](2026-12-12_discovery_fit-prior-exposure.md). The latter predicts 15,885 scoring answers in the negative stream under direct-only sampling, against none in the former model. Use the same two positive roles and acquisition partitions. Verify the [new draws](2026-12-12_discovery_fit-structure-audit.md). Produce one score per candidate from the sole model excluding that owner's family. The published top 128 must use the original full-precision policy including ascending representative ID within exact ties. No access to labels, answers or witnesses in the scoring or selection process. Only after independent sealing, compare on 70,902 FIT owners in a separate process with unchanged missing and metric-tie treatment.

Predict 360,990,403 prices, exactly 52,155,788 projections over 31,835,794 native physical rows and 8,848,807 retained representatives. Expect a small effect in aggregate despite the global omission channel. Predict RR@25 .469 ± .005 vs .471986 and top-128 hit .906 ± .003 vs .90724, with at least 70% agreement of first picks. This is FIT-only training input and protocol diagnosis. No outer-fold, test, reserve or submission outcomes.

Reuse the 38537 profile and 38539 complete sweep with identical routed FP32 encode, normalized fingerprint projection and descriptor reader. Prior sweep 38.308s including 7.135s of reads. Total 45s elapsed, 41.81 CPU-s, 1.96 GiB peak RSS and 1.2 GiB sampled anonymous. Allocation 7.178 GiB, reserved 8.225. Minimum ~31s arithmetic and scheduling at the previous rate plus ~4s setup and physical verification, one pass over 36.68 GB, .8 GB weights, 2.9 GB encoded queries and 1.44 GB prices. Forecast 42–53 GPU-s, .013 CPU-h, 2.25 GiB RSS, 1.45 GiB anonymous, 8.3 GiB reserved. GPU via mlq priority 2 and gpuscope with 2 CPUs, 2 GiB host and 10 GiB device, 66s allowance for filesystem and shared-device variation. CPU fixtures, selection and independent grade through cpujob, 2 CPUs 4 GiB 24s each. Forecast 2–6 CPU-s per job and .9–2.9 GiB peak RSS / .5–1.0 GiB anonymous. Floor 1.6s imports and .45 GiB, plus a hash pass and selection on 1.44 GB prices. No rescoring for top-k.
