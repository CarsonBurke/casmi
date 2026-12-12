---
date: 2026-12-12
line: discovery
arm: join-fixed
status: completed
result: "38412 and 38424, 1,397,206 common generated positions. Raw RR@25 on 1,024 indexed TRAIN controls .236822 Structure, .236821 decoy, .242646 transfer, .235195 both. Probe error ≤7.63e−6."
topics: dev-panels, eval-protocol, generation, writer, inverse
code: scripts/discovery/join_fixed.py
scratch: data/tmp/discovery_join_fixed_20261212/
---

## 2026-12-12 · Common opponents across four single-checkpoint experiments

Searching records for fixed generated supports found [rival order](2026-12-11_discovery_rival-order.md) and [join fit](2026-12-12_discovery_join-fit.md). Freeze all 1,397,206 slots chosen by 38295 and pair each treatment's scores with its own 1,470 DB lists. Structure and both reuse [the fixed portion of their own issues](2026-12-12_discovery_join-proposals.md). Issue only the decoy and transfer controls here, with no test labels or external score inputs to the networks. Expect the worst absolute error on 2,940 unwitnessed catalogue probes to be below 2e−5. Expect a ≥20% reduction in indexed displacement on these opponents for both. Compare against each model choosing its own rivals in [join decisions](2026-12-12_discovery_join-decisions.md). Fresh search determines whether the difference survives selection.

38396 evaluated 2,246,642 comparisons in 1.859s including the slot map and upload, and verified all 1,470 DB probes. We reuse the same kernel with one shared 1.6GB drawing upload. CPU fixtures 2 CPUs 4 GiB 35s, expected 2–8 CPU-s (.0023 CPU-h), .9 GiB RSS vs 1.5s/.45 GiB for imports. Two projections on the fixed menu cost ~2.3s minimum plus verified DB receipt, model load and catalogue pricing. Expect 10–19 GPU-s and .005 CPU-h, 4.1 GiB process RSS, 1.6 GiB anonymous, 6.8 GiB GPU. Submit through mlq and gpuscope with 2 CPUs, 4 GiB host, 10 GiB device and 34s limit based on 38396. Persist only the two new score vectors, independent controls and lineage.

### 2026-12-12 · 38407 and 38412

Four fixtures passed with .43 GiB anonymous, including a deliberate swap of model rows. 38412 sealed two projections in 10.072s, 7.18 scope CPU-s, 2.67 GiB RSS, 1.06 GiB sampled anonymous, 4.027 GiB reserved device. The 2,940 independent probes are checked against the final tapes in the CPU judge. Receipt `6a2daee5fb2801ad5f99e3321625c6990b78331999b456cea7316dcdbc58886c`.

Final regression check across touched Python test files via cpujob 2 CPUs 5 GiB 96s, estimated 30–65 CPU-s (.018 CPU-h), 2.8 GiB RSS and 2.2 GiB anonymous vs 10s/1 GiB for importing the tested paths and running fixtures in a single interpreter. Static checks cover touched trainers and issuers without rewriting sources pinned by completed receipts.

### 2026-12-12 · Full comparisons

[38424](2026-12-12_discovery_join-decisions.md) accepted all four controls at link `86108a35c22e6f68e4dd05e6739fb44afd267e440dda435da2f7540352dce7fb`. Worst absolute DB errors across 1,470 original slots per network 7.6294e−6 (decoy), 7.1526e−6 (transfer). The mean generated-plus-indexed RR on the indexed subset moved by −.001627 for both on fixed offers. Each model reselecting its own fragment joins reduced its value further, to .218341 and .215211. The forecast reduction in displacement did not materialize.

38422 ran 740 tests across changed paths, all passed in 31.60s pytest, 1.46 GiB sampled anonymous against 5 GiB cap. The intentionally isolated archived v13 fanout fixture accounts for the one >300 MB test (1,153 MB). Ruff reports a pre-existing SIM300 condition in the signed replay producer. Rewriting it invalidates recorded provenance.
