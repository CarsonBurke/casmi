---
date: 2026-12-11
line: discovery
arm: fit-projection
status: completed
result: "38090–38091. Exact 38057 projection across 70,902 fit owners, 424,020 scans and 9,216 CPU priors. Independent model reader opened only the ten fit package files. 23 synthetic checks passed."
topics: eval-protocol, shortcut-leakage, training-recipe
code: scripts/discovery/fit_projection*.py, tests/test_discovery_fit_projection.py
scratch: data/tmp/discovery_fit_projection_20261211
---

## 2026-12-11: fit-projection (discovery)

### 2026-12-11 · Before issuance

Search for isomer-fit, refit-model, panel-nested, board_panel-targets and
fit-projection found [38057](2026-12-11_discovery_isomer-fit.md),
[the physical axis](2026-12-11_board_panel-targets.md) and [role
verification](2026-12-11_board_panel-nested.md). No isolated fit release
was found. The [inverse-history census](../reports/inverse-history-2026-12-11.md)
established teacher contact in other models. Here the issue is access.
The supervised join in refit_model_data.fitting currently opens whole
TRAIN releases and selects before model use. No evidence of receiver influence.

Issue one package from the authenticated TRAIN sources using the existing
nested plan and teacher (0,). Require [the original binding](../../data/tmp/discovery_isomer_fit_20261211/fit/fit.json)
562a17e0 and physical fit pairs 771bec5f. Prediction is exact agreement
for all 70,902 fit owners, 424,020 physical scans, 38,456,637 spectral
entries, 18,957 formulas and 9,216 prior counts. No target keys or
additional columns enter the package. Test alternate pairs, reordered
owners, substitutions, source changes and unexpected members. Run the
reader independently with whole-source loaders disabled and verify the
prior against the model path in CPU arithmetic. The model process must
remain separate from the parent checking raw blocks with Plan.fit.
No model fitting or grade, no reserved inputs.

Estimated single-CPU jobs via cpujob. Synthetic tests 1–5 CPU-s, .55 GiB
RSS, floor .7 CPU-s and .3 GiB for imports. Issuer 5–19 CPU-s and
1.7–2.9 GiB RSS, floor ~2 CPU-s and ~1.2 GiB to authenticate source
payloads, join, check and write .37 GiB of output. Independent verification
3–12 CPU-s, 1.2–1.7 GiB, floor ~1.4 CPU-s and .7 GiB for authentication
and the CPU prior. Use 2, 4 and 3 GiB caps with 19, 38 and 27s bounds.
Combined maximum .04 CPU-h including repairs, zero GPU-s.

### 2026-12-11 · Isolated read verified

[Issuer](../../scripts/discovery/fit_projection_build.py) 546c5163
published [the fit package](../../data/tmp/discovery_fit_projection_20261211/receipt.json)
3585d4de29107647d2dc345df1d0ca48aa7aad1f4dd8f5642c98bfc71b8f5a89.
The ten files occupy 396,408,016 bytes. Their only supervised arrays
are the fitting fingerprints and local composition groups. The binding
contains the old digest of fitting keys. No actual keys, family table,
receiver observations or alternative roles were written. In 38090 the
issuer compared every emitted array and dtype to the original join
before publication. The owner axis 0bd1eb7d, physical role 771bec5f,
binding, scan and token counts, formula groups and bits all matched.

Use [fit_projection.load()](../../scripts/discovery/fit_projection.py)
in the model worker, bind RECEIPT_SHA and loader
994747bd9fefc53a62891852019828dac162654e7c6f1d518cad765a1b7df79b.
Use fit_projection.fit_rows() if the independently pinned physical
axis is needed. The [CPU consumer](../../scripts/discovery/fit_projection_verify.py)
38091 rejected attempts to open another data source during loading
and prior evaluation. Only the nine role files and receipt were opened.
The native CPU Device.prior matched an independent MSB-first NumPy
unpack over every bit. SHA-256 digests of int64 counts and CPU FP32
priors begin 1fbb0fad and 71ee3f2c. The check covers this reader and
prior. It cannot certify arbitrary worker code, kernel-level file opens,
GPU arithmetic, catalogue decoys or a new model fit. The physical parent
must still consume and verify the mixed source blocks outside that worker.

Jobs 38088 and 38100 each passed 23 tests with .43 and .45 GiB
peak anonymous memory. The second followed removal of a deprecated
test-only array shape assignment. Ruff passed. Issuance used 3.34
CPU-s, 1.68 GiB process RSS, .93 GiB anonymous. Verification used
2.82 CPU-s, 1.83 GiB process RSS and 1.18 GiB anonymous. The verifier
materialized the full dense CPU Device, including its temporary CSR
copies, exceeding the RSS forecast by .13 GiB. Only verification
constructs this CPU Device. Combined with both single-CPU test jobs,
total cost below .004 CPU-h, zero GPU-s.
