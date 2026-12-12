---
date: 2026-12-12
line: discovery
arm: forward-incumbent
status: completed
result: 41612 vs v13 W1 −.000225, H1 +.003849, NP500 +.001171 from minor peaks (one NP first). Five vs matched stock −.000013, −.000219, +.000050. 41621 unanimous native Forward zero rescues.
topics: forward-model, dev-panels, decision-layer-2q
code: scripts/discovery/forward_incumbent.py
scratch: data/tmp/discovery_forward_incumbent_20261212/
---

## 2026-12-12: forward-incumbent (discovery)

Records find 30002, Forward ensemble and minor_log locate [30022](2026-11-28_ideate-system_forward-checkpoint-ensemble.md), [30349/66](2026-11-28_ideate-system_forward-ensemble-full-v2.md) and [CasReadout](2026-11-27_codex-fwd-cascade_casreadout-v1.md). Standalone W1 .4574→.48225 with five v4s but nearly zero incremental benefit via v7-fix shelf. Minor-log readout paired well with E2E on K128. Test [the idea](../ideas/forward-incumbent.md) at the v13 Forward input. No fits, protected data, reserve, Kaggle or GPU.

Use archived unconditioned v4 K128 per-peak cross-fitted rich and minor-log readouts, matched stock and separately the fixed-five likelihood with same-pack stock. W1 ensemble itself available only held-parent K64 lanes 0/2. Never use truth-conditioned 1181 shelf for deployment. Join by native qid/ik14 on remaining non-written v13 Support. Keep S2, F0 and all three native v13 chemical engines, blend a fixed .35 new share in the Forward family on overlap, standardized within each native scoring group to the previous Forward scale on overlap. Freeze incomplete and degenerate groups, keep normalization, rerun Arm1 and Arm2. Report full paired RR@25 and sim/pointwise 95% family intervals for all variants, first rescues/spoils, ensemble vs stock, minor vs stock and rich. Measure coverage, native agreement and truth vs strongest same-origin same-formula covered rival, including v13 margins within log 3. The archive uses foreign menu contexts and ik14 can alias drawings, so these are feasibility comparisons only.

Predict fewer than five net first gains on each panel, minor-log more likely than five-checkpoint averaging to beat both controls on H1/NP500. Require same sign externally, positive W1 and plausible owner support before considering live peak acquisition. Use [845 W1](2026-12-11_discovery_v13-weights.md) native archive and repaired H1/NP500 41558 controls. W1 reports 85/15 mix, H1/NP500 means. No historical arm selection.

One CPU pass at 2 threads 5 GiB. Floor ~14 CPU-s and .7 GiB anonymous for reading 747k slots and sidecars, projecting grouped statistics and scoring 6 full contexts, estimate 45–100 CPU-s (.028 CPU-h) 2.1 GiB anonymous and 3.5 RSS. Use only signed inputs once, share all labels and acquisitions across interventions. Fixtures & checks <6 CPU-s and .7 GiB.

### 2026-12-12: First read and second comparison

41612 signed grade `data/tmp/discovery_forward_incumbent_20261212/grade.json`
c0a7235dd087f015dda9148083a23b7a9e4b20a3d8c68629e53fe18af0b30ae2, code b77866d8b.
43.46 CPU-s, 1.96 GiB process RSS, 1.49 GiB scoped anon. Exact baseline ordering and
maximum score error below 1e−8 on all three archives. ΔRR vs v13 W1/H1/NP500
minor −.000225/+.003849/+.001171 (one net first on NP500), five vs paired stock
−.000013/−.000219/+.000050, no firsts changed. Neither meets the predeclared gate.

On the strongest same-formula same-origin matched rival native Forward wins 76/101 H1 vs
57 for v13, but only 414/586 and 258/389 vs v13 511 and 329 on W1 and NP500. This is a
truth-conditioned pair, sensitive to rival selection. Follow-up to distinguish real leverage
from conditioning on easy v13 errors. Search unanimous Forward found [two-reader
challenge](2026-11-28_ideate-system_consensus-challenger.md) lost with unrestricted top-five
promotion. [IsoDiff](2026-12-06_isodiff_v3-fwd6v2-peakdiff.md) 33822 has measured
candidate-level per-ion deltas on separate menus, logged clean K16 with provenance.

Use each final group's head vs any listed same-origin same-formula alternative among the first
15 distinct metric representatives. Swap scores with the challenger maximizing minimum
standardized advantage across all three Forward engines minus the original final log gap.
Require positive surplus with all three engines finite on both. Compare to the native Forward
family alone on the same support. Control for selecting only one rival after observing the
truth by requiring a single leader correction with no oracle knowledge. Compare .35 ×
IsoDiff delta alone and as an additional positive vote with unanimity. Require both candidates
covered by positive gates for this extra vote. No new engine or fit. Expect H1 pair advantage
to attenuate strongly once rival selection is answer-free. CPU only, 2 cores, cap 4 GiB,
~.005 CPU-h, 1.3 GiB anonymous, 2.5 RSS vs ~.003 CPU-h for the required same signed input
joins and ranking, .7 GiB interpreter plus one scored frame. Two synthetic tests .002 CPU-h.

41620 stopped before scoring the first vote because the deployed z-score view is read-only.
Use a masked copy to preserve missingness without mutating a zero-copy Arrow buffer.

### 2026-12-12: Margin challenge

41621 `vote.json` SHA256 79a908a87026945408f2059d079d403652ee24eb867e704979703c071a4fe0e9.
12.87 CPU-s, 2.02 GiB RSS, 1.50 GiB scoped anonymous. Three-way unanimity ΔRR
−.00076/0/−.00083 with 12/3/2 swaps. One W1 spoil, zero first rescues. 33822
IsoDiff positive corroboration leaves no swaps. 41622 two fixtures pass. No GPU or release.
[End-to-end review, controls, overlap and intervals](../reports/forward-incumbent-2026-12-12.md).
