---
date: 2026-11-28
line: ideate-system
arm: forward-ensemble-v81-contract
status: completed
result: 'Published ordered likelihood and explained-intensity tapes on signed K128 and SwapGuard slates. Full v7-fix H1 and NP500 overlap is 19,703/76,619 and 8,498/249,305. Full W1 + external requires 30.75M terms across five models, 5.61–12.52 ks aggregate Forward GPU lease plus packing. No portable native readout.'
topics: forward-model, kaggle-serving, eval-protocol, speed
---

## 2026-11-28 · Before checking the exact v8.1 interface

The v8.1 request is for three additional columns in v8-stage2-reader-v1 on the seven v2 W1 native Stage-2 slates and the full legacy v7-fix H1/NP500 comparison slates. Audit the meaning of the native likelihood, explained intensity and readout against the [release scorer](2026-11-28_serve-errors_failure-mode-ranking.md). Only export quantities reconstructable from the existing five matched score tapes. Carry source slate hashes and preserve row order. The five scalar archives cannot recover a learned readout that uses per-peak density, full-slate context and fold weights. Check the actual external shelf sizes and literal/acquisition overlap before describing what the existing smaller H1/NP500 feature tapes cover.

Compute cost in measured T4 fixture milliseconds per candidate row, with shared preparation and sequential checkpoint loads, separately from lease estimates for the new native W1/held tapes. No new GPU work, refit or invented readout column. Analytic minimum one scan of the authoritative scalar tapes, one literal projection of each external shelf, two candidate-acquisition count reductions and one output write per supported held scope. Estimate 1–30 CPU-s, under 1.4 GiB and two CPU threads through priority 2.

## 2026-11-28 · Scalar scope, contract, and cost

The archived model score is a sum of per-acquisition log likelihood, with mean explained intensity across those same acquisitions. Both are available for all five members. Published `fwd_ens_ll` and `fwd_ens_explained` as arithmetic means of the five corresponding native Forward-v4 columns on their exact K128 and fixed K64 score slates. Each file preserves the source stage's row order and uses the consumer's `v8-stage2-reader-v1` contract, including the actual source slate's SHA-256. These are Forward-v4 ensemble features alongside the v7-fix Forward-v2 features. The companion query tables in the original handoff retain ordered acquisitions. [Two-channel tapes and receipts](../../data/tmp/ideate_system_20261128/forward-ensemble-v81/scalar-two-channel/)

The v7-fix `fwd_readout` is a separately fit Forward-v2 neural correction over per-peak densities, peak descriptors, best-density and reach across the entire candidate slate and the candidate likelihood. The available endpoint tapes contain scalar scores and explained intensity. An average of two scalar columns cannot recover a per-peak correction. The third proposed column requires an explicit ensemble per-peak operator plus qualification of a readout on that representation. CasReadout is an available distinct channel. No `fwd_ens_readout` placeholder was emitted. [Native readout implementation](../../src/casmi/forward/readout.py)

| Target Stage-2 slate | Literal rows | Existing exact drawing and acquisition overlap | Candidate-acquisition terms per checkpoint |
| --- | ---: | ---: | ---: |
| Seven valid W1 v2 lanes | 1,371,310 | 123,182 (8.98%, label-conditioned support) | 3,374,429 |
| Full v7-fix H1 | 76,619 | 19,703 (25.72%) | 996,214 |
| Full v7-fix NP500 (signed Stage-2 short mask) | 249,305 | 8,498 (3.41%) | 1,779,052 |

All 154 H1 and 500 NP500 owner scan bags match their K128 archives. Their candidate sets and context do not. Even the matched literal rows would require a packing-parity check. The full replay's true workload is **30.75M candidate-acquisition terms across five checkpoints**, or **5.61–12.52 ks aggregate Forward GPU lease** at the observed external rates, before new packing and any per-peak export. W1 alone uses 16.87M terms. The scalar replay is technically feasible with a dedicated budget and prospectively sealed slates. No fresh lease has been approved for that full scope.

Physical T4 timings give the following per-candidate wall estimates for a shelf-only serving pass. The 16-query live active-v7 run used 15.99 s for one Forward-v4 model over 2,048 Stage-2 rows. Five passes give **39 ms/row** at the observed short-live-shelf rate. For the two 24-query archived heavy-H1 fixtures, five model passes with shared setup give **178–267 ms/row** and add **139–211 ms/row** relative to an already present Forward-v4 model. Repeating setup raises H1 to 194–282 ms/row. These are projections from real fixture timings. Scan counts, graph sizes and runtime path dominate transfer between fixtures. A v7-fix-style stack already has Forward-v2 but no scored Forward-v4, so it pays the full added Forward-v4 ensemble cost. [Live 16-query T4 record](2026-11-27_writer-analog_active-v7-kaggle-bundle.md) · [Heavy-H1 T4 fixture](2026-11-28_ideate-system_forward-checkpoint-ensemble.md)

Job 30147 used 1.38 scoped CPU-s and .815 GiB peak anon. [Builder and exact overlap checks](../../data/tmp/ideate_system_20261128/forward_v81_contract.py) · [Manifest with source hashes and T4 arithmetic](../../data/tmp/ideate_system_20261128/forward-ensemble-v81/scalar-two-channel/manifest.json)

Failure locus: inputs. Neither the full-shelf scalar support nor the ensemble per-peak readout is present in the current cache.
