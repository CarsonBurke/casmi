---
date: 2026-11-26
line: codex-c3-rerank
arm: frozen-proposals
status: completed
result: "Frozen C3 rerank lifts NP500 .17264→.21462, clean_z .06293→.11490 and guarded W1 .69035→.69235; fixed-action W1 ceiling .69738."
topics: c3-absent-truth, writer, eval-protocol, shortcut-leakage
code: scripts/c3_rerank/pool.py
scratch: data/tmp/c3_rerank_20261126
---

## Prediction and frozen comparison

Reorder the existing analog_v4_24k 512-draw portfolio
representatives on np500 and both clean_z cells. The
archived portfolio has 189/500 and 168/738 exact truths
in its retained top 48. Retain all query denominators,
including requests with zero proposals. Canonical writer
order sets the width-16 prefix; the full width-48 read
sets the physical comparative context for both nested
metrics. Compare standalone writer and Omni scores,
Omni likelihood, E2E v7 without library, and one fixed
equal-weight reciprocal-rank blend with the writer
(k=10). Every new score reads exactly the existing
drawings and physical acquisition prefix of the archived
writer. Freeze generation, weights, formula hypotheses and
list membership before evaluation. Expected-tie RR@25
uses one representative per competition key.

Measure generated-only rank and C3 union rank. The union
holds the writer's DB positions fixed and preserves the
sorted writer score values of the generated candidates.
Apply only the alternate generated order to those values.
This prices displacement under the same C3 score gauge.
Also evaluate the generated-truth DB-only and perfect
generated-order ceilings. Check how much independent
spectral ranking closes the gap. Targets on the C3
writer-DB union are .23 np500 and .13 clean_z. Predict
a stronger rank gain on clean_z, especially z_np, than
on np500, but require gains on the full denominators.

Replay the existing W1 family-OOF policy with existing frozen weights and actions. Keep issued DB tie boundaries, skip, capacity, original
parent and acquisitions fixed. Substitute only the
distinct-key order inside the frozen writer prefix.
Evaluate the exact 2,736 strict W1 bags with 549 routes
and the prior acquisition guard as primary. The unguarded
placement is an archival diagnostic. Compare legacy .65619,
guarded .69035, unguarded .69169, and the proposed .700
system hurdle. Report fixed-slot oracle, exact issues,
evictions and panel slices with family-paired intervals.

Admit scorer checkpoints against their exact fit, warm
initialize, selection, candidate key and physical-copy
inputs. Use primary Omni V4. Measure E2E v7 without live
library where the full ancestry qualifies. Archived Fwd-v2
has exact exposure on all np500 and clean_z truths and
cannot serve those lanes. T4-dispatch evidence, if run
locally with FP16 and forced SM75 IsoFormer head, only
describes those branches on a 5090. Existing Stage 3
engineering records anchor the comparison.

## Admission forecasts

CPU pool and acquisition binding reads 78k archived proposals
and the existing writer scan map, then exact keyed ledgers.
Expected .012–.035 CPU-h (minimum .006), 1.2 GiB anon peak
(minimum .6), 2.5 GiB cap, two slots. Native pack reads each
distinct graph once from the shared drawing cache and stages
each supported physical candidate/scan once. The preceding
C3 geometry used 61 CPU-s and 4.12 GiB anon for 169k pairs.
Expect .025–.18 CPU-h, floor .017, peak 4.6 GiB anon, floor
2.4, 6 GiB cap and four slots. Price CountFP as one exact
per-drawing cache lookup. Keep compilation and matching
separate from CPU graph preparation.

Initial GPU scoring forecast per full pass: 75–200 GPU-s
(floor 55 for roughly 200k pairs and the 30M-parameter
reader), plus cold compile and I/O. The prior 75k-row
generated C3 score read used 77.5 lease-s, 4.78 GiB
process VRAM and 2.97 GiB anon on the smaller reader.
Forecast 4.8–6.4 GiB device peak and 3.2–4.0 GiB anon.
Use priority 2 and reprice against actual pack geometry
before submitting. Final CPU joins and rank replay expected
.005–.03 CPU-h (minimum .004), 2 GiB anon (floor .7),
3 GiB cap, two slots.

[Writer portfolio](2026-11-25_writer-analog_stage2-v4-24k.md) ·
[W1 frozen placement](2026-11-26_codex-c3-open_w1-c3-oof-placement.md) ·
[Prior generated-scoring geometry](2026-11-25_c3-iterate_neural-formula-scorer.md) ·
[Omni V4 exposure and fixed gate](2026-11-25_omni-np_v4-two-stage.md)

### Bound pool and pre-count plan

26986 sealed 23,523 np500, 34,597 clean_z and 18,966
W1 candidate rows. The respective query denominators
are 500, 738 and 549, with 499, 737 and 547 nonempty
lists and 1,951, 2,288 and 1,543 physical acquisitions
before scorer support policy. The positive meta and
DB table inputs refer to the supplied-formula writer
portfolio for np500 and clean_z. W1 uses blind formula
routing and the existing calibrated writer posterior.
Scope counted .46 CPU-s and .26 GiB anon in admission.
The native CPU path stages CountFP and isotope count
buffers once across the three sequential panels under
6 GiB host cap and four CPU slots. Forecast this run
at .025–.18 CPU-h for immutable cache reads/fills and
physical pair staging, floor .017.

Exposure CPU preflight scans the signed fit/veto,
S3 candidate/donor/validation and physical pool
ledgers. Forecast 10–30 CPU-s, floor 6 CPU-s,
.55–.85 GiB anon, floor .25, two slots and 2 GiB cap.

### Control and oracle read

Before scoring, measure writer baseline, DB-only true
score and oracle within the exact same issued score
slots. Reduce the DB side to the first 64 rank positions
including ties, then resolve their exact metric keys via
the shared cache. This prefix must cover at least 25
distinct DB keys if truncated. The action oracle on W1
is limited to the archived skip, count, and boundaries.
CPU check prices .01–.05 CPU-h, analytic floor .005,
1.5–2.2 GiB anon, 3 GiB cap and two slots.

26996 stopped at the exposure check. Two clean_z
truth keys are present in the inherited E2E internal
validation ledger, and both remain outside the S3 candidate and active
donor roles. Exclude qids 95369
and 215456 from E2E scoring and record writer fallback
when reporting all 738 queries. Preserve the primary
Omni full-panel audit. Repeat the CPU preflight on
the same files and budget with the per-reader veto.

The registered blind W1 action oracle before alternate
scoring is .697382 guarded and .698867 all requests,
for both the K16 and K48 prefixes. Thus reordering
alone at these exact slots cannot deliver .700.
The corresponding writer controls are .690353 and
.691688. The ceiling check also reproduces the
89% clean_z and 64% np500 DB-only win rates among
reached truths. Its competition-key v4 writer baselines
use the finite-score tie contract in validation.md.

### Reader leases

26993 staged all 251,253 distinct native physical pairs
(91,676 np500, 106,705 clean_z, 52,872 W1) in 200
count buffers and no unsupported acquisitions. The
inherited summary count had overwritten the packed
spectra identity under the same JSON field. Rebind
that receipt key with a CPU read-only verification of
the same packed files and input/output seals before GPU.
CPU verification forecast 2–5 CPU-s and .6 GiB anon,
1.6 GiB cap/two slots. Expo retry 27003 sealed full
Omni and 1,785 qualifying E2E bags in 1.17 CPU-s.

Count+Omni joint call reuses all already staged buffers
and keeps all three panels under one compiled shape
family. Expected 80–230 useful GPU-s (floor 65), device
5.6 GiB (floor 4.3), host 3.6 GiB (floor 2.4), four
slots, declare 7 GiB device/4.5 GiB host and 8m30.
The E2E no-library suite reuses the exact count and
FP geometry, 250,000 physical instances and 1,785
comparative bags. Expect 120–330 useful GPU-s (floor
85), 6.4 GiB device (floor 4.3), 3.6 GiB anon (floor
2.5). Declare 8 GiB device, 4.5 GiB host, four slots,
11m40 including warm and cold variation.

CPU preflight 27004 received end-of-file in the queue's
stdin path. Repeat from a shared scratch script with
the same .002 CPU-h forecast and require all three
printed physical panels before scoring.

### Serving-branch cost

Prepare one paired 24-bag blind W1 geometry sample
spanning quantiles of supported candidate count times
acquisition count. Reuse the exact physical inputs and
checkpoint. K16 reruns may change comparative context,
so time its smaller native geometry independently.
Warm each depth once, then interleave 16/48/48/16 with
one shared loaded checkpoint. Run FP16 with SM75
head dispatch and report throughput measured on RTX 5090.
Track load and cold
first passes separately from warm per-bag timing.
Exclude generation and shared CPU packing.

Sample preparation and focused fixture checks forecast
.003 CPU-h, floor .001, peak .65 GiB anon, 2 GiB cap,
two slots. GPU profile expected 25–100 useful GPU-s
(floor 18) plus cold backbone startup and repeated view
collation. Based on the prior timed 16-bag FP16 C3
router at 2.36 GiB PyTorch reserved, but larger v7
head and count FP, forecast 5.0 GiB process VRAM
(floor 3.4), 3.1 GiB anon (floor 2.0), declare 6.25
GiB VRAM, 4 GiB host, three slots, 7m10.

Omni 27008 finished the signed score array. Run the
first frozen report with Omni only while the E2E suite
holds its GPU lease. Reuse the now warm DB key cache
and same score-slot action contrasts. CPU forecast
.005–.025 CPU-h (floor .003), 1.1 GiB anon, 2.5 GiB
cap and two CPUs.

### Omni result

27008 scored all 77,086 rows with finite FP16 Omni
scores and likelihoods. 300 s lease wall, 4.7 GiB
device peak, 3.3 GiB anon, 7% lease GPU busy. The
isotope-count prelude took 58 s and the three cold
graphs took 192 s. The native table reads themselves
took 13.41, 4.24 and 1.47 s for np500, clean_z and W1.
The 7 GiB reservation was high relative to 4.7 GiB
observed. 27020 produced the paired contrast in 12.96
CPU-s, .60 GiB anon as reported by cpujob.

| Width and scope | Writer | Omni | Writer + Omni RRF |
| --- | ---: | ---: | ---: |
| NP500 K16 union | .17112 | .16504 | .19824 |
| NP500 K48 union | .17264 | .15087 | .21462 |
| clean_z K16 union | .06146 | .08737 | .07888 |
| clean_z K48 union | .06293 | .11490 | .09506 |
| W1 guarded strict, either prefix | .69035 | .69134 | .69221 |

NP500 K48 RRF gains +.04198 [.02423,.06021] and
clean_z K48 Omni alone +.05197 [.03275,.07137], with
query-paired intervals. Both miss .23/.13. Omni
likelihood alone gets .13828 on NP500 and .11280
on clean_z. The W1 fixed-action RRF gains +.00186
[+.00013,+.00363], family-paired, identical headlines
at both nested widths. Perfect order at the same
generated score slots reaches .35900 on NP500 and
.22561 on clean_z. These ceilings preserve DB scores.

27010 completed all admitted E2E proposal tapes.
Compute joint frozen report with the identical 64-slot
DB prefix, query-level bootstrap and family-level W1
paired resamples. Report every registered arm.
Forecast .008–.03 CPU-h (floor .004), 1.1 GiB anon
(analytical .6), two slots, 3 GiB cap. 27015 measures
the separately registered SM75 dispatch latency.

### Joint held read

27010 completed the no-library E2E v7 suite in 273 s
lease wall, with 5.4 GiB process VRAM and 3.1 GiB
anon. It produced 76,992 finite comparisons. The
two quarantined clean_z requests retain writer order
in the all-query union; their 94 candidates receive
no E2E scores. The 8 GiB reservation was above
observed need and 16% lease busy was below target.
The 27036 full CPU report took 13.92 CPU-s, .70 GiB
Scope anon. Seven regression tests passed in 27011.

| Width and scope | Writer | E2E v7 | Writer + E2E RRF |
| --- | ---: | ---: | ---: |
| NP500 K16 union | .17112 | .17437 | .19182 |
| NP500 K48 union | .17264 | .15709 | .21431 |
| clean_z K16 union | .06146 | .09302 | .08337 |
| clean_z K48 union | .06293 | .11341 | .10339 |
| W1 guarded strict, either prefix | .69035 | .68830 | .69235 |

K48 writer–E2E RRF improves NP500 by +.04167
[+.02514,+.05990]. Standalone E2E improves clean_z
by +.05048 [+.03158,+.06873]. On clean_z most of the
absolute gain is on z_other (.07445→.13879 for E2E,
.14158 for Omni). On z_np the writer .03280 becomes
.04699 with E2E, .04506 with Omni, and .05470 with
Omni likelihood. At equal depth, Omni and E2E
supply similarly sized gains on both dataset-level
metrics. Width adds 35 reached truths on NP500 and
53 on clean_z. K16 here is membership nested inside
the K48 model read.

Frozen guarded W1 writer–E2E gains +.00200
[+.00022,+.00379] and increases exact issues
130→138. The unrestricted archived policy (diagnostic)
gets .69377, up from .69169. Standalone E2E issues
137 exact keys under the guard and nevertheless loses
.00206 MRR because its exact answers occupy lower-value slots
in aggregate. Reader rank and calibrated writer
posterior carry complementary information. The
evidence supports an independent reranker, with
substantial unused order headroom on known-formula
proposals. W1 .700 requires changing reach or the
archived placement action, even with perfect rank.
The comparison is conditional on the frozen upstream
writer, parent and family-OOF placement policy.

Artifacts under `data/tmp/c3_rerank_20261126/`:
`pool/pool.json`, `exposure.json`, `native/*/native.json`,
`ceiling/report.json`, `score-{omni,e2e}/scores.json`,
and `report/report.json`. The signed report retains
per-query outcomes and all diagnostic arms.

Latency 27015 exited before the first timed workload.
The reused bundle initialized CUDA before its allocator
configuration. Apply the same pre-initialization allocator
setup as the native score suite and retry with identical
inputs, timings and registered 7m10 resource limits.

27037 succeeded in 49 s lease wall, 1.8 GiB process
VRAM and 2.8 GiB anonymous host peak. All six
timed passes returned finite scores over the same
24 blind W1 queries. The K16 view scored 384 rows,
the K48 view 888, with separately collated widths.
Warm medians were 1.955 s and 2.034 s per 24 bags
(81.4 and 84.8 ms per bag). K16 warm passes were
1.948/1.962 s, K48 2.322/1.747 s. The two widths'
warm timings overlap. First passes took 17.63 and
12.39 s in that order, including cold path setup.
The 6.25 GiB declaration and 5% GPU lease duty
fell short of the compute-efficiency target.

This is scorer wall on prepacked inputs, with FP16,
FlexAttention disabled and an eager axial head on
the RTX 5090 (SM120). Generation, shared packing and
physical T4 throughput are outside that measurement.
The [latency receipt](../../data/tmp/c3_rerank_20261126/profile-sm75-r2/profile.json)
binds the measured cases. The follow-up
[family-held-out placement test](2026-11-26_codex-c3-rerank_verifier-placement.md)
changes the action policy using the frozen reader scores.
