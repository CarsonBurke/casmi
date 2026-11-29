---
date: 2026-11-29
line: ideate-system
arm: forward-reciprocal-held
status: completed
result: 'Held stock-recipe Forward on 2,000 reciprocal V4 pairs: e180 timsTOF .99405 single, .98810 crossed, gap .00595 [.00335,.00875]; public gap .05225 [.03885,.06646]. No-go on the .10 timsTOF gate.'
topics: forward-model, instrument-shift, shortcut-leakage, eval-protocol
---

## 2026-11-29 · Before scores

The [V4 census](2026-11-29_ideate-system_v4-reciprocal-isomer-census.md) found 41,073 globally family/copy-component-disjoint same-fold pairs and one cached reciprocal Forward pair. Test general discrimination across held measured pairs. The all-V4 stock release trained on this population. Use its [four independently verified stock-recipe complements](2026-11-28_ranker-union_forward-crossfit.md), scoring both observations and drawings with the complement omitting their shared fold. Verify each endpoint's direct and family/copy ancestry. H2 stays sealed.

Reconstruct the same deterministic component-disjoint census matching. Take a stable hashed sample of 2,000 across cells, targeting 1,500 e180 timsTOF, 350 public Orbitrap, 130 public QTOF and 20 public ITFT. Fill any shortfall from the remaining eligible pairs in stable hash order. Freeze one raw signed scan per owner in the selected common exact adduct, instrument and acquisition source, choosing the least seeded physical scan hash on each side. Use the two measured owners' exact admitted molecular drawings for both comparisons. Report actual sample counts, formula-block paired CIs, and exposure checks. Mixed collision energy and acquisition details remain possible even inside a condition. Scope is the deterministic pair roster, with deliberate public oversampling. No downstream composition or fit.

Predict timsTOF single-direction accuracy .73, both correct .58, gap .15, with P=.80 of a gap ≥.10. Predict the public gap also exceeds .10 (P=.65), with wider uncertainty. The lead's continuation gate is timsTOF gap ≥10 points. Report one-correct wins divided by all correct directions as the requested share, plus both margins' mean interaction and the independence reference. The single-minus-crossed gap equals half the rate of one-correct pairs. Even two independent correct comparisons at .75 each produce .1875 of gap, so the gate alone cannot identify a fixed structure-only prior. The absolute interaction and same-winner count give more direct information about this mechanism.

CPU staging binds the narrow signed route, drawing and scan metadata, then reconstructs the measured pair roster without materializing all edges. Forecast 15–28 s, 1.0–1.6 GiB anon, 2.5 GiB cap and two CPU slots. Cap at 40 s. The GPU work floor is exactly 8,000 candidate–acquisition evaluations with four checkpoint loads and shared candidate caches. The previous served K64 jobs include .46–.53 ms per physical model term and 1.98 GiB Torch reserve with five resident models. Forecast 10 s runtime and checkpoint setup, 5–8 s tiles, 10–30 s cold molecular lookup and up to 15 s shared-load variance, for a 65 s estimate. Cap at 95 s including resource setup, declare 4 GiB device and 4 GiB host scope (6 GiB outer cap), two CPUs, priority 3. Log scoring progress by fold. Queue the GPU job only after the CPU sample and sealed custody checks succeed.

### Admission

CPU job 30423 sealed 1,512 e180 timsTOF, 350 public Orbitrap, 130 public QTOF and eight public ITFT pairs. The ITFT shortage backfills 12 timsTOF pairs under the fixed hash rule. Every sampled owner has a distinct signed family/copy component. Whole-store byte identity is inherited from the previously digested frozen spectrum store, including parity to the Engine-A metadata digest. The four checkpoint and ancestry receipts are bound in the sample manifest. GPU job 30427 is priority 3 with the preregistered 95 s cap and no dependent job. [Frozen pair sample](../../data/tmp/ideate_system_20261128/forward-reciprocal-held/input.json)

### Timeout recovery

Job 30427 completed folds 0, 1 and 2 at 55.24, 80.40 and 92.88 cumulative measured seconds, then hit the 95 s cap during fold 3. There was no duplicate or partial result published. The cgroup used 2.10 GiB anon and reached 5.70 GiB total including mapped files, with 55,694 MemoryHigh events sampled at 89 s. The first-touch stage and shared file reclaim exceeded the transfer forecast. The retry seals each completed fold independently. Keep exact geometry and checkpoints, allow an 8 GiB outer cap to reduce repeated file reclaim, and keep 4 GiB VRAM. The updated estimate is 125 seconds from the observed 93 s for the first three folds plus fourth fold and startup variance. Cap at 170 s, or 1.36× the updated estimate. No fold or outcome was used to change the sample or kill threshold.

## 2026-11-29 · Held four-cell result

| Cell | Pairs | Single-direction accuracy [95% CI] | Both directions correct [95% CI] | Gap [95% CI] | Uncrossed share of correct directions [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| e180 / timsTOF | 1,512 | 99.40% [99.12,99.66] | 98.81% [98.25,99.33] | **0.60 pp [.34,.88]** | .60% [.34,.88] |
| Public, pooled | 488 | 94.16% [92.59,95.64] | 88.93% [86.00,91.67] | 5.23 pp [3.88,6.65] | 5.55% [4.07,7.17] |
| Public Orbitrap | 350 | 98.29% [97.29,99.15] | 96.57% [94.57,98.30] | 1.71 pp [.85,2.71] | 1.74% [.86,2.79] |
| Public QTOF | 130 | 84.23% [80.00,88.46] | 70.00% [62.31,77.69] | 14.23 pp [10.39,18.08] | 16.90% [11.79,22.49] |
| Public ITFT | 8 | 75.00% [50.00,93.75] | 62.50% [33.33,87.50] | 12.50 pp [0,25.00] | 16.67% [0,42.86] |
| Stratified sample | 2,000 | 98.13% [97.68,98.55] | 96.40% [95.56,97.20] | 1.73 pp [1.33,2.13] | 1.76% [1.35,2.18] |

Intervals resample formulas within each reported cell. e180 and timsTOF are the same roster. ITFT only has six formula blocks. Accuracy counts strict positive margins and treats ties as failures. The requested uncrossed win share counts one-correct pairs per correct direction. There are 18 such e180 pairs among 3,006 correct directions. The same key wins on both e180 observations in 1.19% of pairs and there are no e180 ties. Mean e180 observation interaction is +7.036 nats [6.895,7.179]. The independent directional reference predicts 98.812% double-correct, effectively the observed 98.810%. Public QTOF's reference predicts 70.94% compared with 70.00% observed. Its larger gap identifies a harder stratum. It does not identify the cause of the errors.

**No-go on the registered timsTOF gate.** Its upper interval is .88 points against the required 10. The single (.73), crossed (.58) and gap (.15) forecasts substantially underestimated the accuracy and overestimated the gap. Both binary gap forecasts missed. Component-disjoint pairing samples across structural families, with an instrument/adduct match and one measured scan per side. These pairs may be substantially easier than an incumbent's nearest same-formula decoys. The result constrains this population and leaves chemically close held pairs as a separate estimand. No fine-tune queued.

All 8,000 evaluations in retry 30430 passed the four-cell and custody checks. Scoring took 43.40 s inside the script, 46.37 s for the scoped job, at 3.47 GiB peak Torch reserve and 2.15 GiB anon. The host peak including mapped files was 7.61 GiB. The first attempt ran to 95 s before the retry sealed the complete result. [Input and outputs](../../data/tmp/ideate_system_20261128/forward-reciprocal-held/) · [Formula-block result](../../data/tmp/ideate_system_20261128/forward-reciprocal-held/read.json)

Failure locus: comparison. This matched measured-pair population already has near-perfect reciprocal discrimination in the primary domain.
