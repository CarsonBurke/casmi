---
date: 2026-11-29
line: ideate-system
arm: forward-reciprocal-held
status: running
result: unknown
topics: forward-model, instrument-shift, shortcut-leakage, eval-protocol
---

## 2026-11-29 · Before scores

The [V4 census](2026-11-29_ideate-system_v4-reciprocal-isomer-census.md) found 41,073 globally family/copy-component-disjoint same-fold pairs and one cached reciprocal Forward pair. Test general discrimination across held measured pairs. The all-V4 stock release trained on this population. Use its [four independently verified stock-recipe complements](2026-11-28_ranker-union_forward-crossfit.md), scoring both observations and drawings with the complement omitting their shared fold. Verify each endpoint's direct and family/copy ancestry. H2 stays sealed.

Reconstruct the same deterministic component-disjoint census matching. Take a stable hashed sample of 2,000 across cells, targeting 1,500 e180 timsTOF, 350 public Orbitrap, 130 public QTOF and 20 public ITFT. Fill any shortfall from the remaining eligible pairs in stable hash order. Freeze one raw signed scan per owner in the selected common exact adduct, instrument and acquisition source, choosing the least seeded physical scan hash on each side. Use the two measured owners' exact admitted molecular drawings for both comparisons. Report actual sample counts, formula-block paired CIs, and exposure checks. Mixed collision energy and acquisition details remain possible even inside a condition. Scope is the deterministic pair roster, with deliberate public oversampling. No downstream composition or fit.

Predict timsTOF single-direction accuracy .73, both correct .58, gap .15, with P=.80 of a gap ≥.10. Predict the public gap also exceeds .10 (P=.65), with wider uncertainty. The lead's continuation gate is timsTOF gap ≥10 points. Report one-correct wins divided by all correct directions as the requested share, plus both margins' mean interaction and the independence reference. The single-minus-crossed gap equals half the rate of one-correct pairs. Even two independent correct comparisons at .75 each produce .1875 of gap, so the gate alone cannot identify a fixed structure-only prior. The absolute interaction and same-winner count give more direct information about this mechanism.

CPU staging binds the narrow signed route, drawing and scan metadata, then reconstructs the measured pair roster without materializing all edges. Forecast 15–28 s, 1.0–1.6 GiB anon, 2.5 GiB cap and two CPU slots. Cap at 40 s. The GPU work floor is exactly 8,000 candidate–acquisition evaluations with four checkpoint loads and shared candidate caches. The previous served K64 jobs include .46–.53 ms per physical model term and 1.98 GiB Torch reserve with five resident models. Forecast 10 s runtime and checkpoint setup, 5–8 s tiles, 10–30 s cold molecular lookup and up to 15 s shared-load variance, for a 65 s estimate. Cap at 95 s including resource setup, declare 4 GiB device and 4 GiB host scope (6 GiB outer cap), two CPUs, priority 3. Log scoring progress by fold. Queue the GPU job only after the CPU sample and sealed custody checks succeed.
