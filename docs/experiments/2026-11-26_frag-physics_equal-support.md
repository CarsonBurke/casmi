---
date: 2026-11-26
line: frag-physics
arm: equal-support
status: completed
result: Equal-occupancy W1 cleared rescues favor Fwd-v2 native LL .695 vs Omni .395; common-ion mass allocation survives, and conditional shape alone fails the H1 equal-occupancy transfer.
topics: forward-model, architecture, eval-protocol, formula-adduct, omni
code: scripts/frag_physics/probe.py
scratch: data/tmp/frag_physics_20261126
---

## 2026-11-26

Seal one existing same-formula truth and distinct metric-key
rival per feasible guarded W1 and NP500 bag, plus H1 owners at
550 Da or above or with a measured Na/Cl adduct. Use the
archived incumbent's best true drawing and the archived neural
preference for its strongest false drawing. Keep the original
recovery strata and all feasible non-recovery controls. Never
condition pair selection on forward peak scores or the new
counterfactuals. Report the original panel denominators and the
physical conditional counts. The often-cited 231/314 W1 peak
readout wins refer to the whole incumbent-rescue stratum.

Read frozen Fwd-v2 and E2E-v9 native Omni emission on the same
physical packed drawings and scan coordinates. Fwd-v2's native
monoisotopic reader and Omni's isotope windows differ. Report
equal raw edge counts, identical occupied peak masks and identical
canonical ion support as separate restrictions. Use the fallback
status independently of these restrictions. For the matched
abundance contrast retain only the same observed peak and same
charged elemental composition/isotope under both candidates and
both readers, within max(1 mDa, 5 ppm) on all four. Choose a single
closest observed peak for each shared ion across both candidates
and readers, with peak ordinal as the tie break. Sum distinct
item masses within a canonical ion and peak. Separate normalized
shape on the common ions from total model mass allocated there
and from the learned measurement kernel. Support is the
observed weight on occupied peaks. Report standalone pair wins
with half credit for ties, normalized sqrt-intensity per scan
and equal averaging across scans. Report support, conditional
intensity, and their combined probe with leave-family-out
calibration only where original-reader exposure is audited.
No fitting on NP500 or H1. Historical exposures belong to
diagnostic strata.

For a measured CE intervention, keep the target peak tape,
precursor, adduct and domain fixed and exchange complete CE
vectors only with a different measured vector of the same bag
and acquisition regime. Preserve matching support and exclude
no-op swaps from the paired denominator. For a matched scan
intensity intervention, hold geometric support fixed and
exchange relative intensity only on common canonical ions
with a compatible scan of the same bag. Require one-to-one
ion-to-peak correspondence for both targets. Do not impute
observed CE for H1.

Prediction. Fwd-v2 retains a positive margin on common ions
on the W1 incumbent-rescue subset. Conditioning on matched
support attenuates the effect if its advantage is mostly
concentration onto observed masses. A positive conditional
shape margin degraded by physical intensity swapping would
favor the path-specific abundance rewrite. Measured CE
swaps may be weaker because missing and stepped CE are
common. H1 heavy/minor should chiefly show geometry and
conditional weighting failures with little common support.
A nonpositive common-ion shape result in W1 and both
transfers kills the claim that the existing forward shape
read alone repairs the equal-support seam. This does not
test a newly trained emission.

CPU roster preparation reads signed bags, drawing rows and
existing ranks. Expected .002–.014 CPU-h, minimum .001,
0.55–1.6 GiB peak anonymous, minimum .35. Use two CPU slots,
2.5 GiB cap and no VRAM. No graph derivation.
Native extraction uses only two drawings per bag and the
signed scan geometry. Budget one packed stage, one pass per
frozen model and one extra forward only on CE-swap scans.
Estimate .009–.065 CPU-h, 20–230 useful GPU-s (floor 15),
3–5.5 GiB host and 3.5–6.5 GiB device. Start with 7 GiB
host, 8.25 GiB device, four slots and at most six minutes per
panel or combined signed batch, revising from actual pair
counts and used fragment slots before submission. CPU reduction
is a streamed per-scan evidence join and grouped fit, expected
.006–.055 CPU-h (floor .004), 1–3.5 GiB host (floor .6),
two slots, 4.5 GiB cap and no VRAM.

[Lead error dissection](../../data/tmp/lead_ideas_20261126/error_dissection.md) ·
[H1 autopsy](../../data/tmp/lead_ideas_20261126/h1_gap_autopsy.md) ·
[Prior W1 concentration audit](2026-11-23_omni-scale_w1-rank-losses-predicted-support.md) ·
[Fragment-first control](2026-11-25_omni-np_conditional-fragments.md)

### 2026-11-26 · Sealed physical roster and admissions

CPU 26801 found differing W1 source and projected graph
ordinals. CPU 26803 verified the signed coordinate
projection and sealed 2,089 W1, 475 NP500 and 58 H1
pairs on 5,106, 3,464 and 628 scans respectively. W1
includes all 314 incumbent-only and 313 joint misses.
Exactly equal native edge counts on every scan occur
on 133/8/2 pairs, including 33/314 W1 rescues. At least
one drawing used two-cut fallback on 92/34/8 pairs.
There are 1,548 W1 pairs with both Fwd-v2 endpoints and
the acquired scan set cleared by the legacy exposure
audit. All 475 selected NP500 truths received Fwd-v2
optimization gradients. H1 recorded zero valid CE
vectors. One H1 rival has legacy graph exposure and its
other acquisition exposures remain unknown.

CPU 26806 sealed counts for 10,212 W1, 6,928 NP500,
and 1,256 H1 candidate–scan instances, with
3,823,266 / 2,408,234 / 215,564 native edges. CPU
preflight took 6 s at .87 GiB anon. H1 is a complete
primary stratum and a separate short lease. W1 and NP500
ship their own panel leases and never rederive graph cuts.
Acquisition-matched W1 fit and transfer use disjoint
endpoint and family components.

CPU 26805 passed four focused tests. The initial fixture
expected a stronger conditioned margin than the chosen
test inputs produce, then verified the actual sign
reversal in the fixed-weight construction. The
prototype pools nonlinear path–acquisition–transition
scores only at the charged ion, and normalizes the
foreground before mixing the scan-only null.

[Sealed roster](../../data/tmp/frag_physics_20261126/roster.json)

GPU 26814 exported all 1,256 heavy/minor H1 instances,
with 215,564 native edges and zero CE counterfactuals.
Its 32 s wall read used 31 CPU-s, 2.5 GiB anonymous
and 1.5 GiB GPU peak. The host pack/read/serialization
dominates this small lease. Reduce the queued W1 device
declaration to 2.75 GiB for the same capped pair shape,
allowing a larger peak than H1's measured 1.5 GiB. The
NP500 read uses the existing already-started lease.

### 2026-11-26 · Reduction qualification

The first combined CPU 26825 read completed in 40 wall
seconds at 46.6 CPU-s and .87 GiB anonymous. It counted CE
arms from edge rows, which omits qualifying null-only scans.
Re-reduce the same sealed emissions, requiring full native
scan and peak coverage and deriving CE availability from the
signed likelihood rows. Report paired Fwd-minus-Omni win
deltas with the roster component bootstrap, the exposure-
cleared W1 rescue stratum and physically acquired H1 sodium
and chloride scans. These are secondary descriptive cuts.
No new inference, candidate selection or fit populations.
CPU budget .014 CPU-h, floor .010, 1.0 GiB anon forecast,
.70 minimum, two slots, 1.8 GiB cap, zero GPU.

### 2026-11-26 · Native emission results

GPU 26814/26817/26821 and CPU 26832 completed a
2,622-bag, 9,198-scan read on fixed coordinates. Every
signed candidate–scan and observed peak was retained.
GPU wrapper wall seconds and peak GPU memory were
32 / 1.5 GiB H1, 67 / 2.4 GiB NP500 and 76 / 1.4 GiB
W1. The reported GPU duty was 0–7%, with physical pack
and Parquet I/O dominating. A repeat should stage the
packs and write the tapes on CPU, reserving device
memory from these measured peaks. Final CPU reduction
used 44.6 CPU-s and .89 GiB peak anonymous memory.

Exact equal occupied-peak masks within both readers occur
on 927 W1, 96 NP500 and 17 H1 pairs. Equal sets of
(peak, charged composition, isotope) within each reader
occur on 561, 46 and 9 respectively. A reader can still
match different ions from the other reader inside each
subset. Shape, budget and kernel use the tighter four-way
same-ion intersection. Shape is observation-weighted log
abundance after normalizing on that intersection. Budget
is log emitted mass on those same ions. Fwd-v2 uses its
own monoisotopic window, Omni its native isotope windows.
The measured kernel only covers the matched residual
region. A single common peak gives tied shape by design.

| Scope | Bags | Native LL Fwd / Omni | Common-ion shape Fwd / Omni | Common-ion budget Fwd / Omni |
| --- | ---: | ---: | ---: | ---: |
| W1, upstream Fwd exposure cleared | 1,548 | .702 / .572 | .665 / .596 | .636 / .557 |
| W1, cleared incumbent rescues | 217 | .677 / .422 | .549 / .469 | .610 / .437 |
| W1, cleared rescues with both occupied masks equal | 95 | .695 / .395 | .571 / .462 | .495 / .363 |
| W1, all 33 equal-count rescues | 33 | .636 / .364 | .482 / .446 | .643 / .393 |
| W1, joint misses | 313 | .495 / .350 | .483 / .463 | .498 / .405 |
| NP500, legacy Fwd exposure diagnostic | 475 | .806 / .577 | .714 / .651 | .739 / .620 |
| NP500, both occupied masks equal | 96 | .792 / .411 | .574 / .521 | .543 / .521 |
| H1 heavy or Na/Cl | 58 | .552 / .224 | .562 / .473 | .464 / .286 |
| H1, both occupied masks equal | 17 | .647 / .235 | .441 / .559 | .294 / .176 |
| H1, at least 550 Da | 40 | .575 / .225 | .592 / .382 | .421 / .263 |
| H1 acquired Na, 204 scans | 17 | .588 / .294 | .471 / .588 | .412 / .235 |
| H1 acquired Cl, 84 scans | 9 | .444 / .000 | .625 / .625 | .500 / .250 |

Entries are query pair win rates with half credit for ties.
Shape and budget may omit pairs with no common ions. On the
95 equal-occupancy cleared rescues native LL wins differ by
+.300 [.192, .413]. Only 91 have a usable common-ion read.
There, budget differs by +.132 [.000, .258], conditional
shape by +.110 [−.012, .230] and the kernel by +.022
[−.006, .060]. On the 213 cleared rescues with common
ions, budget differs by +.174 [.085, .258] and shape by
+.080 [−.0001, .163]. On H1 all targets, budget differs
by +.179 [.036, .322] and shape by +.089 [−.071, .250].
On the 17 equal-occupancy H1 pairs shape moves the opposite
way, −.118 [−.412, .158]. The mean H1 true-minus-rival
log budget is −.038 Fwd and −.310 Omni. In acquired
chloride it is −.297 and −.987 on eight common-ion pairs.
That is a worse budget for the truth under both readers,
with a larger deficit under Omni. The tight matching
kernel shows no material average margin here. These
observed-peak decompositions leave unmatched-ion and null
effects in native LL, so the budget association alone
cannot causally account for the whole likelihood delta.

The grouped W1 OOF support / intensity / both win rates
are .516 / .667 / .664 over the same 1,525 available
upstream-cleared bags. The linear intensity-only fit sees
the two normalized shape margins. Transfer unchanged gives
.514 / .714 / .719 on 463 exposed NP500 pairs and
.580 / .545 / .616 on 56 H1 pairs. The H1 both interval
[.481, .737] includes chance. Each W1 fit holds out the
family/endpoint/scan component and both endpoint keys.
Transfer embargoes the reserved truth and rival keys.
The OOF read cannot certify archived reader training where
exposure is logged or unknown. These are pair tests on
sealed rival choices, with no issued-ranking calibration.

### 2026-11-26 · Matched acquisition and geometry tests

The measured CE intervention covers 2,298 W1 and 1,838
NP500 scans. The true acquisitions win the Fwd CE-margin
comparison on .530 across 892 W1 bags [.497, .562] and
.624 across 149 NP500 bags [.547, .699]. Mean true-minus-
swapped pair LL margins are +.00643 and +.03009. Omni
gives .464 and .540, with mean changes −.00104 and +.01124.
Both query conditioning and emission are recomputed. Only
CE changed, with fixed physical support. H1 has zero
observed CE vectors and no CE counterfactual.

The matched scan-intensity intervention covers 2,964 W1,
1,606 NP500 and 351 H1 scans. It changes only observed
weights at one-to-one common ions, with both readers'
emitted masses fixed. Right-minus-swap shape margins for
Fwd are −.00159, −.01546 and +.00126 across 1,052, 225
and 47 matched bags. Omni gives −.00068, −.00441 and
+.04011. H1 Omni's direction is positive on .638 of
47 bags [.511, .768]. Fwd shows no consistent margin
loss here. Since Omni Q also consumes observed intensities,
this contrasts scoring of fixed emissions and does not
recompute the Omni emission under an altered measured tape.

An independent tight-window three-cut completion ledger
binds exactly to 21 NP500 pairs and three H1 pairs by
panel, qid, both keys, both drawings, both physical graph
rows and scan set. Over 73 and 14 scans, mean newly
explained retained TIC is .0285 / .0344 for NP500
truth/rival and .0520 / .0026 for H1 truth/rival. The
truth-exclusive new TIC is .0047 NP500 and .0036 H1.
These small exact overlaps diagnose available support
repair. Their highly selected completion geometry does
not establish repair across either panel.

### 2026-11-26 · Replacement prototype and decision

Keep each distinct drawn cleavage pathway through a
nonlinear interaction with acquisition and charge
transition. Collapse permitted paths into the identical
final charged ion, then normalize the total foreground
and learn an acquisition-only null separately. Compare
emitted peak densities within the same query/formula
slate, and apply the observed peak weights to those
contrasts. This keeps conditional abundance, total
observed-ion allocation and candidate-relative evidence
visible as separate quantities. The W1 frozen correction
locates the useful comparison at each measured peak, not
in aggregate support counts. Prioritize the ion-mass
allocation and candidate-relative readout in the next
matched causal test. The present results leave a broadly
beneficial conditional-shape or CE-only rewrite unresolved.
The joint-failure cohort still has near-chance standalone
Fwd-v2 discrimination.

The PyTorch prototype takes prebound sparse path-to-ion
links and exposes native peak density and physical
slate context. Five targeted tests in CPU 26831 cover
normalization, all-null and empty groups, gradient
flow, a same-mean path contrast that flips with
acquisition, shared-ion matching and support-preserving
intensity swaps. No new weights were fitted for the
prototype. It neither changes the E2E scorer nor
provides a model promotion verdict. A trained comparison
should hold fragment geometry fixed and compare the
existing scorer, new mass allocation alone, and that
same allocation with the slate-relative readout. Measure
group-held issued MRR, native permutation controls and
query-level LL along with the equal-support margins.
Use a guarded forward fit for independent NP500 validation.

[Final reduction and paired intervals](../../data/tmp/frag_physics_20261126/combined-qualified/probe.json) ·
[Pair margins](../../data/tmp/frag_physics_20261126/combined-qualified/pair_contrasts.parquet) ·
[Acquisition margins](../../data/tmp/frag_physics_20261126/combined-qualified/scan_contrasts.parquet) ·
[W1 emissions](../../data/tmp/frag_physics_20261126/native-w1/manifest.json) ·
[NP500 emissions](../../data/tmp/frag_physics_20261126/native-np500/manifest.json) ·
[H1 emissions](../../data/tmp/frag_physics_20261126/native-h1/manifest.json) ·
[Three-cut control](../../data/tmp/omni_engine_a_20261125/heavy-complete-three-cut/scans.parquet) ·
[W1 readout ablation](2026-11-26_frag-physics_w1-readout-ablation.md)
