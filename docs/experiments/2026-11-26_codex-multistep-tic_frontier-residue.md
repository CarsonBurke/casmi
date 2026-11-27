---
date: 2026-11-26
line: codex-multistep-tic
arm: frontier-residue
status: completed
result: "Severe NP500/W1/H1 operators recover 7.239/1.728/.448 retained TIC points, largely shared, with 13.378/10.112/18.398 outside the tested formula-plus-isotope box. Tight NP500 two-cut .20528 / swap .08572 beats native .17679 / .09164."
topics: np-chemistry, forward-model, eval-protocol, formula-adduct, shortcut-leakage
code: scripts/multistep_tic/run.py
scratch: data/tmp/codex_multistep_tic_20261126
---

## 2026-11-26 · Which operators reach the missing product intensity?

The [frontier autopsy](2026-11-26_codex-frontier-autopsy_frozen-frontier.md)
froze consensus truth–blocker pairs for 29 NP500, 57 W1,
and 34 H1 strict shared Top-5 misses, with corresponding
other jointly scored pairs. Its headline unexplained TIC was
41.8%, 19.2%, and 29.3% in severe **same-formula** pairs
(n=29/55/33), compared with 17.0%, 13.5%, and 17.6% in the
other matched same-formula pairs. Underlying headline TIC
is normalized on the retained product peaks of each physical
scan. Also preserve the original raw-product denominator
and account separately for near-precursor peaks outside it.

[Past three-cut identifiability](2026-11-22_omni-scale_np-far-scaffold-misses-and-where-omni-s-np-ranking-comes-from.md)
found similar truth and rival peak sets under another cohort
and normalization. [The later complete-three-cut read](2026-11-25_omni-np_heavy-complete-three-cut.md)
found a small positive tight-window truth increment on
some heavy fallback pairs. This arm uses the frozen
four-reader failures, holds both structures and acquisitions
fixed, and attributes original residual intensity directly.

Use the signed copy-qualified consensus cases and each
panel's exact packed fragment/drawing and raw acquisition
stores. Reproduce baseline support to floating-point
tolerance before attributing any peak. At native 30 ppm/.003 Da
and tight 5 ppm/.001 Da, compare baseline native formula
support, its <=2 cut subset, and the exact <=3 set, restoring
missing third-cut formulas via signed exact stores or bounded
on-demand graph enumeration. Tabulate native depth separately
from residual gain. For the requested two-cut loss arm, use
native two-cut compositions and single-residue carbon,
nitrogen, and hydrogen operators H2O, CO, CO2, NH3, CH2O,
C2H4, and +/-H2. H2O and +/-H2 have explicit base parity
controls. Distinguish structural ring/RDA-compatible and
glycosidic/ester witnesses from formula-only sugar/acyl
residue proposals. Report observed overlaps and union,
avoiding exclusive assignment of a peak to an arbitrary
compatible route.

Separate native carrier retention from the native
(de)protonated channel for Na, K, NH4, Cl and formate.
The current archive already supports both channels. Report
bare carrier signal and independently anchored isotope
companions as diagnostics. For remaining peaks, check exact
element-bounded subformula mass feasibility under the
registered singly charged carrier states and monoisotope
assumption. An infeasible peak is a residual under that
scope. An apparent plausible subformula or isotope
companion alone is insufficient to prove its origin.

For each operator and both windows, give truth-only,
rival-only, and shared TIC of original both-unexplained
peaks. Also check changes to total truth-minus-blocker TIC
and include the comparison group, heavy strata, and carrier
subgroups. Use fixed matching rules and family-paired
intervals. Emission/ranking has no training, model score,
catalogue feature or use of truth labels. On the frozen
NP500 K64 right and table_perm, report expected-tie
metric-key MRR@25 for the native support and every tested
increment at the corresponding mass tolerance. All 500
queries count with zero for absent truths. Require swap
MRR <=.100 for recommending a standalone operator. A
candidate-formula-only feasibility calculation is a control.

Predict compact three-cut restoration recovers more TIC
in heavy fallback than uncapped graphs, and most native
ring cleavage motif paths already exist. Single-residue
operators may recover some residual TIC but many successes
will be shared under the broad window. A large broad-versus-
tight difference or a similar gain in the rival falsifies
fragment mass alone as the discriminating lever.

Start with a signed roster and packed-fragment census in
cpujob to size exact work. Forecast 10–35 CPU-s (minimum
8), two threads, .8–1.6 GiB anonymous with .50 GiB floor,
3.5 GiB inclusive, 175 wall-s. Main fixed-pair read does
one match per retained physical scan and candidate, exact
suffix only where necessary, and one formula lattice per
distinct precursor composition and ion hypothesis. Initial
forecast 60–360 CPU-s (minimum 35), four threads, 1.0–2.8
GiB anonymous with .6 GiB floor, 6.5 GiB inclusive and
750 wall-s. Full NP500 candidate scoring reuses geometry
by native row and scores both lanes separately. Reserve
120–900 CPU-s (minimum 60) pending census, four threads,
1.2–3.5 GiB anonymous with .8 GiB floor, 7 GiB inclusive
and 1,350 wall-s. Focused in-memory fixtures <=10 CPU-s,
1.3 GiB inclusive and one thread. Zero GPU throughout.

### 2026-11-26 · Packed census

CPU 27263 bound 415 NP500, 460 W1 and 87 H1 consensus
pairs, preserving the 29/57/34 severe case counts. Their
830, 920 and 174 packed endpoints contain 48, 95 and 8
depth-two fallback drawings. The other endpoints have
native depth-three enumeration. The two NP500 scoring
lanes each contain 24,787 drawings, including 393 and 394
fallback rows and 31.3 and 31.9 million native fragment
routes. Evaluate exact restoration only where status says
two-cut fallback. Use the published exact suffix first,
then fill uncovered graph rows on demand. Batch acquisitions
of a drawing by carrier and reuse masses. Census completed
in 11 job wall-s, peak 1.30 GiB anon and 3.03 GiB with
mmap pages. The registered caps still fit.

### 2026-11-26 · Fixture invocation

Formula 27264 and topology 27267 each passed their focused
fixtures. Worktree pytest entry point 27273 could not import
the repository namespace `scripts`. Use `python -m pytest`
from the worktree on the same single support fixture file,
with 1.3 GiB inclusive, one thread and a 100 wall-s cap.

### 2026-11-26 · Fixed-pair recovered intensity

CPU 27271 replayed all 962 pairs in 104 job wall-s,
49.9 CPU-s, 1.28 GiB anon and 4.27 GiB with mapped
pages. It reproduced each pair's broad and tight native
residual on both TIC denominators to max error 3.4e-16.
CPU 27275 passed both additional support fixtures.

Values below are percentage points of retained product TIC.
Rows within the first table partition the original residual.
Paired windows hold the exact scan and both drawn structures
fixed. The 117 severe same-formula pair rows are the main
mechanism read, with the three other severe pairs and the
control cohorts in the receipt.

| Broad residual partition | NP500 (29) | W1 disjoint (55) | H1 (33) |
|---|---:|---:|---:|
| Original both-unmatched | 41.778 | 19.159 | 29.309 |
| Structural and formula-loss proposal union | 7.239 | 1.728 | .448 |
| Extra with an observed isotope-spaced anchor | .577 | .616 | .064 |
| Extra free carrier | .000 | .000 | .000 |
| Remaining feasible mono subformula, no route | 15.330 | 4.526 | 6.906 |
| Remaining outside the mono formula box | 18.631 | 12.289 | 21.890 |
| Original both-unmatched among other same-formula pairs | 17.029 | 13.455 | 17.628 |
| Structural and formula-loss union among other pairs | 1.316 | .934 | .718 |

At 5 ppm/.001 Da the proposal union recovered only
2.891, 1.301, and .175 points. If the calculation includes
all raw product peaks, the broad originals are 42.291,
20.664 and 29.327 points, and union recovery is 7.240,
1.683 and .449 points. Near-precursor TIC of 12.01%,
16.35% and 6.86% of the raw scan was removed before both
product denominators and cannot account for those
residuals. Unexplained after the mono box includes
wrong or underspecified ion states, mass error and
unrelated peaks. The audit does not identify any peak
as instrumental noise.

Operator rows below overlap. Each cell is broad
`recovered TIC / truth-only minus blocker-only TIC`.
These differences use only peaks initially unmatched
by both structures. Tight-window values, shared intensity,
union overlap and family intervals are in the receipt.

| Operator | NP500 | W1 disjoint | H1 |
|---|---:|---:|---:|
| Restored 3-cut | 2.230 / −.016 | 1.328 / −.047 | .041 / .000 |
| Any ring-cut witness | 2.193 / −.012 | 1.204 / −.046 | .041 / .000 |
| RDA-compatible six-ring | .100 / .000 | .060 / −.010 | .000 / .000 |
| Glycosidic route witness | .213 / +.008 | .622 / −.180 | .035 / −.014 |
| Ester route witness | .062 / .000 | .524 / −.135 | .019 / +.017 |
| CO | .237 / −.076 | .223 / −.048 | .085 / −.063 |
| CO2 | .113 / +.063 | .247 / +.005 | .030 / −.002 |
| NH3 | .435 / +.152 | .365 / −.059 | .096 / +.019 |
| CH2O | .051 / −.046 | .253 / −.131 | .000 / .000 |
| C2H4 | 1.283 / +.289 | .509 / −.059 | .186 / −.090 |
| H2O and ±H2 parity arms | .000 / .000 | .000 / .000 | .000 / .000 |
| Small-loss union | 1.994 / +.446 | .905 / −.103 | .384 / −.136 |
| Formula-only pentose residue | 3.818 / −.004 | .536 / +.137 | .014 / +.004 |
| Formula-only sugar and acyl residue union | 4.315 / −.075 | .766 / +.167 | .144 / −.054 |
| All proposals | 7.239 / +.737 | 1.728 / −.016 | .448 / −.128 |

Truth and blocker shared 2.206/1.247/.041 points of
3-cut recovery. The dominant individual mass proposal
on NP500 was the pentose residue, with 3.529 of its
3.818 points shared. Formula residue masses can follow
from the intact precursor or any permitted two-cut
composition. They do not establish a local loss or
identify the mechanism. The RDA witness requires a
compatible six-membered route and is a subset of the
ring support. The chromenone cut pattern follows the
experimentally studied C-ring pathway in luteolin.
[Primary RDA study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8840092/)

Native third cuts already provided 18.021, 10.534 and
5.611 points beyond the archived two-cut-only truth
support. Restoration contributes only on fallback.
Among severe same-formula pairs with either fallback
endpoint, it recovered 21.560 points (3 NP500) and
6.640 (11 W1), almost entirely shared. In mass >=550
severe H1, all proposals restored just .244 of 30.814
points, including .105 from 3-cut. Among severe H1 Na
scans, proposals recovered 1.250 of 65.423 points
(n=7 bags) with −.618 points truth exclusivity. H1 Cl
was .173 of 40.145 (n=5) with zero truth exclusivity.
The original matched carrier-retention-only channel
accounts for 11.250 and 1.826 points on their truths,
respectively. The native (de)protonated-only channel
accounts for 1.664 and 39.347 points. These are
mass-channel matches under an observed adduct, not
observations of a neutral carrier leaving. Native
(non-proton) retention adds no support to its own
already accounted union. The receipt also resolves
the scoped K, NH4, Cl and formate scan strata.

The union's NP500 broad residual net was +.737 points,
95% family CI [−.440, +2.470], and its tight net was
−.064 [−.576, +.430]. W1 and H1 had no positive
separation on the common residual. The overall
candidate-marginal difference also counts peaks the
other drawing already covered. In tight W1 that
difference is +.371 points [+.014, +.781], despite
the equal recovery on the joint residual. This
distinction matters if an operator is introduced as
a ranking feature.
[Fixed-pair report](../../data/tmp/codex_multistep_tic_20261126/pairs/report.json).

### 2026-11-26 · Exact isotope feasibility refinement

The mono box leaves 18.63/12.29/21.89 product TIC points
on severe same-formula NP500/W1/H1. A weak same-scan
companion test can miss isolated heavy ions. For those
same fixed pairs, test exact mass feasibility with
natural isotope substitutions through order +2, using
the same declared elemental bounds and observed carrier
states. This is a permissive complement to the anchored
companion test. Explicitly count only the remaining
both-unmatched peaks after the structural, companion,
free-carrier and mono phases. Preserve retained and raw
TIC, broad and tight, and summarize acquisition
resolution. A possible match is a feasibility bound
without any assertion about isotope abundance,
precursor isolation or measured origin.

Run the exact substitution fixtures on one thread, 1.3
GiB inclusive, estimated 5–20 CPU-s and 120 wall-s.
Refinement replays signed pair support because the old
receipt stores per-case totals, not peak-position masks.
The analytical minimum is one reusable precursor mass
index and masked upper-bound isotope checks per physical
scan. Run with two threads, 5 GiB inclusive, estimated
75–330 CPU-s with 45 CPU-s floor, 1.0–2.3 GiB anon
with .70 floor, and 730 wall-s. No GPU.

### 2026-11-26 · Rank subgroup read

The K64 replay unexpectedly ranks highest with tight
two-cut support. Read its sealed per-query RR alongside
native, 3-cut, ring and full-union arms by mass and the
original four-reader failure flags. This description
does not select or fit any operator. One pass over
two small signed tables, under 10 CPU-s with .4 GiB
anon, 1.3 GiB inclusive, one thread and 70 wall-s.

### 2026-11-26 · Isotope qualification and full-slate shortcut guard

CPU 27278 finished in 35 job wall-s, 24.4 CPU-s, 1.24
GiB anon and 4.75 GiB with mapped pages. Three isotope
fixtures passed in CPU 27277. The refinement preserved
the prior mono-infeasible phase to 3.4e-16. All severe
same-formula scans in this read were flagged high
resolution by the existing metadata.

| Retained product TIC points after the earlier phases | NP500 | W1 disjoint | H1 |
|---|---:|---:|---:|
| Extra compatible with exact +1/+2 isotope masses, broad | 5.253 | 2.177 | 3.492 |
| Still outside the tested formula box, broad | 13.378 | 10.112 | 18.398 |
| Still outside the tested box among controls, broad | 6.496 | 5.630 | 10.712 |
| Extra compatible with +1/+2 isotope masses, tight | 29.480 | 11.260 | 21.538 |
| Still outside the tested formula box, tight | 17.034 | 13.493 | 20.455 |

The wide increase in unanchored isotope compatibility
especially at tight tolerance reflects a permissive
mass search. The audit does not establish which of
those matches is a transmitted isotope. The product
residual outside the tested box remains large in H1
and is 17.497 broad points in its >=550 Da severe
pairs. The box admits the observed carrier and the
alternative native (de)protonated channel with
single charge. Higher isotope orders, alternate charge/
ion hypotheses, errors and contamination remain open.
[Exact isotope feasibility report](../../data/tmp/codex_multistep_tic_20261126/isotope/report.json).

CPU 27274 scored the 24,787 issued physical drawings in
each NP500 lane, using 500 queries per lane and expected
ties by metric key. All 393/394 fallback drawings in the
two historical packs required exact on-demand enumeration
for their drawing strings. It consumed 247.3 CPU-s,
318 job wall-s, 1.30 GiB scoped anon and 2.75 GiB
including mapped pages. The runtime is dominated by
matching all candidate/operator/acquisition combinations.
Neither labels nor failure groups enter the scores.

| Support-only score | Broad right | Broad swap | Tight right | Tight swap |
|---|---:|---:|---:|---:|
| Native | .16614 | .08727 | .17679 | .09164 |
| Two-cut only | **.19137** | .08501 | **.20528** | .08572 |
| Native + restored 3-cut | .17222 | .09338 | .18239 | .09909 |
| Native + ring witness | .17163 | .09579 | .18608 | .09834 |
| Native + RDA witness | .16622 | .08733 | .17695 | .09120 |
| Native + glycosidic witness | .16459 | .08729 | .17717 | .09015 |
| Native + ester witness | .16531 | .08986 | .17783 | .09236 |
| Native + small-loss union | .15816 | .08836 | .16163 | .09446 |
| Native + formula-only residue union | .16066 | .09041 | .17330 | .08882 |
| Native + all proposals | .15104 | .09714 | .16348 | .09844 |
| Restored 3-cut only on own unmatched peaks | .12708 | .10893 | .12844 | .10972 |
| All proposals only on own unmatched peaks | .10383 | .10131 | .10150 | .10635 |
| Native carrier retained only | .13902 | .09232 | .13752 | .09273 |
| Native (de)protonated channel | .16918 | .08487 | .17882 | .09387 |

The full report includes all 136 modes and windows.
The original-unmatched condition in the paired table
requires both structures. Standalone additions use
only each candidate's own support masks. The small
tight native-plus-ring gain of +.00929 [.00242,.01661]
and swap .09834 pass the numerical guard, but the
3-cut recovery has almost no exclusive truth TIC
in severe pairs. Tight native plus all proposals
loses −.01331 [−.02366,−.00235] despite passing
swap. Own-unmatched-only 3-cut and the union violate
the swap cap at both windows. Formula-box and isotope
witnesses are pair diagnostics here and were excluded
from candidate ranking.

The tighter two-cut control improves over the tight
native envelope by +.02849 [.00865,.04766] on NP500.
Job 27283 found +.04227 on >=550 Da and +.02164
below 550 Da. The 29 shared failures themselves
fall from .05389 to .03612. Lowering the candidate
mass support density helps ordinary cases in this
existence scorer, with no rescue of the hard subset.
This result distinguishes an exhaustively supported
mass from credible fragment emission.
[Full K64 right/swap score receipt](../../data/tmp/codex_multistep_tic_20261126/permutation/report.json),
[K64 subgroup results](../../data/tmp/codex_multistep_tic_20261126/permutation/strata.json).

### 2026-11-26 · Architecture implication

For Forward-v4, the limited positive case for adding
graph routes is representing carrier-conditioned,
intensity-weighted channels where the native store
fell back. The present exact cut or neutral-loss
existence alone has little true-vs-blocker signal on
severe H1, including >=550 Da. For TreeCross-v5, a
better comparison is weighting shared fragments and
explicitly modeling unrelated or weakly generated
peaks. Use the physically constrained formula/ion
feasibility as an observation-quality feature with
a matched same-formula swap, and test whether it
improves assignment rather than awarding identical
mass-match credit to both rivals. The report
supports this prioritization for the tested pairs
and mass-only scoring rules. No mechanism or
architecture was fitted in this campaign.
