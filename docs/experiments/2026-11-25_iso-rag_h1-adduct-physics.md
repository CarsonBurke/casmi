---
date: 2026-11-25
line: iso-rag
arm: h1-adduct-physics
status: completed
result: H1 Na/Cl fragment weight .3765/.4265 at p160; heavy truth-only support .0025 vs .0110 hard-rival-only; tighter exact mass fails to separate heavy isomers
topics: formula-adduct, forward-model, omni, architecture, spectrum-density, instrument-shift, np-chemistry
scratch: data/tmp/iso_rag_20261125/h1-adduct-physics
---

## H1 fragment evidence by mass and acquisition adduct

The [lead replay](2026-11-24_lead_h1-e2e-bet-a-falsifier.md) found
.074 archived Omni MRR@25 for recalled standards at ≥550 Da and
.066–.129 across the four common minor adducts. The
[matched Omni read](2026-11-24_omni-np_v2-diagnosis.md) found
+.0179 heavy/minor likelihood MRR alongside −.0443 total and
4.72% heavy/minor acquisition exposure in the sealed fit. The
[shifted reference audit](2026-11-24_iso-rag_shifted-support.md)
found shifted matches for 31/49 heavy owners. Here we measure
what the current spectrum and candidate representations can see.

Use the signed full H1 slate with 154 external owners, 1,997
scans, 76,600 keyable rows, and 995,899 counted candidate–scan
instances. Bind the original physical spectra, matched native
pack and archived scores. Use modal adduct only to stratify owner
ranking, and the actual measured adduct to stratify each scan.
Report the mass × adduct intersections, since the adduct mass
distributions differ. Keep all 154 in ranking denominators and
report physical truth-conditional coverage separately. Within
each truth-present bag choose the frozen highest Kin2 true
drawing and highest distinct-key same-formula rival. The
archived fit/evaluation lineages are diagnostic only. No fitting,
threshold tuning, insertion, or changed nominations.

Primary contrasts

- Recompute parameter-free carbon/heteroatom fragment geometry
  using kinetics isotope rows and the native item, tolerance, and
  precursor rules. Assert packed scan × candidate counts against
  the registered edge ledger. Read distinct matched peaks,
  intensity coverage and ambiguous edge multiplicity. Split
  monoisotope/isotope, H/water shifts, retained carrier vs signed
  (de)protonation and exact measured precursor vs neutral-loss
  query anchoring. Match a fixed rival with the same physics.
- Account for raw peaks retained before the native 128 cap, then
  actual IsoFormer p_max=160 query selection. Read Stage 2
  Stream B annotation matches, ambiguity and precursor channels.
  Distinguish added mass hypotheses from shared formula evidence.
- Reuse the full edge ledger for cheap same-formula discrimination
  against all distinct already-nominated keys. Separate rank
  changes in native likelihood and learned readout. Expected ties
  and best drawing per scoring key follow the normal H1 read.

Predict heavy and minor adducts have lower intensity-weighted
usable fragment coverage after compaction, with a bigger change
from condition-specific edge support and ambiguity than global
peak loss. Predict that adding neutral carrier loss a second
time does little when the (de)protonated fragment already
exists. Measured precursor anchoring and genuinely new product
ion compositions are separate opportunities. Predict that raw
edge multiplicity has weak same-formula ranking ability even
where overall coverage is high.

CPU projections only. For the paired geometry path, about 4,000
instances and 150k raw peaks, estimated .008–.035 CPU-h, minimum
.004 CPU-h for selected fragment formula and match windows,
.85–1.3 GiB peak anon, two CPUs, 4 GiB inclusive, no VRAM.
For complete-slate counts and archived ranking, one scan of
the 16 MB count arrays and two projected candidate score
tables with compact relational joins, .001–.005 CPU-h and
.45 GiB anon forecast, minimum .0005 CPU-h, two CPUs, 2G
inclusive, 50 s, zero VRAM.

The clean S2 run and the strict S3 profile both use p_max=160
and s_max=12. Use the actual selector at those caps. A 256-peak
arm keeps s_max fixed to isolate the query-wide peak limit.
Stream B cross-attention itself is dense. Score annotation nulls
only on the optional subformula branch. Stream A edge messages
are gathered for individual physical peaks retained by the
selector. Acquisitions outside the selected slots may still
contribute to native scan-level likelihood.

Peak and annotation projection forecast .002–.010 CPU-h with
minimum .001 CPU-h, .55–.8 GiB anon, two CPUs, 2G inclusive,
65 s (including cold compilation variance), zero VRAM.

The edge replay uses a 150 s controlled wall ceiling. Keep one
compact raw-position mask per physical truth and rival peak for
joining with exact Stage 3 selection. Joint aggregation works
over recorded local peaks, with predicted .001–.004 CPU-h,
minimum .0006 CPU-h, .55 GiB anon, two CPUs and 2G inclusive,
50 s, zero VRAM. The resulting scan-weighted coverage uses
sqrt intensity normalized on each original raw spectrum.

## Native geometry and peak results

Job 25515 verified the 995,899 candidate–scan count ledger and
reproduced both archived full and same-formula ranking reads.
Kin2/Omni-NP full-slate expected MRR@25 is .1645/.1930 overall
and .0729/.0484 at ≥550 Da (n=49); heavy common-adduct
(n=15) is .0283/.0487 and heavy minor (n=34) is .0926/.0483.
The heavy decline persists in protonated and deprotonated
standards. Across all distinct same-formula candidate keys,
ranking by mean kinetic edge count reaches .0200 MRR@25 and
.520 mean within-query AUC. The heavy slice has .0165/.471.
Absolute matching capacity is weak evidence for a particular
isomer.

Job 25531 exactly reproduced the native edge totals for all
3,818 selected truth/rival draw–scan instances from 145 owners.
The 153 flagged truth aliases represent 145 exact identities.
The nine omitted queries stay in ranking denominators.
Job 25529 verified the native Stream B cell annotations at
all 22,245 retained peak coordinates. The all-owner selector
takes 75,488 raw peaks to 73,713 after per-scan top-128, then
22,245 across 1,525 of the 1,997 scans at p160/s12. Macro
raw sqrt-intensity retention is .832 for the 49 heavy owners
and .652 for the 105 lighter owners. Top-128 alone retained over
99.7% of raw sqrt-intensity weight in both paired mass slices.
The major loss is query-wide selection. All physical scans
remain available to the acquisition-level native likelihood.

Job 25532 joined the exact raw peak ordinals for 145 reached
truths and their strongest archived same-formula rivals. The
rates below use actual scan adduct, unlike modal-adduct
ranking. Stream A fragment weight excludes edges backed only by
the intact precursor formula. Stream B match is a peak-count
share. Other entries use scan-normalized sqrt-intensity weight
of selected peaks.

| Observed adduct | Scans | Stream A fragment weight | Stream B match | Carrier-only / proton-only edge weight |
| --- | ---: | ---: | ---: | ---: |
| [M+H]+ | 500 | .758 | .782 | — |
| [M-H]- | 605 | .781 | .764 | — |
| [M+NH4]+ | 230 | .802 | .805 | .027 / .270 |
| [M+Na]+ | 245 | .3765 | .385 | .222 / .018 |
| [M+CH2O2-H]- | 236 | .627 | .627 | .012 / .063 |
| [M+Cl]- | 93 | .4265 | .402 | .031 / .254 |

Sodium and chloride coverage is weak even before peak
selection. Formula-only annotation adds just .041/.044
selected weight beyond native edges on these ions. For
ammonium, geometry covers .802 even as native Omni-NP
owner-level MRR@25 is .1222. Proton/carrier assignments can
both match the same mass, so the exclusive weights are
evidence capabilities rather than identified fragmentation
pathways. Sodium product-ion support depends on retained ion
mass. Chloride and ammonium support is dominated by the
proton-transfer branch where the alternatives separate.
Experimental CID provides concrete cases of chloride losing
HCl or yielding bare chloride and of ammonium losing ammonia
or retaining the carrier on fragments. Sodium-stabilized
cross-ring products are observed in some glycans.
[Chloride CID](https://pubs.acs.org/doi/10.1016/S1044-0305%2800%2900164-1)
[Ammonium/sodium CID](https://pmc.ncbi.nlm.nih.gov/articles/PMC7663939/)

For ≥550 Da the truth covers .6761 of retained intensity
by any native edge. Only .0025 is supported exclusively by
the truth and .0110 exclusively by its hard same-formula
rival. The heavy common-adduct truth fragment weight is .787
vs .768 for light common adducts. Among annotated peaks, the
multiple-assignment weight rises from .179 (light) to .562
(heavy), and no peak hits the 64-alternative cap. The Stream B
subformula table contributes common evidence to candidates
of the same precursor formula. All 1,909 supported scan
precursors annotate. Median error is 1.18 ppm and p90 is
2.25 ppm. Comparing neutral-loss residuals rather than
absolute fragment m/z shifts the predicted spectrum by the
precursor error, gaining .0011 and losing .0013 of selected
weight. Restoring the suppressed plain-ion isotope column
adds .0003, and the bare-carrier mono mass adds zero.

The next physics intervention should separately learn
adduct-conditioned charge localization and cut/cleavage
weights from matched (parent, product-ion, energy) data.
Keep both carrier states for sodium and chloride. Share
protonated and ammoniated product chemistry through their
neutral carrier-transfer pathway and retain a separately
weighted carrier-retaining branch. Route the sparse
unexplained peaks through a calibrated null component,
then test specific rearrangement hypotheses against the
same-formula rival union. Use comparative cut and
complement evidence on heavy formula collisions. The
observed support overlap limits any approach that increases
the number of plausible masses without modeling their
relative intensities or path probabilities.

Job 25515 used .96 scoped CPU-s, .71 GiB anon, 1.23 GiB
inclusive. Job 25529 used 1.73 CPU-s, .59 GiB anon, 1.43 GiB
inclusive; 25531 used 18.47 CPU-s, .66 GiB anon, 1.79 GiB
inclusive; 25532 used .17 scoped CPU-s with .53 GiB anon and
1.25 GiB inclusive through cpujob. Import and signed-file
checks are included in the scheduler's wall accounting.
The signed combined read is
`data/tmp/iso_rag_20261125/h1-adduct-physics/mechanisms.json`.

### Prespecified tighter exact-mass diagnostic

The native 30 ppm / 3 mDa envelope could allow rivals and
true candidates to support the same peaks through different
formulas. In one fixed postprocessing arm retain only
existing native links whose absolute residual is within
max(5 ppm × peak m/z, 1 mDa). Preserve native precursor,
isotope, and candidate masks. Count matched and unique
supports under both windows on the same fixed truth/rival
drawings. Check if some native-unmatched observations lie
above the recorded precursor window. This locates potential
interference or precursor-isotope peaks without assuming
those observations must be excluded. Expect tighter masses
to reduce ambiguity while recovering less than .01 excess
truth-only support on heavy cases. Report false support
trade-off and total retained weight with the same p160 peaks.
This is a diagnostic on the registered H1 slate rather than
a tuned new serving tolerance.

One signed replay of 3,818 instances and their original
edge windows, with residual summaries computed on the
already-emitted edges. Approximate true-work floor 17 CPU-s,
forecast 18–30 CPU-s, up to 1.2 GiB anon and 4 GiB inclusive,
two CPUs, 150 s, zero VRAM. Reuse the recorded native peak
and annotation arrays. Combined read budget as before.

## Tighter exact-mass result

Jobs 25536 and 25537 verified the same 3,818 counts and reused
the same physical peak cells. The tighter core reduces paired
truth support from .7168 to .4575 overall and from .6761 to .4312
on heavy acquisitions. Among supported heavy peak weight, the
multiple-edge rate falls from .9824 to .8670. Heavy truth-only
support falls .0025 to .0018 while rival-only rises .0110 to
.0125. Across all cases, truth-only support rises .0036 to
.0055 and rival-only falls .0094 to .0075. Sodium truth-only
rises .0029 to .0068, too little to explain the headroom.
Above-precursor peaks account for .0177 of unmatched selected
weight overall and .0025 on heavy queries. Relaxing the query
cap to 256 peaks leaves heavy exclusive truth support at
about .0025 of retained weight.

The heavy isomer deficit survives both tolerance tightening
and additional peak access. Useful new evidence must favor
the correct candidate's products over isobaric alternatives.
This remains a geometric read, with no measured improvement
in learned scoring or expected MRR.

The replay used 20.32 scoped CPU-s, .66 GiB anon and 2.68 GiB
inclusive. The joined read used .18 CPU-s, .53 GiB anon and
.62 GiB inclusive. See
`data/tmp/iso_rag_20261125/h1-adduct-physics/mechanisms-tight.json`.

### Receipt cross-check

The native count receipt binds the packing recipe. The audit
binds the exact edge array bytes and verifies the same SHA
across the complete-slate read and both physical replays.
The mean same-formula AUC is conditional on finite comparisons
(145 reached owners overall and 49 in the heavy slice). MRR
uses the full owner denominator.
