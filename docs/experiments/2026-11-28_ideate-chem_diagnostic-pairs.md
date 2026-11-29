---
date: 2026-11-28
line: ideate-chem
arm: diagnostic-pairs
status: completed
result: "Strict expert motifs on native same-formula losses vote for truth on 2/349 W1, 1/78 H1 and 0/118 NP500. W1 perfect promotion of its two votes yields +.00090 class-weighted RR, +.00053–.00063 with zero hidden-absence transfer. Paired physical W1 direction +.0244 [0,.0732] among 41 motif-discordant matched bags. Signed NP500 direction +.0059 [−.0471,+.0595] among 170. No adverse Forward-v4-plus-prior residual established."
topics: forward-model, formula-adduct, c3-absent-truth, eval-protocol
---

## 2026-11-28: diagnostic-pairs (ideate-chem)

### Predictions before inspecting expert scores

For exact truth/drawing pairs of the same formula in the signed W1 disjoint,
H1 native and NP500 rights, use the archived Forward-v4 physical pair
assay and the separate incumbent loss roster. Keep candidates fixed,
including their prior direction. Compare candidate-specific product-ion
witnesses on the right bag and a same-domain, polarity, ion and similar-mass
foreign bag. Retain the donor precursor for neutral losses and map to the
recipient mass for product-ion controls. Keep family-disjoint donors and
reject shared scan rows, keys and copy-like spectra. NP500 also has its
signed wrong bag as a separate negative. A same-formula wrong molecule
is the stronger control wherever independently measured bags coincide.

- **Linked cleavage.** O-hexose/deoxyhexose/pentose exits and C-sugar
  cross-ring pairs will show more truth-directed votes on right than
  wrong spectra, by at least 10 percentage points among motif-discordant
  owners. Joint flavonoid ring daughters will fare better than one
  daughter. A generic glycoside or matched aglycone loss cannot assign
  attachments shared by the pair. Forecast a positive W1 signal, a
  smaller held-panel signal and a gross pure-ordering budget below .02.
- **Charge and decoration.** Test candidate-specific ester acyl exits,
  O-sulfate and phosphate, and protonated methylamine loss from cyclic
  amines. Predict positive pooled right-minus-wrong, concentrated in
  acyl and O-sugar exits. Generic water loss will have little specificity.
  On shared support, count physically rescued pairs where Forward-v4
  favors the rival and tabulate catalogue provenance separately.
- **Acquisition.** Compare order of aglycone versus further breakdown
  across single-value, matched-instrument CE scans. Predict more eligible
  W1 than H1 or NP500 and fewer than 40 qualifying independent W1 owners.
  Challenge exact adduct routing by pooling votes in a second analysis.
  Precursor-isotope envelopes cancel at fixed formula and adduct.
  Search the serving metadata for measured per-feature RT and mobility.

A strict chemistry rule loses its standalone slot if right-minus-wrong
is nonpositive, if the upper transferable coverage budget cannot clear
+.02, or if swapped controls explain the apparent advantage. Missing
scores and unsupported acquisitions retain their denominators. A pooled
vote is a fixed equal-weight diagnostic. Report candidate-specific and
generic-witness counts, prior strata, strict-loss rescue headroom and
paired owner intervals. Restricted scans and motif libraries do not
establish out-of-scaffold transfer. No fitting, GPU work, H2, new V4
exposures, pretrained models or prohibited libraries.

The first read needs one projection over the signed scores, one cache
lookup for each distinct drawing, and one reduction per native/swap
scan. Analytic floor 4 CPU-s, 100 MiB anonymous residency. Forecast
15–55 CPU-s and .25–.9 GiB anon, two CPUs, 2 GiB admission cap.

### First assay results

Two populations. The physical same-formula rival tape contributes
1,178 W1 donor-disjoint, 58 H1 heavy/carrier and 475 NP500 owners
after joining exact ordered acquisitions to the signed owner rosters.
The incumbent top-rival loss tape contributes 349, 78 and 118 with
the same formula. NP500’s graph cache has both drawings for 104/118,
with uncovered rows abstaining. Each family votes by the sign of
whether a scan hits a candidate-exclusive pathway. Exact centroid
windows use 8 ppm with 1 mDa floor and 4 mDa ceiling. Thresholds
are 2.5% of base intensity for joint products, 7.5% for cyclic
amine losses and 15% for simple water loss. These choices were made
before the score read. The test evaluates formula/motif predictions
and supplies no peak structural annotations.

| Physical roster | All pairs | Matched foreign bag | Motif-discordant matched | Right truth:rival | Wrong truth:rival | Signed net direction difference [family bootstrap 95%] |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| W1 | 1,178 | 612 | 41 | 1:0 | 0:0 | +.0244 [0,.0732] |
| H1 | 58 | 23 | 8 | 2:0 | 0:0 | +.250 [0,.625] |
| NP500 | 475 | 260 | 91 | 3:4 | 4:2 | −.0330 [−.0989,+.0332] |
| NP500 signed perm | 475 | 475 | 170 | 8:6 | 4:3 | +.0059 [−.0471,+.0595] |

The matched controls use instrument, ion, source, resolution,
similar precursor mass, recorded CE vector and a factor-two range
in peak count. Missing CE matches missing. Matching uses a
near-contained bright-peak veto and excludes shared identities,
families and scan rows. This is an empirical copy check, without a
certificate for a transitive copy closure. There were **zero same-formula
matched foreign bags**. The strict ring and halogen controls demand
hits in absolute and precursor-aligned coordinates on the wrong bag.
For precursor-relative losses the donor mass stays attached to its
own peaks. Low sample counts and repeated donor selection can make
intervals optimistic. The signed NP500 permutation is an additional
control with its native mismatch distribution. NP500 loss pairs give
0:4 versus 0:0 under the signed swap (Δ −.2667 [−.4667,−.0667] over
15 graph-motif-discordant pairs). The physical roster includes
incumbent successes. Its directional evidence does not quantify harms
of a policy that reorders the full shelf.

W1 loss counts are 2:1 true:rival, H1 1:1 and NP500 0:4.
Under a perfect-conversion oracle over all 67 W1 discordant losses,
class weights .16/.45/.39 assign 4.734% of the mixture to these
owners at mean RR recovery .855, yielding .04049 gross and
.03191–.03414 with genuine absence zero-transfer. The provisionally
achieved trigger coverage buys only .00090 gross at perfection.
The O/C glyco + ring family union alone gives .01476 gross at
perfection, and makes zero W1 truth-directed votes on native
losses. W1 and H1 partial signs do not reach the predeclared
10-point threshold for linked cleavage with independent support.
Collision-energy trajectories and one- versus two-ring-ion controls
are still pending.

The Forward-v4 scalar shelf matches both exact drawings on 271/58/3
physical and 73/54/1 native loss pairs. Its associated synonym prior
is finite on both ends for those pairs. The 121 W1 physical owners
with matched wrong bags, both priors and both V4 scores include only
five discordant motifs, with zero switches. The H1 native matched
V4-plus-prior group has five discordant motifs, one correct C-sugar
vote and one rival water vote that persists on its wrong bag.
There are zero discordant motifs in the matched W1/H1 native subset
where both V4 and the synonym prior favor the rival or tie.
The comparator intersection therefore provides no evidence of
incremental V4 discrimination where both incumbent cues oppose truth.
Historical reader exposure and the selected H1 scope limit transport.
The physical tape's per-peak Forward-v2 scores are a separate control.

MLQ 29840 used 6.25 scoped CPU-s after imports and .268 GB peak anon,
below the forecasts and close to the 4 CPU-s estimate for necessary
joins and reductions. File-backed page cache contributed to the
1.88 GB peak total. No fitting, GPU or new catalogue, spectrum or
graph store. [Reducer](../../data/tmp/ideate_chem_20261128/diagnostic.py) ·
[Summary](../../data/tmp/ideate_chem_20261128/summary.log) ·
[Input receipt](../../data/tmp/ideate_chem_20261128/audit.json)

Failure locus: implementation. The strict rule implementation
rarely fires and has negligible realised rescue headroom.
