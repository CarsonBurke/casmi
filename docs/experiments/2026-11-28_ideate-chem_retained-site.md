---
date: 2026-11-28
line: ideate-chem
arm: retained-site
status: completed
result: "Standard-checked A/B ions give 0/13 W1, 0/1 H1 and 0/2 NP500 native-loss votes. W1 perfect coverage +.00894 gross, +.00650–.00713 with zero absent transfer. Single-ring NP500 physical direction +.0435 [−.0833,+.1818] vs signed permutation (23), two-ring zero. One copy-closed exact-rival control, zero votes. One W1 owner has motif-linked energy steps."
topics: forward-model, np-chemistry, eval-protocol, formula-adduct
---

## 2026-11-28: retained-site (ideate-chem)

### Predictions before reading site scores

The first strict ring channel used a boundary H adjustment that fails
the luteolin exact-composition check in negative mode. This pass tests
the negative-mode A and B formulas whose graph-side neutral masses
recover luteolin 151.0037 and 133.0295. Use the same aromatic flavone
partition. Retain the attached residues on each side for a first-order
fragment, or remove one supported O-sugar to estimate the secondary
aglycone path. Keep the two arms distinct. Co-observation within MS2
supports a route and does not establish MS3 causality.

New hypotheses from the first null:

1. The aglycone's A/B allocation separates ringwise positional rivals,
   while an intact sugar-retaining A/B partition localizes which ring
   carries the glycosylation. A single B-side ion should fire more than
   the two-ion rule. Predict the two-ion rule fires on fewer than ten
   native W1 losses and the single-versus-joint direction is unresolved
   on H1.
2. The radical/even-electron aglycone ratio of negative flavonol
   3-O-glycosides transfers even when every neutral loss matches and
   exact topology is the outcome. Predict fewer than ten site-discordant
   independent right/wrong comparisons across all three shelves.
3. A low-CE sugar-loss product followed by a high-CE ring product
   can distinguish different atom allocations. Single-valued CE scans
   must share ion, resolution, instrument and source. Require an energy
   gap of at least 5 in the same reported unit within the acquisition
   source. Match by paths and use energy reversal. Predict fewer than
   40 W1 owners with any admissible motif-linked pair, and below ten
   with a site- or ring-discordant pair.
4. Multiple candidate-specific ions can be an acquisition fingerprint.
   Prefer same-formula wrong spectra. A measured spectrum of the
   actual rival should reverse the vote when it comes from a matched
   condition. If only isolated unmatched peers exist, the absence of
   a reversal is unresolved. Predict that at most 10% of eligible
   pairs have an independently measured exact-rival spectrum in a
   matching adduct, instrument, resolution and recorded CE cell.

Prioritize #1 and #2, then measure #3 coverage in the same read.
Use the ceiling audit's approved reference store and registered exact
plus processed copy closure for #4, limited to the exact same-formula
pair endpoints. Compare the new rules with the earlier class triggers,
keep both candidates fixed, and count exact V4/prior coverage before
using that comparator. Kill the bounded rule on nonpositive right-minus-
wrong or an oracle below .02 after W1 hidden-absence sensitivity.
This corrects a fragment-formula implementation and tests retained
atoms and a radical branch. Earlier support scores and frozen CE
losses did not test these directional features. The most specific
shape control predicts whether the measured wrong spectrum is of the
same formula, under the same instrument and precursor type.

Estimate 15–90 CPU-s (floor 6 CPU-s) and .35–1.5 GiB peak anon,
two CPUs and 3 GiB cap. Required work is one gather per candidate
graph and spectrum, and a copy-reference projection restricted to
exact endpoints and the selected acquisitions. Zero fits and GPU.

### Correction before rereading with a verified ring template

The first reduction's new A-side closure agrees with the luteolin and
apigenin compositions. Its B-side closure still adds two excess H.
The cached drawings give 135.045153 and 119.050238, where the standards
require 133.029503 and 117.034588. This is a second implementation
failure. The graph-side neutral includes the hydrogens on both
terminal phenols, so subtract a proton from each neutral side.
Require exact A and B standard parity before looking again. The
site, radical and CE hypotheses and thresholds stay as registered.
The first reduction's site-row counts can change only if endpoint
coordinates change equality or a recorded activity test is affected.
[Ring cleavage of flavonoids](https://pubmed.ncbi.nlm.nih.gov/18317741/)

### Corrected result

The corrected path maps luteolin to m/z 151.003682 and 133.029503,
and apigenin to 151.003682 and 117.034588. Both match the reference
elemental assignments within 2 µDa. Verify the same drawing geometry
from the existing graph cache. A coverage row means at least one
candidate has a different applicable flavone path or site profile.
It does not guarantee a matching adduct or an observable product.

| Panel | Physical pairs with differing profile | Same-formula native losses with differing profile | Single ring truth:rival on physical | Joint, retained site, radical or CE votes |
| --- | ---: | ---: | ---: | ---: |
| W1 | 20 | 13 | 0:0 | 0 |
| H1 | 4 | 1 | 0:0 | 0 |
| NP500 | 23 | 2 | 2:1 | 0 |

All native loss votes are zero. The .00894 W1 native
loss coverage ceiling includes every differing profile and
promotions past all incumbent keys. It drops to .00650–.00713 with
the hidden-absence sensitivity. This is already below the gate and
before any harm to correct answers. NP500 physical single-ring
direction relative to its signed wrong view is +.0435
[−.0833,+.1818] across 23 differing profiles. Neither joint products
nor radical ratios vote on these pairs. The exact-
drawing V4-plus-synonym overlap has ten W1 and five H1 pairs,
has no NP500 pairs and has zero truth votes.

Eight profile rows have competing O-sugar sites on the same
residue formula, counting distinct physical and native loss roles.
Five rows retain a matched foreign bag or the signed NP500 swap.
No radical ratio passes. The two roles can contain the same owner.
One W1 owner and two NP500 owners have an O-sugar motif plus
admissible observed energy steps within a differing candidate pair.
The broader per-owner count of homogeneous scalar energy steps
is 688/1,713 W1, 0/154 H1 and 152/500 NP500. These CE counts use
reported scalar values on one source/instrument/adduct cell. New
peak-ratio effects still require confirmed common energy units.
No motif-linked observed transition voted before or after reversing
the steps.

The exact-rival control uses the approved reference library,
the lead ceiling audit's exact and processed copy closure, and no
borrowed weights. The endpoint projection yielded 6,555 spectra,
with four cross-label copy groups disqualified. A different
acquisition of the exact W1 rival matched a negative-mode native-loss
scan after the ion, instrument, resolution, source, m/z, peak-count
and CE-match filters. Both right and wrong votes are zero.
H1 and NP500 supply no exact-rival matched scans for these paths.
This controls the implementation's best available alternative;
specificity under broad same-formula swap remains unidentified.

Preflight forecasts. Joint rules fire on fewer than ten W1 misses,
H1 direction stays unresolved, radical-ratio pairs are sparse, the
CE opportunity is below 40 W1 owners, and matched exact-rival
coverage is below 10%. These coverage forecasts all hold.
The single-ring branch fires more often than the joint branch,
with its three votes confined to the physical NP500 scope.
This is sparse evidence for deploying peak mass as an ordering signal.

Corrected job 29858 used 5.65 scoped CPU-s, 1.16 GB sampled scope
anon and 2.85 GB including file cache. The initial partial-correction
read used 9.83 CPU-s. Both used the existing graph, spectrum and
reference artifacts with no fits or GPU exposure.
[Reducer](../../data/tmp/ideate_chem_20261128/site.py) ·
[Results](../../data/tmp/ideate_chem_20261128/site-summary.log) ·
[Copy and standard receipts](../../data/tmp/ideate_chem_20261128/site-audit.json)

Failure locus: inputs. The common shelved acquisitions contain too
few observable site- and energy-specific events for this rule to
recover +.02. A wide, charge-conditional assignment grammar remains
a separate claim.
