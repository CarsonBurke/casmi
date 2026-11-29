---
date: 2026-11-28
line: ideate-order
arm: ordinal-activation
status: completed
result: "Fractional neutral-loss depth orders reported scalar activation on W1 .979 [.902,1.000] (679/1,713), NP500 .945 [.903,.979] (145/500). Raw precursor survival .904/.845. H1 0 matched CE pairs. W1 eligible all-rank oracle +.03655. Three forecasts hit."
topics: forward-model, instrument-shift, spectrum-density, eval-protocol
---

## 2026-11-28: ordinal-activation (ideate-order)

### Cycle 11 · Predictions before the read

Rather than infer absolute CE from the spectrum and substitute into
an old model, test if we can recover a portable order of activation
within a bag. W1 and NP500 candidates and labels stay fixed. On
each owner select the widest pair of scalar reported CE values
separated by at least five units within the same source, domain,
resolution and adduct, excluding stepped and unreported CE. Choose
ties by signed scan order. Predict that the higher reported energy
has higher sqrt-intensity-weighted fractional neutral loss over
the observed fragments, excluding the precursor window (<5 Da).
Compare that orientation with lower measured precursor survival
(the raw intensity fraction within 15 mDa of measured precursor).
Ties score half. Include all paired owners in denominators and
keep transport panels separate. This uses only ordering within a
collection, with reported CE as the audit target.

Predict with P=.75 that W1 depth direction reaches .65 across
eligible owners. Predict P=.65 that NP500 depth trails W1 by no
more than .05. Predict P=.65 that depth beats precursor survival
on W1. Kill the depth-only proxy if it fails either absolute or
transport direction; a useful result would establish one
acquisition variable rather than a ranking gain. Record the
weighted native ordering headroom where activation could be
ordered before any graph-conditioned intervention. 4–25 CPU-s
(floor 1 for peak reductions), under .8 GiB anon. No fit or
GPU. H2 stays sealed.
[Frozen acquisition baseline](2026-11-26_codex-tta-cal_frozen-acquisition.md)

### Result

All three forecasts hit. W1 supplies 679 matched endpoint pairs
and NP500 145. W1 raw neutral-loss depth gets direction .979
[.902,1.000], and precursor survival .904 [.807,.921]. NP500
depth .945 [.903,.979], survival .845 [.803,.882]. W1's timsTOF,
Orbitrap and QTOF slices give .993 (556), .917 (72) and .918
(49) depth direction, respectively. NP500 timsTOF is 1.000
(68) and QTOF .896 (77). The W1 plateau-like upper interval
reflects correlated family strata. H1 has zero recorded CE
comparisons under the same selection.

This is unusually strong evidence for the simple ordinal proxy
under matched acquisitions. The widest scalar CE pair is a
selected high-contrast endpoint test. It does not calibrate
adjacent reported energies, different adducts, or genuinely missing
CE. Across eligible W1 owners, even perfect all-rank repair
recovers +.03655 because timsTOF cases already rank better.
The mechanism cannot earn that oracle by estimating CE alone.

Failure locus: none

Use the exact endpoints for a fixed test of candidate predictions
for the observed shared-fragment turnover. Stock forward density
can be wrong even when the order of activation is well observed.
MLQ 29877 and 29884 reused the existing measured peak stores
and recorded selected endpoints. [Reproducer](../../data/tmp/ideate_order_20261128/activation-order.py) ·
[Receipt](../../data/tmp/ideate_order_20261128/activation-order.json)
