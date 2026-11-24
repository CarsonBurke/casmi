---
date: 2026-11-20
line: omni2
arm: why-omni-s-selection-gain-did-not-reach-the-w1-rows
status: legacy
result: gain did transfer: W1 same-formula omni-full2 minus kin +.046 [.035,.057], but still -.018 vs leaky fwd_readout; omni + writer .637 vs omni .441, writer .542; c2 in-sample on omni units (pmi AUC .989 vs .827 held out)
topics: omni, dev-panels, decision-layer-2q
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 21045 at b2b89c7b
---
### 2026-11-20 · omni2: why omni's selection gain did not reach the W1 rows · CPU, archived reads

The gain did transfer. The .292 against .308 comparison set omni
against fwd_readout, which is fwd_ll plus a learned readout (+.062 over
fwd_ll). Omni's own base, kin, sits at the fwd_ll level (−.004). On
identical W1 same-formula rows, omni-full2 minus kin is +.046 [90% CI
.035, .057]: np/pub +.043, e180 +.052. Its selection gain was +.037.
Omni-full2 minus fwd_readout is −.018 overall: e180 +.001 [−.02, .02],
np/pub −.022. 48 pub queries went unscored under the old spectrum
filter (fixed by 278f1a0). Reading only the scored queries gives the
same gap. [W1 report](data/e2s/omni/w1/report_omni-full2_kin.json)

**Complementarity.** Z-scored sums on the W1 same-formula rows:

| scorer | all | e180 C2 |
|---|---|---|
| omni | .441 | .770 |
| aligned writer | .542 | .778 |
| omni + writer | .637 | .862 |

On bench v3 e180/C2, restricted to the rows omni scored:

| scorer | RR |
|---|---|
| omni | .741 |
| c2 q | .732 |
| omni + 2 z(q) | .817 |
| stage2 | .838 |
| stage2_q | .861 |

Scripts: `data/tmp/omni2_20261120/`.

**c2 is in-sample on omni's training units.** On kgroups members (c2
trained on them), pmi AUC is .989 and q AUC .992. On held-out eval
truth-formula lists they are .827 and .960, with the prior at .848.
The bench's train bags are c2rank training bags too. So a fusion weight
fit on either set would over-trust c2. Instead the inverse channel is
trained inside omni's objective: J, `casmi.omni.inverse`, preset
omni-inv.

**Fusion with c2 is set aside here, not closed.** Nothing lost in a
measured run. The obstacle is measured: c2's scores on omni's training
units are in-sample (AUC .989 against .827 held out), so a weight fit
there would over-trust c2.

The better version fits the fusion weight only where c2 is out of
sample. One option is the held-out evaluation lists, where the .827 AUC
was measured. The other is cross-fitted c2 scores over folds of the
groups. Either keeps the fused score's c2 term honest.

The cheapest test needs CPU only. Fit the single z(q) weight on the
held-out lists, then read omni + w z(q) on bench and W1 rows against
omni + J. The test is pending J's run, so both fusions can be compared
on identical rows.

