---
date: 2026-12-11
line: discovery
arm: isomer-mechanism
status: completed
result: "TRAIN supplied-formula nearest ≥.80, 1,032. Removing shared bits changes catalogue pair win .58866→.58672, Δ−.00194 [−.00948,.00561]. Contrast uniform precision .57413 vs .57025 [Δ−.01627,.02402]."
topics: neural-ranker, inverse, retrieval-recall, eval-protocol
code: scripts/discovery/isomer_grade_probe.py
scratch: data/tmp/discovery_isomer_grade_20261211/
---

## 2026-12-11 · How does each matched inverse choose between closest isomers?

[38028](2026-12-11_discovery_refit-model-catalogue.md) saw much smaller gains
against the nearest compound than on its overall catalogue. The
[proposed energy](2026-12-11_discovery_isomer-energy.md) cancels shared
bits and gives query-dependent precision to four fingerprint channels and eight
residual heads. No earlier assay found comparing these margin components on
the 38041 TRAIN catalogue geometry.

After the [main judge](2026-12-11_discovery_isomer-grade.md) locks its
outputs, replay the closest Morgan-2 rival pairs, averaging across equal
closest rivals for each owner. Record relative error, tolerance agreement
and pair-order parity against both frozen score tapes. Keep the old and
new ranking records unchanged. Attribute each signed answer-minus-rival
margin to explicit bits and the learned representation. For shared bits in
joint and catalogue, the contribution comes entirely from unequal normalization
of the two drawings. Contrast must have exactly zero shared contribution.
Intervene by removing only the shared contribution, and separately compare
bit-only and representation-only rankings. For contrast, compare uniform
precision to the trained model on the exact same pairs. Report the effect
of uniform fingerprint precision, uniform residual precision, and both.
Ties get half credit as in 38028. Preserve the score tape within each
intervention by adding its score change to the issued scores. Scores from
hypothetical interventions can differ in scale, which can affect numerical
ties. Compare at ≥.65 and ≥.80 and include paired family intervals.

Prediction. Joint margins from shared explicit bits have nonzero mean absolute
value >.015. I expect removal to change fewer than .03 of nearest decisions
at ≥.80 and shift mean win rate by less than .01. Most ranking power should
come from the residual representation. I forecast a .012 benefit from learned
precision vs uniform at ≥.65, .005 at ≥.80, with limited ability to resolve
such small effects. This decomposition uses known answers and asks about
the fitted model on prescribed structure pairs. It does not simulate a
deployable policy, training intervention, new evaluation sample or board result.

Synthetic checks via cpujob 2 CPUs 3G 31s, estimated 2–5 CPU-s, .6 GiB RSS,
minimum 1.4 CPU-s/.4 GiB imports. The GPU replay uses mlq + gpuscope,
2 CPUs, 5 GiB RAM and 5 GiB VRAM, expected 5–13 s and .0036 CPU-h,
2.6 GiB host RSS and 1 GiB device. Minimum ~4s and 1.8 GiB host for signed
artifact loads and sparse reads. At most 18,137 distinct drawings × three
small tower projections, without any full catalogue rescoring. Use the
same physical input and publication hashes as the paired comparison.

### 2026-12-11 · Requested diagnostic before any outcome

[37991/37998](2026-12-11_discovery_refit-catalogue.md) found 1,272
differences in the reference drawing vs the catalogue representative of
the same metric key, 323 restricted to the torsion bits. Independently
verify these counts and the drawing-axis hash. Report near-pair results
for matching and divergent rows separately at both thresholds. Expect
weaker absolute nearest accuracy on alternative drawings. These are
pre-existing differences between populations. This contrast cannot
establish a causal effect of rewriting the same molecule. Also report
absolute candidate bit-count mismatch and the conditional effect of
removing shared-bit normalization on pairs of unequal cardinality.

### 2026-12-11 · Prior to replay

38070 passed all three decomposition, precision replacement and nearest-tie
tests, 1.80s pytest CPU run. Input pins 38057 fit 562a17e0, 38064 score
e97d8dd2, 38066 grade d2df5e37. 38066 disclosed weak closest-rival changes
and a decrease in overall relative performance when adding contrast.
Keep the original planned mechanisms and predictions. Run gpuscope 2 CPUs,
5G host, 5G VRAM, 29s cap given two 705 MB signed reads in addition to
the observed >4 s one-model loader and three towers. No other outcomes.

### 2026-12-11 · Measured margins and counterfactual scores

[38072](../../data/tmp/discovery_isomer_grade_20261211/mechanism.json)
SHA256 adff82caf108d040c62025c4a24efcc4d59c844e864f7b6ce7080dcbe475ea99,
[source](../../scripts/discovery/isomer_grade_probe.py) 8f54fcf8.
For 6,343 owners, 6,528 closest pairs and 12,201 distinct drawings,
all three replayed scorers reproduced every pair order and tie. Maximum
absolute score discrepancy 1.15e−5. The stricter cutoff retains 1,032
owners and 1,047 pairs. Each owner gets one vote, averaging closest ties.

| ≥.80 nearest win | Issued | Explicit only | Learned residual only | Remove shared |
|---|---:|---:|---:|---:|
| Joint | .57703 | .57607 | .56395 | .57025 |
| Catalogue | .58866 | .58818 | .58285 | .58672 |
| Contrast | .57025 | .58576 | .55814 | .57025 |

The shared explicit terms contribute .0560 and .0608 mean absolute
margin to joint and catalogue. Removing them improves 5 and harms 12
joint outcomes, Δ−.00678 [−.01461,.00104]. It improves 7 and harms 9
catalogue outcomes, Δ−.00194 [−.00948,.00561]. Intervals here and below
use the paired family sandwich. The density gap averaged 9.41 active
bits. Of 1,032 owners, 978 faced only closest rivals with unequal counts,
53 had only equal counts and one had both. Removing shared terms on the
978 shifted joint/catalogue by −.00716/−.00204 and on the 53 by zero.
This score intervention offers little support for assigning the nearest
errors to density normalization. A new fit could respond differently.

Contrast's shared margin is exactly zero by construction. Removing it
nevertheless moved the absolute score origin enough to change a single
tolerance decision at ≥.65, from .64423 to .64431 aggregate. No such
change at ≥.80. At ≥.65 the contrast bit-only and residual-only scores
were .61774 and .63119, both below .64423. The expected dominance of
the learned representation failed on the closest pairs.

At ≥.80, mean precision shares for Morgan-2, Morgan-3, atom pairs and
torsions were .496/.434/.001/.070. Mean exponentiated entropy was 1.78
of four channels and 5.57 of eight residual heads. Replacing learned
precision with equal weights gave .57849 on bits, .58188 on heads,
and .57413 on both. The latter shifted pair win by +.00388
[−.01627,.02402]. At ≥.65 equalizing both gave .64775, Δ+.00352
[−.00471,.01175]. Learned precision changed 731 of the 6,343 outcomes
relative to uniform on both axes without the predicted net benefit.

The target drawing classification reproduced the archived digest for
1,272 changes including 323 confined to torsion bits. At ≥.80, matching
rows (968) gave .57076/.58419/.56457 for joint/catalogue/contrast. The
64 divergent rows gave .67188/.65625/.65625, including 10 torsion-only
and 54 with other differences. At ≥.65, matching rows (5,954) gave
.64853/.64637/.64287 and divergent rows (389) .65039/.68166/.66495.
The prediction of weaker results on divergent drawings failed. The
small, nonrandom strata leave the causal role of a drawing change open.

Process 5.919 CPU-s, 2.653 GiB RSS, 1.240 GiB anonymous, 1.446/1.619
GiB device allocated/reserved. The measured scorer held the three models
and compact inputs concurrently. The sparse reads cost less anonymous
memory than the original allowance. Equivalent replays can request one CPU,
2 GiB anonymous and 3 GiB VRAM. No models, grades or submissions changed.

### 2026-12-11 · Retained diagnostic

The [38064 retirement](2026-12-11_discovery_isomer-grade.md) verified
the 107,289-byte 38072 report adff82ca and its grade and issuance links
before and after removing the dense score tape. The component summaries
remain. Exact margin replay requires regenerated scores.
