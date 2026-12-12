---
date: 2026-12-11
line: discovery
arm: isomer-mechanism
status: running
result: unknown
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
