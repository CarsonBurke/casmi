---
date: 2026-11-25
line: iso-rag
arm: diffspecnet-w1-ab
status: completed
result: "On 97 W1 NP nonmembers, localized ions add .01203 [0,+.02805] over typed shuffle on Morgan; the v4 overlay is −.00533 [−.03497,+.01631] vs native."
topics: analogs, metric-key, library-matching, eval-protocol, forward-model
code: scripts/iso_rag/diffspec_ab.py
scratch: data/tmp/iso_rag_20261125/diffspecnet-w1-ab
---

## 2026-11-25

The fixed W1 autopsy measured +.04004 on 97 NP nonmember bags
when a second measured R25 owner confirmed an exact edit, and
+.00905 against the stronger Flash⁴-weighted Morgan mean.
Replay the latter and test whether site-localized fragment matches
offer incremental ranking evidence on the same frozen owners and
candidate identities. Also apply the fixed second-owner bonus
to the frozen v4 score quantiles as a separate diagnostic. This
uses an intervention scale chosen before the read and the same
97 bags used for the earlier witness diagnosis.
[Witness record](2026-11-25_w1-autopsy_donor-edit-alignment.md)
[Prototype](2026-11-25_iso-rag_diffspecnet.md)

Keep all 12,416 candidates and 97 bags in the denominator. Select
the two highest-Flash distinct certified witness owners for each
of the 66 multiply witnessed candidates, breaking ties by signed
slot. Reuse the consensus increment of .5 times second Flash.
Only compare independently admitted, same-adduct protonated or
deprotonated reference/query pairs. Bind physical scans, corrected
keys, native candidate graph order and the signed donor drawings.
Require precursor-delta consistency. Compare direct and matched
whole-formula shifts with exclusive reciprocal peak matches. Use
only direct alignment if shifts cannot be distinguished from zero.
Within a matched ion sum over all compatible jointly formula-indexed
cleavages, each equally weighted. Score probability that both
fragments stay in the stable MCS core for direct ions or overlap a
modified region for shifted ions. Include formula-only support and
an element/charge-stratified site shuffle on the exact same mapped
coverage, intensity weights and peak slots. Weight donor features
by raw Flash and average over the fixed two witnesses. Add each
feature at the same fixed .5 weight to the consensus control.
The soft sum tests the differentiable event without training a
new head. Partial shifts and learned cleavage weights stay open.

Predict a positive consensus increment over mean on this replay
and a smaller, uncertain perturbation to v4. Only seven held truths
have two distinct edit witnesses. Expect limited compatible,
MCS-resolved coverage and no claim of deployment unless the soft
read beats both controls on additional panels. The native scores
are the packaged flagship before this W1 diagnostic. No GPU
and no fitted coefficient. CPU upper bound is 132 signed pairs
and one second of MCS search per supported unique pair plus
scanning the signed raw store hashes. Forecast 20–165 CPU-s
(minimum 8), 1.2–2.4 GiB peak anon (minimum .65), four CPU slots,
6G cap and a 420 s attempt. No retriever pretraining.

CPU 26349 verified the signed inputs, then stopped after 13 s on
a Polars join that specified both the shared and separate key
arguments. Use the explicit left and right joins for physical donor
owners, with the same resource bounds and predictions. Formula-compatible ions of accepted mapped pairs contribute to support. The localized feature further
weights them by compatible fragment-mask mass, making the
same-scale atom-shuffle contrast the primary localization falsifier.

### Frozen W1 result

CPU 26354 used 10.12 CPU-s over an 18 s lease, peaking at .85 GiB
anon and 2.60 GiB inclusive. All 132 physical pairs have compatible
ions. MCS returned admitted embeddings on 119 pairs. There were
2,683 matched ions including 116 shifted. The two highest-Flash
witness owners use the same signed query acquisitions as the
Flash archive.

| Arm | MRR@25 |
| --- | ---: |
| Flash⁴ Morgan mean | .24066 |
| Mean plus second-owner confirmation | .24971 |
| Confirmation plus formula-only support | .24542 |
| Confirmation plus soft localization | .25487 |
| Confirmation plus typed atom shuffle | .24284 |
| Frozen v4 R25 | .61589 |
| Frozen v4 R25 plus confirmation | .60546 |

Soft localization adds +.01203 over typed shuffle [0, +.02805]
and +.00945 over formula-only [0, +.02746]. It changes the bare
confirmed arm by +.00515 [0, +.01579]. These 95% intervals resample
the 86 families. The v4 confirmation overlay is −.01043
[−.03921, +.01254]. The fit-free W1 comparison supports localized
signal on the weaker reader with low query support. It leaves
transfer, partial shifts and a learned candidate readout open.
[Signed measurements](../../data/tmp/iso_rag_20261125/diffspecnet-w1-ab/read.json)

### Frozen v4 overlay sensitivity

Use the cached physical-pair feature table. Replay the three
localization arms on the v4 rank-quantile control with exactly
the registered .5 confirmation and .5 feature weights. The
earlier negative confirmation result motivates this check on
the stronger model. Expect no decisive gain over native v4.
This is a late sensitivity on the original cohort, with no
new peak data, search, learned coefficient or GPU. Estimate
1–4 CPU-s, minimum .7, .5–.9 GiB anon, minimum .35, two slots,
2 GiB cap and 45 s per attempt.

CPU 26356 replayed the cached arms in 6 s with .63 GiB anon.
V4 MRR@25 was .61589 baseline, .60546 with confirmation,
.59564 with formula-only, .60890 with typed shuffle and
.61057 with localization. Localization improves the formula
overlay by +.01493 [+.00005,+.03777]. It changes the
typed-shuffle overlay by +.00167 [−.00014,+.00543] and the
unmodified v4 by −.00533 [−.03497,+.01631]. Absolute performance
does not pass the flagship A/B. In the weaker Morgan read,
localization improved one query over confirmation alone and
three over typed shuffle, with zero losses in either contrast.
These are fixed overlays on the same 97 W1 bags.
[Overlay report](../../data/tmp/iso_rag_20261125/diffspecnet-w1-ab/v4-overlay.json)
[Replay code](../../data/tmp/iso_rag_20261125/diffspecnet-w1-ab/replay_v4.py)
