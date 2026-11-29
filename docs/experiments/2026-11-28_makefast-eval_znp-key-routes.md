---
date: 2026-11-28
line: makefast-eval
arm: znp-key-routes
status: completed
result: "On 10,000 signed z_np drawings exact keys averaged 30.79 CPU-ms, 98.70% in canonicalisation. A 256 cap changed 103 keys and guarded fallback cost 26.0% more. Parent collisions missed 16 of 105 duplicates; the existing skeleton gate retained all 105."
topics: speed, metric-key, kaggle-serving
---

## 2026-11-28 — Exact alternatives for generated z_np keys

Use the signed log-joint proposal tape from the
[z_np preparation](2026-11-28_makefast-eval_pool-key-preparation.md).
Recompute and time the 10,000 distinct drawings selected with a fixed
seed, against the exact ordered S14 digest. Measure parsing and stereo
removal together, RDKit tautomer canonicalisation, and InChI keying.
Compare raw standard InChIKey14, InChI with the keto/enol and 1,5-tautomer
options, a 256-tautomer and 256-transform cap, and the same cap with
fallback to full enumeration whenever the cap stops the search.
Measure direct key equality and the per-row CPU cost of each route.

On the complete 41,797-row tape, compare exact duplicates in each
query to keying only rows in repeated raw InChIKey14 and formula groups.
Run the same check with the existing heavy-atom skeleton condition
used by `chem.key_duplicates`. Read exact reference keys from the
verified store. Count missed and extra duplicate decisions with
fixed tape order, and estimate the canonicalisation work retained
by each gate. The collision gates answer within-query duplicate
queries. They do not produce a full metric-key tape.

Predict most exact CPU time in tautomer canonicalisation. The prior
four-worker read took 532.71 s wall, or 12.75 ms wall per row. The
fully busy four-worker ceiling from that read is about 51 ms CPU per
row, so allow 300–510 CPU-s for one exact pass on 10,000 draws.
Predict 120–330 additional CPU-s for the bounded and direct
comparisons and 10–35 CPU-s for the full collision scan. A latency
minimum for this workload is one full exact sample plus one cheap
parent and skeleton pass over the whole tape. Use two CPUs, zero
GPU, and a 560 s limit. Predict .75 GiB anonymous memory against a
.42 GiB floor, and declare 2.5 GiB. Prior capped-key witnesses
found differences at both 256 and 500 limits. This checks the
generated tail and the guarded fallback on the exact inputs at issue.

[Profiling and parity driver](../../data/tmp/makefast_eval_20261128/profile_znp_exact_routes.py).

### 2026-11-28 — Results on the signed z_np tape

Job 29666 rederived all 10,000 sampled keys exactly. They averaged
30.79 CPU-ms per drawing (approximate 95% interval 29.26–32.32),
with median 2.90 ms and P99 372.11 ms. Tautomer canonicalisation
took 303.92 of 307.91 CPU-s (98.70%). Exact InChI after
canonicalisation took 2.79 CPU-s (0.91%). The separate four-worker
preparation measured 532.71 s wall with 38,846 misses. The 12.75
ms per input from that run is an elapsed-time rate across the
pool. The profile used 476.91 scoped CPU-s in 246.61 s, with
.437 GiB peak anonymous memory.

| Full-key route | Disagreements out of 10,000 | Mean CPU-ms per drawing |
| --- | ---: | ---: |
| Exact RDKit with standard InChI | 0 | 30.79 |
| Standard InChIKey14 of the uncanonicalised drawing | 1,088 | |
| Direct InChI with keto/enol and 1,5 tautomer options | 6,806 | |
| 256 tautomers and 256 transforms | 103 | 14.04 |
| 256 with full exact fallback for incomplete enumeration | 0 | 38.80 |

The bounded search completed on 8,698 drawings. The guarded estimate
charges the measured bounded search on every drawing, then the full
default route where enumeration stopped early. It costs 26.0% more
on this sample. There is no release-law change.

On all 41,797 `log_joint` rows, keying only repeated raw parent and
formula groups would have keyed 159 drawings and missed 16 of the
105 exact duplicate decisions, in 10 queries. Exact keying within
repeated heavy-atom skeleton groups recovered all 105 decisions,
with no extras, using 843 distinct drawings across 845 rows.
Computing skeletons for all drawings took 6.98 CPU-s after parsing
and stereo removal (5.01 CPU-s). The timing-sample estimate for
exact chemistry on the 843 drawings is 13.23 CPU-s, including those
drawings' parsing. This comparison applies to within-query
deduplication in the signed tape order. The frozen release writer
already applies its own skeleton gate to slot deduplication.

The archived z_np truth reader has an even narrower comparison.
In either signed ordering, joining on query and formula kept 8,982
rows and its exact skeleton check reduced that to 36 rows (34
unique drawings). It retained all 19 exact matching rows. Those
rows reproduced the archived 17 raw hits and top-25 counts of 11
for `logp` and 16 for `log_joint`, with the same MRR25. The raw
parent gate recovered all 19 hits in this limited truth comparison.
The full duplicate comparison exhibits distinct raw parent keys
that converge under the metric, so the parent gate cannot be a
general exclusion rule.

The producer's ordered full-key receipt still needs all keys.
The sampled rate implies 1,285 CPU-s of exact chemistry for
41,720 fully cold drawings (approximate 95% interval 1,221–1,349),
before lookup, process overhead and cache writes. That is 321 s
at ideal four-core utilisation. The observed local wall cost was
533 s. A physical T4 notebook measurement must cover the hidden
drawing count and host CPU grant as well as the other stages. Use
the precomputed asset for fixed catalogue rows and budget exact
keying on newly generated rows.

[Profile receipt](../../data/tmp/makefast_eval_20261128/znp-key-routes.json) ·
[Per-drawing timings](../../data/tmp/makefast_eval_20261128/znp-key-routes.parquet) ·
[Truth-rank comparison](../../data/tmp/makefast_eval_20261128/znp-truth-key-routes.json) ·
[Truth-rank driver](../../data/tmp/makefast_eval_20261128/check_znp_truth_key_routes.py).

### 2026-11-28 — Make the full key receipt optional

The producer now emits drawing tapes without exact key preparation.
The read matches the signed truth by query and uses `keys_sharing`
to gate the candidate–truth comparisons by composition and heavy
skeleton. It treats the empty key as a nonmatch. This checks all
drawn formulas. The signed tapes contained no exact matches outside
the previous same-formula branch. Run `proposals --audit-full-keys`
to publish full key receipts offline and `read --audit-full-keys`
to verify them cache-only when needed.

Job 29726 started with an empty scratch key store. Both complete
41,797-row proposal tapes remained byte-identical. The producer
took 10.79 s with zero keys. Truth reading took 2.37 s for both
orders together and computed 34 exact keys. Both per-owner rank
buffers matched the complete-key reference exactly. Historical
MRR@25 was .019644086 for `logp` and .032780768 for `log_joint`,
with no changes to other archived metrics.

Separately, `key_duplicates` found exactly the same 105 rows to
drop as complete keying in each order. The derived distinct top-25
Parquet bytes matched in both orders. The scratch store ended
with 856 keys across both operations, including the truth pass.
All drawings on this signed tape have valid exact keys. A
skeleton gate proves duplicate equivalence, while validity for
arbitrary future issuer drawings still needs its own check.
The offline read verified both prior receipts and rejected a
mismatched ordered-key digest.

[Cold gated parity](../../data/tmp/makefast_eval_20261128/znp-gated-full-parity.json) ·
[Offline verification driver](../../data/tmp/makefast_eval_20261128/verify_znp_offline_audit.py).
