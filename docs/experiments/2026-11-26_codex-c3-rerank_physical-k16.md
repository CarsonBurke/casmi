---
date: 2026-11-26
line: codex-c3-rerank
arm: physical-k16
status: completed
result: "Physical K16 W1: writer + E2E RRF .69035→.69240, +.00205 [.00023,.00389]; writer + Omni .69221; all arms zero top-25 evictions."
topics: c3-absent-truth, eval-protocol, writer, shortcut-leakage
code: scripts/c3_rerank/k16.py
scratch: data/tmp/c3_rerank_20261126/physical-k16
---

## Prediction and decision

Measure the actual K16 comparative context on the same
blind W1 proposals. Keep the 549 requests, acquisitions,
writer prefix and archived guarded insertion actions of
the frozen proposal study. Score the retained rows in
an independently collated K16 bag with Omni V4 FP16
and E2E v7 without RAG at its native precision. Use
the fixed writer–reader RRF (k=10). Report full W1,
disjoint and C3 MRR@25 and paired contrasts to the
original writer and to nested K16 RRF from the K48 read.
Expect each physical K16 read to land within .001 of
its nested MRR, since the earlier nested W1 K16 and
K48 comparisons agreed. Compare changes in exact
issues and C1/C2 eviction on the fixed actions.

Audit post-v5 integration on the staged live path
from writer candidates through placement and fallback.
Identify any difference in served selection, scores,
dependencies and deployment precision. This frozen
W1 replay is a research comparator for that audit.
The shipped bundle stays at its pinned release.

## Compute

CPU projection reads the original edge and graph
manifests and subsets the 16-wide physical pairs.
It links existing graph, spectra and CountFP stores.
Forecast .004 CPU-h (floor .001), .65 GiB peak anon
(floor .35), 1.6 GiB cap and two slots. Read both
widths without regenerating spectra, molecules or
edge matches. One GPU lease for both readers. Omni
floor 5 GPU-s and E2E floor 18 GPU-s per 549-bag
cohort. Expect 20–85 useful GPU-s plus cold graph
setup and loading; 5.0 GiB process peak VRAM
(floor 3.7), 3.2 GiB host (floor 2.4). Declare 6.25
GiB device, 4 GiB host, four slots and 8m30.
CPU replay forecast .005 CPU-h, floor .002,
.8 GiB anon, 2 GiB cap and two slots.

[Frozen K48 experiment](2026-11-26_codex-c3-rerank_frozen-proposals.md) ·
[Verifier action calibration](2026-11-26_codex-c3-rerank_verifier-placement.md)

27052 sealed 8,643 candidate rows and 24,295 exact
candidate–scan pairs across 547 nonempty requests.
The other two requests remain in the denominator.
CPU staging measured .50 GiB anonymous peak and
12 s wall. The subset reuses all native matching,
graph and fingerprint tensors.

### Post-v5 seam check

At main 976d785c, use the seam in
`kaggle/writer/c3_pipeline.py` between the verified
`features.parquet` and `c3_issuance.issue`. The signed
16-query rehearsal reproduces its five issued keys
under the deployed `Placement`; the three routed
queries nominate 48 unique metric keys at K16 before
issuance. Their full writer pools span 5, 3 and 4
formulas, respectively. Preserve the full writer
posterior for slot economics. The optional verifier
can reorder its K16 prefix after fixing skip, count
and tie boundaries. A verifier failure should use
the original C3 action; the outer pipeline's existing
failure otherwise reverts to legacy +2q.

The actual deployed candidate posterior and ridge
displacement model differ from the historical
family-OOF W1 calibrator. Offline benefits transfer
only after comparison using held-out scores from
the deployed policy family or a new held panel.
The checked release fixture has no truth labels.
Its current counted pack holds incumbent candidates,
so it cannot score new writer graphs. A new staged
bundle needs independently signed Omni V4 and/or
E2E v7 and the exact base digest, plus counted
whole-query novel rows and a CountFP manifest bound
to its packed header. The staged runtime supports
the tuned backbone and bound CountFP interfaces.
E2E's Omni channels use the tuned backbone and
cannot stand in for the independent Omni V4 scores.
Run candidate, action/fallback parity and latency on
the new staged release before considering promotion.
The checked fixture and active release stay scoped
to their pinned inputs.

[Signed v5 rehearsal](../../data/tmp/kaggle_c3_live_20261126/rehearsal/active-v5/tree/writer/work/c3/pipeline.json)

### Three-reader diagnostic

Report one fixed three-way RRF (writer, Omni V4 and
E2E v7, equal weights and k=10) on the same K16
prefix for both physical and nested reads. This
adds one CPU-only ordering read before results
from the physical-width reader are opened. It
does not choose weights or placement from W1.

### Actual read cost

27055 produced finite scores for all 8,643 candidates
in both arms. The shared RTX 5090 lease took 395 s
with 2.8 GiB device peak and 3.7 GiB anonymous host
peak. Omni took 165.18 s including 146.71 s for cold
graph preparation. E2E took 198.22 s over 547 bags.
MemoryHigh throttling and cold graph setup limited
GPU duty to 4%, so this lease wall does not establish
latency on a staged release. The earlier paired
SM75-head probe on that 5090 measured 81.4/84.8 ms
per warm bag at K16/K48. Physical T4 latency remains
unmeasured. The K16 projection occupies 1.2 MiB and
links the signed K48 graph and CountFP evidence.

### Exact replay

CPU 27063 replayed all 2,736 strict W1 queries using
the archived guarded actions and the actual 16-row
verifier context. Peak anonymous memory was .85 GiB.

| K16 ordering | Strict | Disjoint | Truths issued | Top-25 evictions |
|---|---:|---:|---:|---:|
| Writer control | .69035 | .65937 | 130 | 0 |
| Writer + Omni RRF | .69221 | .66137 | 137 | 0 |
| Writer + E2E RRF | .69240 | .66206 | 138 | 0 |
| Writer + Omni + E2E RRF | .69207 | .66175 | 138 | 0 |

The two-reader E2E arm adds +.00205 [.00023,.00389]
over writer, with family resampling. Physical K16 and the
nested K16 E2E from a K48 context differ on two queries,
+.00005 [-.00004,.00019]. Omni and the three-reader arm
match their nested comparisons on every query. The
additional Omni leg is unnecessary for this frozen-policy
read. Release parity and T4 timing remain
separate qualification steps.

[Exact replay](../../data/tmp/c3_rerank_20261126/physical-k16/report/report.json)
