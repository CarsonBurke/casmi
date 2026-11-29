---
date: 2026-11-28
line: ideate-reach
arm: masked-prior-support
status: completed
result: "On 131 routed z_np misses, NP36 native strict grammar adds median .0328 sequence nats, zero known path vetoes, no spelling mass above .00044, and no pair-win gain."
topics: generation, writer, formula-adduct, c3-absent-truth
scratch: data/tmp/ideate_reach_20261128
---

## 2026-11-28 · Predictions before grammar replay

The graph-only NP36 checkpoint assigns median −36.60 log probability
to the known enumerated spellings on 131 z_np residuals without decode
masks. [Prior read](2026-11-28_ideate-reach_formula-prior-support.md)
The clean V5 baseline uses the ordinary heavy-inventory mask. The
spectral NP evaluator will use native strict SMILES unless evaluating
the nonstrict baseline. Comparing raw and masked likelihood under the
same NP36 logits distinguishes changes in the probability denominator
from learning the correct connectivity. The old
[decoder-law record](2026-11-20_legacy_d22-paired-cuda-bf16-and-fp32-verification-of-the-saved-path.md)
verified incremental FP32 on one path. This experiment measures all
fixed truth and rival paths under exact legal-prefix replay.

Use the same 1,098 strings, same formula input and qualified NP36
checkpoint as the unmasked read. Score BOS to EOS with full logits,
ordinary inventory mask and then strict grammar. Advance the native
state only while the actual prefix is legal. Rejected spellings get
zero path probability. Equality of the unmasked results against the
prior receipt is a precondition. Strict masks never change the
checkpoint, targets, formula or slate. Count individually blocked
truths at all inspected spellings and rerank fixed rivals with the
same mask. The finite spelling sums remain lower bounds in each
prior-only distribution. Predict a median ≥2-nat normalization gain
on supported residual truths, fewer than 10 wholly vetoed truths and
fewer than five with evaluated mass above .00044 in either mode.
At least 20 truths above the mass scale would reopen a sampling-law
lever. No evidence of graph-key reach follows from path mass alone.

Forecast 45–120 CPU-s, floor ~40 for 1,098 formula-only decoder
forwards plus native mask replay, two CPUs, ≤1.5 GiB anon,
2.5 GiB cap and 145s wall. No fit, GPU or new proposal draw.

### 2026-11-28 · Result

All 1,098 spelling paths were evaluated. All 204 reference canonical
unmasked likelihoods match the previous CPU read exactly. Among
the 131 residual truth keys, the heavy inventory mask improves
canonical NLL by median .00698 nat and strict grammar by .03279 nat.
No residual truth canonical path is vetoed. No evaluated spelling sum
reaches .00044. The maximum among residuals is 7.75e−8 unmasked and
7.92e−8 strict. The median ≥2-nat normalization prediction fails
by a factor of about 61, while both low count predictions hold.

Against the same 122 four-rival menus, unmasked and ordinary formula
pair-win are each 18.24%, and strict grammar gives 18.03%. This
likelihood diagnostic changes no draws, and the gain on known
spellings supplies no exact-key rank improvement. A serving mask
could still reduce invalid off-path proposals and improve total
validity. It cannot explain the four-orders-of-magnitude gap
between the tested spelling sums and the nominated threshold.
The final spectral comparison should pair the strict NP treatment
with a strict native control so the effects remain attributable.

CPU 29989 used 72.09 CPU-s and 1.078 GiB anon. Registered receipt:
masked-prior-support.json.

Failure locus: objective for masking as a standalone source of truth-path mass
