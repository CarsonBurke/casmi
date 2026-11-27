---
date: 2026-11-26
line: codex-writer-pmi
arm: frozen-rank
status: running
result: unknown
topics: writer, training-recipe, shortcut-leakage, c3-absent-truth, generation
scratch: data/tmp/codex_writer_pmi_20261126/frozen-rank
---

## 2026-11-26 · Frozen writer and relative swap objective

The [NP/switch fit](2026-11-26_codex-writer-pmi_np-switch.md)
lowered held NP500 recall@100 from .354 to .280 on the same
256 historical draw slots. Its held swapped truth scores fell
20.53 nats and its mean rival scores fell 32.85 nats. A
wrong-truth penalty on the absolute level cannot stop that
relative reversal.

Freeze all analog v4 24k weights and leave its generation
archives unchanged. Reuse the signed v2 fit/development
menus. Each token supplies the difference between its
spectral and formula-only log probability. Sum signed
support and contradiction separately by token ID. Learn
a positive bounded coefficient for each term, anchored at
one by a quadratic penalty. The model receives no candidate
source, additive token term or formula-only ranking score.
Its formula-only output is identically zero. Real swapped
spectra can still provide a biased score, which the held
permutation gate tests.

Use listwise CE and reciprocal same-drawing scan contrast.
For the direct rejection term, penalize a swapped truth
when it outscores that wrong query's own signed catalogue
NP rival. Omit the authentic truth of the wrong acquisition
from this term. This supervision compares wrong-condition
ranking directly and retains the original fit cohort's
same-ion and copy-disjoint lineage. Encoder evidence is
blind for all comparisons. Score unweighted parent PMI and
canonical logp from exactly the same tape.

Predict NP500 right K64 +.01 or more over unweighted held
PMI and permutation MRR below the parent .13409. The strict
gate remains .100. Expect fixed C3 self-rank to improve over
the matched blind PMI baseline on at least one panel. Pin
the original parent draw archives, seeds and reach tables
to prove unchanged 512-draw generation. An initial failed
gate closes this treatment without a full-shelf W1 lease.

One frozen dual teacher-forcing pass per canonical roster
role. The upper work bound is 64,000 NP500 roles across
the right and swap K64 lists and 58,120 deduplicated C3
roles. Expect 25–55 useful GPU-s and a 230 s cap including
cold compilation. The existing v2 NP500 scored a full
303,087-row mixed right lane in 74 s including formula
prior. Allow 3,050 MiB host and 4.0 GiB VRAM, versus 1.9
GiB host and 2.9 GiB VRAM on the measured native score.
The small deterministic CPU fit and fixed-pool reductions
need about 12–25 CPU-s and 1.1 GiB anonymous. No new RDKit
work or regeneration is needed.

CPU 27122 passed 11 targeted tests, including zero formula-only
score, support/contradiction routing, and a gradient check that
the relative veto touches the swapped truth and matched NP
rival while the wrong acquisition's own truth has no veto
gradient. The live frozen reader will exercise the real role
shapes and the original parent candidate archive.
