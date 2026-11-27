---
date: 2026-11-26
line: codex-writer-pmi
arm: frozen-rank
status: completed
result: "Frozen rank weights preserve the original 512 draws, improve NP500 K64 right PMI .47957 to .48699 and fixed C3 PMI +.00715 NP500, +.00212 clean_z, but worsen NP500 K64 table_perm .13409 to .14380 (cap .100)."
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

GPU 27124 uses snapshot `3214b786f298`. The dependent CPU
job uses two threads, 1,850 MiB and an 85 s cap. It fits only
the admitted roles and publishes NP500 and fixed-pool C3 reads
from the precomputed frozen evidence.

### 2026-11-26 · Held result

GPU 27124 read 24,787 nominal right and 24,787 nominal swap
roles, plus 23,523 NP500 and 34,597 clean_z generated roles.
Its 174-s lease used 2.7 GiB anonymous, 3.2 GiB VRAM, and 7%
whole-lease GPU activity. First compile and host-side list
preparation dominated. CPU 27129 converged in 19 L-BFGS-B
iterations, using 9.91 CPU-s and 0.68 GiB anonymous. It bound
the unchanged native spectral inputs, score identities, and
all eight original portfolio files. The fit changed 41 token
coefficients by more than .01. Internal listwise loss fell
.9324 → .7350 and wrong-truth relative veto .9184 → .5117.
The reciprocal row loss rose .2707 → .3786.

| Matched blind read | Parent canonical | Parent PMI | Rank head |
| --- | ---: | ---: | ---: |
| NP500 right K64, 500 queries | .51174 | .47957 | .48699 |
| NP500 permutation K64, 500 queries | .17620 | .13409 | .14380 |
| NP500 fixed C3 self-rank | .16009 | .03833 | .04548 |
| clean_z fixed C3 self-rank | .06317 | .03988 | .04201 |

The fixed C3 changes over PMI are +.00715
[−.00097,+.01490] and +.00212 [−.00555,+.00995].
Generation uses the same raw 512-draw archive, with parent
recall@100 .408 for NP500 and .26016 for clean_z. Those
values describe the original generator, with byte-identical
inputs for both scoring modes. The learned token reweighting
regresses the permutation read by .00971 and remains above
the .100 cap. The full-shelf W1 lease was gated on this
control. Close the arm and retain the parent generator.
See [frozen feature manifest](../../data/tmp/codex_writer_pmi_20261126/frozen-rank/features.json)
and [fixed-pool and held read](../../data/tmp/codex_writer_pmi_20261126/frozen-rank/read.json).
