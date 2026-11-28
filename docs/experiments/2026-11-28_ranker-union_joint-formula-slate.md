---
date: 2026-11-28
line: ranker-union
arm: joint-formula-slate
status: planned
result: unknown
topics: formula-adduct, shortlist, retrieval-recall, eval-protocol
parent: 2026-11-28_ranker-union_formula-picker.md
scratch: data/tmp/ranker_union_20261128/h1-multiformula/
---

## 2026-11-28 · Before the read

Score exact source-adjusted V7 candidates within the five highest raw spectrum
formula hypotheses. Preserve the signed H1 physical spectrum and analog context
and encode each acquisition once. Carry each formula rank and calibrated probability
alongside the V7 score. The diagnostic compares two fixed ordering rules for a
single metric-key-deduplicated slate under 128, 256 and 512 total candidates.
Neutral interleaving spends one available slot per formula in posterior order.
The posterior-weighted rule uses formula probability times 1/(r × (r+1)), where
r is the candidate's V7 rank within its formula. Both are frozen before the join
with truth and retain the same global budget.

Compare with V7 nominated using the first readable legacy Stage-1 formula, at the
same total K, on the same 154 H1 queries. Keep legacy Stage-1 K128 as an additional
reference. Predict the neutral rule gives up more within-formula depth than the
added formula coverage offsets, particularly at K128. Predict posterior weighting
retains more recall than uniform interleaving. An all-formula oracle and a truth-
admitted candidate would each answer a different question. Evaluate paired family
intervals, proposal recall, and the reached-but-missed split. H2 stays sealed.

The first formula experiment reached .9805 H1 formula coverage at five, compared
with .9740 for the legacy selector's first formula. Its W1 raw and NP500 results
are .9282 and .8620 at five. Formula coverage upper-bounds structure proposal.
A fixed slate comparison is necessary before the ranker has trainable candidates.

### Admission

The label-free census covers all 154 physical queries, 753 hypothesis lanes and
712 distinct native formulas. It projects 456,754 drawing pairs and 454,165
primary-identity pairs. All lanes have native entries. The largest contains
17,771 drawings. The K512 per-lane prefix has no more than 104,546 exact metric-key
offers before the global cap. This permits both frozen policies from one tape.

Plan preparation and late read at 2–12 CPU-s each and .60–.90 GiB anon. Encode
one 154-query spectrum batch and four or five formula-conditioned B192 head
batches. The warm device-work floor is one trunk pass and those heads, about
.05–1 GPU-s, with 2–8 GPU-s budget for the loaded path and cold compile separately.
Predict 5–25 CPU-s scoped plus compile variance, up to 1.7 GiB anon and 1.5
GiB VRAM. Declare 2.3 GiB host, 2 GiB VRAM, two CPUs and a 90 s bound.
Score the 456,754 draw pairs once and use a shared exact-key prefix. Predict
45–240 CPU-s including cold lookups (floor about 16), .9–2.2 GiB anon,
3 GiB cap, four CPUs and 180 s attempt wall limit. Preserve archived matching
formula slopes as an inference parity control without a separate encoder run.
