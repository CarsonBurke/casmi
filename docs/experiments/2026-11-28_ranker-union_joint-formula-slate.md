---
date: 2026-11-28
line: ranker-union
arm: joint-formula-slate
status: completed
result: "H1 top-five posterior-ordinal R@128 .63636 and normalized score merge .64286 vs legacy-first .69481. Score delta −.05195 [−.09617,−.01282], K512 −.02597 [−.06369,+.00676]. No merge policy beats legacy-first point recall at any cap."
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

## 2026-11-28 · Fixed-total-cap H1 result

All 154 queries and 143 families contribute. Five posterior formulas cover 151
truths and the first legacy formula covers 150. The scopes are proposal recall
before structure reranking.

| Total cap | V7, legacy first formula | Top five round-robin | Paired delta [95% CI] | Top five posterior ordinal | Paired delta [95% CI] |
| --- | ---: | ---: | --- | ---: | --- |
| 128 | .69481 | .57792 | −.11688 [−.17419,−.06135] | .63636 | −.05844 [−.10494,−.01351] |
| 256 | .80519 | .66883 | −.13636 [−.19595,−.07792] | .74675 | −.05844 [−.10596,−.01342] |
| 512 | .83117 | .76623 | −.06494 [−.11111,−.01987] | .81818 | −.01299 [−.04516,+.01370] |

The posterior rule gains two truths and loses four at 512. It issues 55,585 rows
against the one-formula policy's 38,814 under the same cap. Against legacy Stage-1
K128 it ties .81818 at K512, [−.08387,+.08000] paired. The earlier legacy K128 plus
V7 union still reaches .95455 with both source slates retained. The two tested
allocations spend within-formula depth faster than the extra hypotheses recover
truths. Neither measures the value of a learned cross-formula ranker or different
partition of the structure budget.

The shared encoder runs the spectrum trunk once per acquisition. On 150 shared
formula queries, its slope deviation from the fused path is at most .03125
and averages .000106. At K512 the within-formula prefixes share 38,612 of 38,615
keys. The same physical truth hits survive across all three cutoffs. The replay
preserves the original single-lane encoder as the exact-comparator path.

CPU 28598 prepared 753 lanes. GPU 28599 encoded in 25.8 s scoped, 31.63 CPU-s,
1.13 GiB peak VRAM, 1.645 GiB peak anon and 4.1% job-attributed GPU busy for
the whole one-batch replay. CPU 28601 issued 104,546 per-lane keys in 84.5 s
wall and 293.66 CPU-s with 1.231 GiB peak anon. Cold exact-key resolution
spent about 71.6 s and drove CPU above the registered range. CPU 28604
read all late labels and pairs in 4.71 CPU-s with .668 GiB peak anon.
H2 stayed sealed.

[Signed fixed-cap read](../../data/tmp/ranker_union_20261128/h1-multiformula/read/manifest.json) ·
[Usage](../../data/tmp/ranker_union_20261128/h1-multiformula/usage.jsonl).

## 2026-11-28 · Score-merge follow-up admission

Keep the five-formula offers, exact H1 inputs and cutoffs fixed. Score each candidate
with log formula probability plus its within-formula log softmax over the issued
prefix. Use the V7 listwise temperature eight. Also read unnormalized source-adjusted
V7 score divided by eight plus log formula probability as a score-offset sensitivity.
Compare both within the exact archived prefixes and keep the original allocation
read immutable. Predict normalized merging helps over the raw-score diagnostic,
with K128 remaining below legacy-first because the picker has too many ambiguous
formula hypotheses. Neither analysis knows the tail normalization beyond the prefix.

Read 104,546 keyed offers and the archived comparator once. Predict 4–9 scoped
CPU-s (floor 2.5), .60–.85 GiB peak anon, 1.5 GiB cap and two CPUs, 40 s bound.
Zero GPU. Write a separate `h1-multiformula/score-merge-read` receipt.

### Score-merge result

The initial read is unchanged. On the same 154 H1 queries the prefix-normalized
score merge reaches .64286/.77273/.80519 at total caps 128/256/512. Paired gain
versus legacy-first V7 is −.05195 [−.09617,−.01282], −.03247 [−.07237,+.00637],
and −.02597 [−.06369,+.00676]. Raw unnormalized scores reach .64286/.74675/.79221.
At K512 both issue 55,585 rows against 38,814 for legacy-first V7. Both recover
two new truths and lose at least six there. Temperature eight comes from the
residual listwise objective. The source-adjusted scale is uncalibrated across
formula lanes, and the normalizer covers only the issued prefix. This test
supports keeping these score merges out of replacement serving.

CPU 28613 used 6.57 CPU-s, .624 GiB peak anon and zero GPU.
[Separate score-merge manifest](../../data/tmp/ranker_union_20261128/h1-multiformula/score-merge-read/manifest.json).
