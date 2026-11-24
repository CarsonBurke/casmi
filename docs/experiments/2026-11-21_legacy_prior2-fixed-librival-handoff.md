---
date: 2026-11-21
line: legacy
arm: prior2-fixed-librival-handoff
status: completed
result: 31 fixed NP C2 librival pairs: plant prior prefers truth on 19/31, PubChem popularity on 26/31 (plant-only correct 3, popularity-only 10); none of 31 truths obscure under the metric-key gate, so the narrow plant arm has no support
topics: popularity, catalogue-prior, library-matching
parent: 2026-11-21 · prior2 M1 · Selection and complementarity on the series panels
moved_from: ABLATIONS.md line 30280 at b2b89c7b
---
### Prior2 · fixed librival handoff

**Registration.** Join the 31 NP C2 rivals frozen under librival's
matched LIB +2q shortlist to the strict prior2 ordinal scores by
query, formula and metric key. Keep the rival frozen before any
prior read. The 19 pairs with both LR variants remain a separate
subgroup. No spectral ranker is fitted here. At least 25 pairs
should have both keys in the matched eval_v2g truth-formula
roster. Expect the plant score to prefer the truth on 45–70%
of supported pairs and at most five rivals below the registered
PubChem popularity edge of 1.5. Check candidate-side applicability
of the obscure-only feature for each endpoint, including whether
both, neither or only one would receive the score. An annotated
truth can be obscure. Treat the chemical type as descriptive.
One signed roster and NP sidecar projection plus narrow static
metadata for the matched rows. Estimate 2–12 CPU-s, <.7 GiB anon,
<.5 GB physical reads and zero GPU in an idle agents.slice scope.

Resolve any uncovered spellings through the existing shared key
cache before pooling, so an alias can affect its key's utility.
The fallback may scan the compressed cache even for few spellings.
With fallback, the allowance is 12–45 CPU-s, <.9 GiB anon and
<1.6 GB physical reads.

For gate coverage also test each drawing separately. A key is
eligible if any of its physical aliases falls below 1.5. Count
keys with aliases on both sides of the edge and plant-only versus
popularity-only correct pair decisions before assessing complementarity.
The replay has the same projection and resource allowance.

**Result.** All 31 fixed NP C2 pairs match by query, metric key
and formula, with zero unresolved drawings in the matched query
slice. Plant prefers the truth on 19/31 and static PubChem
popularity on 26/31. They have three plant-only correct pair
decisions and ten popularity-only. On the 19 common-LR pairs
the corresponding counts are 11 and 16, with two plant-only
correct decisions. All 31 truths and 28 rivals are annotated.
By descriptive type, plant prefers the truth on 4/10 positional,
1/1 glycoside and 14/20 other same-formula pairs.

The obscurity gate changes scope if applied to each drawing.
Using the strongest recorded popularity per metric key, none
of the 31 truths and only one rival is obscure. At least one
alias falls below 1.5 for 15 truths and ten rivals. All 15
such truths and nine of those rivals have another drawing
above the edge. Thus a drawing-local gate would activate on
16 pairs, including nine pairs where both keys activate. Treat
obscurity as a metric-identity property before applying the
score in the proposed W1 fit. A draw-local gate would be testing
alias coverage as well as obscurity. Under the metric-key gate
the cohort has essentially no support for the narrow plant arm.

This is a pair alignment on rivals selected by the historical
fused shortlist. It provides no refit or end-to-end RR effect.
The completed read used 2.27 CPU-s, .39 GiB peak anon and no GPU.
The score and roster inputs carry release digests. Static
metadata was projected by ordinal and its query, standard key
and drawing agree exactly with the matched roster.
[Reader](scripts/prior2/librival_handoff.py) ·
[Receipt](data/tmp/prior2_20261121/model-v1/librival.json).

