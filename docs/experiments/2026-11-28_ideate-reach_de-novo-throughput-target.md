---
date: 2026-11-28
line: ideate-reach
arm: de-novo-throughput-target
status: completed
result: "122/131 reserve-routed misses had the true V5 prompt, median 320 attempts. At .45 RR and .73 raw retention, +.02 needs 34–46 new K48 keys or 19.6–30.0× the residual per-attempt equivalent."
topics: generation, formula-adduct, c3-absent-truth, retrieval-recall
scratch: data/tmp/ideate_reach_20261128
---

## 2026-11-28 · Prediction before dose and reach projection

The [raw exact-key census](2026-11-28_ideate-reach_raw-draw-frontier.md)
reaches three of 131 reserved-formula-routed misses at 512 draws and
the full K48 prefix retains zero. The 131 eligibility markers come
from a separately archived reserve. Use the blind signed V5 formula
routes to determine what fraction of the actual budget could draw
these exact graphs.

Freeze formula allocations at four existing nested attempt budgets.
Then join truth formula, exact labels and V5/MSG misses. For each
budget use the raw exact counts already measured. Compare the fixed
route allocation, oracle formula with every attempt, and perfect
ordering of the existing raw draws. Invert an independent draw model
with equal per-attempt exact-key probability p over eligible queries.
For query q with a(q) attempts the chance of any hit is 1 − (1 − p)^a(q).
Optionally multiply by a fixed K48 retention fraction. This p is a
scale-equivalent quantity without a homogeneity or independence claim
about individual molecules or their SMILES aliases.

Predict 100–131 of the 131 reserved-formula residuals get their true
formula in the actual 512-attempt menu. Predict the median number of
right-formula attempts among those eligible is 320. Predict the
+.02 target at .45 mean RR and .73 K48 retention requires a
per-attempt equivalent p at least 10× the archived raw residual
equivalent. Use board shares .20, .235, .27, with C1/C2 zero credit
and W1 C3 separately at .39. Evaluate +.01 as a secondary threshold.
No retuning, GPU or fits. Forecast 2–8 CPU-s, floor ~1 for file
and formula/rank joins, one CPU, .8 GiB anon or less.

### Prompt duplication correction before outcome read

CPU 29980 stopped at the one-to-one join. The route file can issue
the same formula in more than one ordinal lane. Verify unique
(qid, route) coordinates, then sum all lanes with that formula.
Retain the declared native route split and the original predictions.

### 2026-11-28 · Result

The true formula appears in the actual clean three-route menu for
122/131 reserve-routed misses and 138/174 V5/MSG misses. The 122
get 35,136 attempts total, with median 320 per eligible query.
All three predictions hold. The 512-budget independent-draw
equivalent of the three known residual raw keys is .0000865
per correct-formula attempt. At 64/128/256 the equivalents are
.000229/.000230/.000173. Their decline is compatible with
duplicate draws and heterogeneous hit probabilities. It does
not establish a scaling law.

| Target and assumptions | Needed complementary K48 keys | Per-right-formula-attempt equivalent | Multiple of observed residual 512 equivalent |
|---|---:|---:|---:|
| +.01, mean net RR .45, .73 raw retention | 17–23 | .000741–.001048 | 8.6–12.1× |
| +.02, mean net RR .45, .73 raw retention | 34–46 | .001698–.002592 | 19.6–30.0× |
| +.02, perfect K48 retention | 34–46 | .001147–.001671 | 13.3–19.3× |
| +.02, oracle formula among all 131 | 34–46 | .000858–.001280 | 9.9–14.8× |

The central .235 absent weight calls for 39 newly issued keys
for +.02 at mean net RR .45, or .002042 per eligible attempt
under the stated retention approximation. Achieving the np-denovo
preregistered four extra K48 keys, even if disjoint from
all incumbent sources, implies only +.0018–.0024 at .45 mean net
RR. Formula routing can make a useful contribution, while doubling
the right-formula budget still leaves a material proposal gap
in the optimistic oracle. CPU 29983 used 4.80 CPU-s and .546 GiB
anon. Registered receipt: de-novo-throughput-target.json.

Failure locus: inputs for the existing exact-key draw distribution
