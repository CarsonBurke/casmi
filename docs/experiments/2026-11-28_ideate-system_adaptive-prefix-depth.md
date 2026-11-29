---
date: 2026-11-28
line: ideate-system
arm: adaptive-prefix-depth
status: completed
result: 'Equal-attempt z_np K48: uniform depth 256 hits 12/204, high-diversity 64→512 adaptive 5, low 12, hash random 8, truth-informed oracle 13. Far W1 n410: uniform 235, high 229, low 217, random 224, oracle 253. All registered predictions hold; z_np reallocating depth cannot supply +.01 at matched support.'
topics: generation, retrieval-recall, c3-absent-truth, decision-layer-2q
---

## 2026-11-28 · Predictions before reading

Use the complete signed clean Writer prefixes on 204 z_np and 410 W1 certified far C3 owners. At fixed nominal 256 attempts per owner, read the initial 64 on every owner. Allocate 512 total draws to floor(3N/7) owners and keep 64 for the rest. Choose advanced owners by largest number of distinct valid keys in the first 64, then run the inverse direction and a frozen SHA-256 qid priority. The priority and number of advanced owners are independent of the label. Compare exact-key R@48 at the selected depth to uniform 256 on all owners. Treat 64 and 512 issuance as the actual capped prefix rankings, without protecting extra keys or granting knowledge of the truth to select. Distinguish sample attempts from runtime. Use one fill policy and no learned score.

Also give the exact support-only optimum over this two-depth policy under that budget. Count all existing short-prefix hits, remedy at most floor(3N/7) available short misses with a longer hit, and prioritize these label-aware gains over neutral allocations and avoidable harms. This oracle can exceed uniform even if no practical allocation can find its own gains. It cannot manufacture unseen keys. Report expected uniform random-depth recall as a reference.

Predict that either deterministic diversity policy gains at most 3 exact z_np truths versus uniform 256 (P=.80), that the z_np oracle itself adds no more than 4 (P=.75), and that the high-diversity branch beats or ties the low-diversity branch on W1 (P=.60). The raw-uniform ceiling work observed z_np R@48 of 7/9/12/11 at the four depths. A reallocation at .27 absence needs eight extra keys at rank one for +.01. Kill this +.01 routing path when even reallocating with labels fails the threshold on these signed tapes. No C3 W1 gain is priced as genuine absence. The analysis uses the preserved signed outputs without building any new candidate keys.

Floor one read of 6 capped spectra-key shelves, 2 roster/count joins and 5,000 small resamples. Expect <5 CPU-s and <.45 GiB. Zero fits and GPU, H2 sealed.

The first attempted input check found 203 z_np count rows for 204 signed owners, before reading exact hits. An owner without a staged prefix remains in the recall denominator and receives no additional budget. Use the remaining 203 to price cost and allocation. The permitted count remains 87 under either denominator.

## 2026-11-28 · Fixed-attempt reallocation

| Ordered K48 source | z_np, n=204 exact truths | W1 far C3, n=410 exact truths |
| --- | ---: | ---: |
| 64 on all | 7 | 202 |
| 256 on all | 12 | 235 |
| 512 on all | 11 | 249 |
| 64→512 on high first-prefix diversity | 5 | 229 |
| 64→512 on low first-prefix diversity | 12 | 217 |
| 64→512 on fixed hash priority | 8 | 224 |
| 64→512 on truth-informed optimum | 13 | 253 |

The adaptive policy uses exactly 51,968 attempts on the 203 z_np owners with staged prefixes and leaves the missing owner in the 204-query denominator. On W1 the floor budget uses 104,640 of the 104,960 uniform attempts. Uniform random-depth expectation is 8.71 z_np and 222.06 W1 exact truths. The high-diversity z_np comparison loses 7 versus uniform, paired recall interval [−.05882,−.00980]. Low diversity ties with two gains and two losses [−.01961,+.01961]. The W1 high-diversity estimate loses six [−.04156,+.01220], while low diversity loses 18 [−.06988,−.01905]. These are frozen family-resampled support differences. The divergent directions caution against choosing a routing feature on W1 alone.

All three predictions held. The z_np label-aware oracle gains only one truth relative to the uniform K256 depth. Even ideal rank-one conversion is at most +.00132 at .27 z share for this net reach delta. This is a recall oracle treating replaced witnesses symmetrically. It does not prove a numerical RR ceiling under a different verifier with unequal RR on its lost and gained keys. A fixed-attempt policy that can access other depths or new proposals has a different action menu. For this particular two-depth route, the staged support and observed gross rescues remain too small to motivate a +.01 claim. Brier .088 for this cycle, cumulative .131 across 27 correlated events. The read reused stored exact candidate keys and took .17 CPU-s and .122 GiB RSS. [Code](../../data/tmp/ideate_system_20261128/adaptive.py) · [Receipt and input hashes](../../data/tmp/ideate_system_20261128/adaptive.json)

Failure locus: inputs. Early diversity has no consistent direction across the two archives and the deeper menu adds too few distinct genuine-absence truths. The result does not constrain a policy that chooses a genuinely different discovery action rather than a longer sample prefix.

### Additional endpoint support check

The union of the 64- and 512-attempt K48 lists has **two** new z_np truths beyond 256 and loses one unique to 256. Far W1 has 20 endpoint-only truths and two 256-only. Even if the z_np policy preserved every baseline RR at no cost and placed both new keys first, incremental support would buy only +.00265 at .27 absence weight. This stronger bound concerns new truth support only.
