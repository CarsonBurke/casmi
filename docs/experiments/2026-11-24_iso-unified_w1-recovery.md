---
date: 2026-11-24
line: iso-unified
arm: w1-recovery
status: completed
topics: shortlist, retrieval-recall, formula-adduct, c3-absent-truth, metric-key, eval-protocol
result: "W1 five-reader K128 recovers 26/111 and loses 14, MRR .62934→.63185. K160 recovers 34/111, no-provenance MRR +.00002. Of 532 native misses, 470 are masked C3 catalogue hits and 20 are historical pool cuts."
code: scripts/iso_unified/w1_recovery.py
scratch: data/tmp/iso_unified_20261124/w1-recovery/
---

## 2026-11-24 · Recover missing identities on the frozen W1 slate

The [archived union](2026-11-24_setrank_multi-reader-nomination.md) retains 2,107 of 2,218 identities present in the native W1 shortlist, on 2,750 queries. It already measured 2,119 for the five-reader K128 union. The [held-slate receipt](2026-11-24_iso-unified_held-slate.md) records exact family-OOF W1 +2q at .62934 on the original union. The [never-listed audit](2026-11-19_legacy_toy-unlisted-what-the-never-listed-32-is-made-of.md) counted 20 pre-shortlist cuts under historical pool labels. The [formula audit](2026-11-23_farrival_formula-adduct-misassignment.md) found all 250 development NP queries with a valid truth formula issued. No recorded result was found for forward reserve or append-only admission on this precise 111/532 partition.

Replay exact physical W1 nomination and freeze all 2,750 denominators. Compare the four-reader K128 union, five-reader K128, a maximum 16-slot forward reserve inside K128, and forward expansions of 8, 16 and 32 slots retaining all K128 incumbents. The forward archive orders finite exact identities by maximum `fwd_ll`, then ascending metric key and physical drawing key. Select without truth, formula labels or provenance, and give no new rows credit without exact metric-key membership. Measure gains and displacements and replay both frozen family-OOF e-m1:mk and e-m1-noprov:mk at step 300 after applying their original full-native-support +2q. Judge membership preservation and MRR@25 independently. Report natural population and class cells and issued truth-formula status. Expansion is a diagnostic with higher reader count, outside the current Stage 3 K128 envelope.

Classify the 111 native-supported union misses and the 532 native misses. Read same-formula exact historical pool labels and archived route flags, compare formula presence at both gates, and look up exact metric keys for the subset of the isomer store with matching cached heavy-atom skeletons. Keep same-formula catalogue hits, other-formula aliases and first-stage candidate cuts distinct. A historical writer emission is a separate reach witness. Historical no-match labels are scoped to their archived source and formula; keep potential unlabelled aliases, scope of the isomer store, and untested writer search explicit.

Prediction. Five-reader K128 reproduces +12 net reach. A 16-slot forward reserve makes at least five one-sided recoveries and admits some false competitors. Forward append-16 recovers at least 10 of 111 with zero incumbent identity loss; MRR@25 improves by less than .01 under frozen scores. At least 80 of 111 misses still have their truth formula on the union; at most 35 of 532 are labelled in the historical retrieval/generation pool. Most pre-shortlist failures are outside the same-formula current catalogue and require generation or catalogue expansion. The archived writer is only a lower-bound witness.

Compute. The minimum is one exact W1 score join and five keyed ranks for 1.37M rows, one projected scan of raw pool labels/formulas, one 726 MB isomer skeleton scan and sparse cached key queries, plus two existing OOF reads and 2q replay. Estimate 45 CPU-s minimum and 55–135 CPU-s total including receipt hashing, with .70 GiB minimum working set and .9–2.0 GiB peak anon. Use three CPUs, 3.5 GiB job cap and a 220 s limit to cover disk/page-cache variation. No GPU or new chemistry computation outside the shared graph/key caches.

## 2026-11-24 · CPU 25365 readout

The audit reproduced all 351,632 frozen physical draws and all 2,750 query denominators. Archived family-OOF +2q MRR@25 reproduced to 1e−10 for both rankers. The five-reader arm makes the largest fixed-K gain. It still displaces 14 incumbent truths, and the fixed forward reserve displaces 16. The post-read 95% interval uses 2,000 paired query bootstrap draws within pool × class over the saved exact-tie RRs. It is a diagnostic interval on W1's archived acquisitions and scores.

| Nomination | Truths | Gains / losses | Key rows | e-m1 +2q MRR@25 | Δ noprov +2q MRR@25 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four-reader K128 | 2,107 | — | 351,632 | .629341 | — |
| Five-reader K128 | 2,119 | 26 / 14 | 351,632 | .631849 | +.000849 [−.001164, +.002934] |
| Forward reserve ≤16 within K128 | 2,111 | 20 / 16 | 351,632 | .630011 | −.000277 [−.001542, +.000910] |
| Append ≤8 | 2,121 | 14 / 0 | 373,608 | .630951 | +.000169 [−.000421, +.000812] |
| Append ≤16 | 2,127 | 20 / 0 | 395,584 | .631988 | +.000113 [−.000681, +.000905] |
| Append ≤32 | 2,141 | 34 / 0 | 439,512 | .632899 | +.000022 [−.000791, +.000882] |

The baseline noprov MRR@25 is .565785. The five-reader full e-m1 change is +.002508 [−.000601, +.005769]. Append-32 adds 25.0% candidate rows, crosses the current Stage 3 cap, and lowers incumbent truth RR on 57 full e-m1 and 63 noprov queries when expanded rows can reorder the top 25. The latter gains pointwise on 20 incumbent or rescued queries. Membership preservation alone gives no ranking guarantee. Despite recovering 33/34 additional identities in `pub`, append-32 only adds +.00033 noprov MRR on `pub` and loses .00175 on `np`. These are archived reranks with the same raw score scales. They do not establish the response of a learned comparative scorer or acquisition- and copy-qualified five-reader nomination.

110 of 111 native-supported misses already have their exact truth formula on union-128, and all 111 have it on native W1. The single omitted formula is a `pub` C2 query whose preferred archived W1 formula is the truth formula. Native W1 retains its truth. 65 nomination misses are `pub` C2 and 27 are `pub` C3. K160 leaves 77 of the original 111 misses unresolved. Perfect recovery and ranking of all 111 would add at most .04036 unweighted MRR on W1 if other queries kept their ranks.

### Native misses

| Evidence for the 532 misses | Count | Interpretation |
| --- | ---: | --- |
| Historical retrieval or generation pool has an exact hit under a formula issued to W1 | 20 | Five DB-labelled, 16 edit/guided-labelled, one overlap. The five DB hits are C2. The 15 remaining cuts are C3 generated truths. First-stage candidate selection can recover these identities without a new formula or generation policy. |
| Current unmasked isomer store has a same-formula exact hit, historical pool has no exact hit | 470 | All 470 are simulated C3. The original retrieval builder removes the truths and tautomers for C3. Their current store membership cannot justify catalogue admission on this evaluation. |
| Current isomer store has the exact key only at another formula | 2 | Both are `pub` C2. The observed alternatives do not establish an adduct or mass-window recovery policy. |
| No matching exact key in the current indexed isomer store or labelled historical pool | 40 | 20 C2 and 20 C3. A store-negative result is scoped to its indexed decorated structures and the historical pool's same-formula labels. |

The exact truth formula is present in the full historical pool for 525/532 and in the native shortlist for 520/532. Three of the other native bags carry an uncharged formula with the same atom counts, bringing atom-composition presence to 523/532. All 20 measured pool-cut truths have an issued exact formula. This leaves seven historical pool formula misses and five additional exact formula hypotheses dropped at the first cut, with no demonstrated exact-key recovery from formula expansion alone. The archived writer emits the exact key for 59/532 misses. The overlap is 50/470 masked C3, 2/20 pool-cut and 7/40 store-negative cases. Its archived success is a lower bound for that evaluated family of proposals and provides no ranking credit until the emitted key survives admission. Overall, 505 of the 532 misses are C3. A generation comparison on genuinely absent, ancestry-guarded targets is needed to establish transport. All 535 overlapping C3 union misses agreed with the prior static C3 audit (515 store-present and 20 store-absent, joined on query, pool, key and formula). Sources for the simulation and the independent check are the [candidate mask](../../src/casmi/eval/candidates.py#L236) and the [static C3 membership audit](2026-11-19_legacy_physics-support-and-exact-donor-f-on-both-placebo-ledgers.md).

The job measured 23.43 CPU-s and 1.54 GiB peak anon in the audit scope, with a 3.33 GiB file-inclusive cgroup peak. The projected archive reads and cached isomer-key comparisons made the run cheaper than the preregistered CPU floor. No training, model scoring or GPU work ran. `data/tmp/iso_unified_20261124/w1-recovery/` contains `queries.parquet` (149,157 B, SHA-256 `4108218ad77e90d6d272f2ff86885978724b5692d830f8225fe89082959b48ba`) and `report.json` (43,670 B). The report verifies the signed W1 nomination, score and historical pool artifacts, plus the isomer-build metadata and primary lookup arrays. Its receipt omits hashes for three imported scripts and the store's ancillary formula-index and sparse SMILES lookup bytes. The independent C3 comparison cross-checks the largest resulting bucket. Four focused fixture tests passed.
