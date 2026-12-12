---
date: 2026-12-11
line: v35
arm: relation-hold
status: completed
result: "530 ambiguous multiway scans in 173 components. Recycled .958082 vs local .955566 MRR, Δ+.002516 [−.001385,+.006733], four top-one rescues and one harm. NLL Δ−.001478 [−.006520,+.003384]."
topics: neural-ranker, eval-protocol, forward-model
code: scripts/v35/relation_hold.py
scratch: data/tmp/v35_relation_20261211/held/
---

## 2026-12-11 · Independent comparison of local, paired and recycled decisions

### 2026-12-11 · Locked development question

Searches for V35 choices, hold, hold-hard, hard-nominees and relation found the [37246 baseline](2026-12-11_v35_hold.md), [original choices](2026-12-11_v35_choices.md) and [37336 ambiguity comparison](2026-12-11_v35_hold-hard.md). The [historical replay audit](../reports/hold-replay-2026-12-11.md) shows why the earlier winner counts must retain their original code identities. The [hard-nominee intervention](2026-12-11_v35_hard-nominees.md) improved secondary log loss on ambiguous scans, with only three winner changes. Test whether the [relation model](2026-12-11_v35_relation.md) improves ordering relative to its matched local arm, and how much of the difference is present with one cycle of pairing.

Use the same historical local-zero development projection c803065d. All options include the true structure. Keep every scan, including ties. Accept one authenticated issue with arms local, paired and recycled, the original canonical order, both candidate and scan permutation checks and the corresponding 01677907 fit. Require the issuer and all fit and issuance dependencies to match before reading the local scores. No earlier grades or prediction tapes, tuning on outcomes, public scores, reserved confirmation owners or new model selection. Use the corrected raw-score winner comparison e0841d56 throughout. Compute the raw gap directly from the signed uniform likelihoods before resolving answers.

**Primary** recycled minus local expected reciprocal rank on 530 scans in 173 formula and skeleton components. Require at least four candidates and gap ≤1 nat between the highest two raw likelihoods after rounding each in binary64 to millinats. Resolve exact ties by averaging reciprocal rank under uniform random ordering. Use a paired percentile interval over 4,096 component resamples retaining all scans within drawn components. Positive lower bound is the criterion for directional support in this fixed local contrast. Report the range after deleting any one component as a sensitivity check. Predict a change between −.004 and +.006 and fewer than ten top-winner changes on this subset. This repeatedly used, high-coverage local panel cannot establish transfer to incomplete retrieved lists or leaderboard score.

Secondary NLL in nats (lower preferred) and top-one fractional credit. Report changed winning sets, tie-aware gross rescued and lost credit, reciprocal-rank gains and harms, and transitions among true winner, original partner, different alternative and exact top tie. Separate paired minus local and recycled minus paired. Report the raw uniform Forward reference descriptively. Include all 2,998 multiway scans, the 2,468 clear complement, 528 ambiguous and 2,978 multiway scans after exclusion of the known copy-linked component, the 226 close-pair scans, width bands, binary and all scans. Secondary intervals are descriptive. Report both helpful and harmful changes even on near-perfect subsets.

Synthetic CPU fixtures via cpujob 2 CPUs/3G/31s. Import and array floor .7 CPU-s/.18 GiB, predict 2–7 CPU-s (<.002 CPU-h), .7 GiB RSS. One CPU grade after both independent SHA-256 pins and scorer binding, cpujob 2 CPUs/3G/38s, no GPU. Historical 37336 used .74 CPU-s/.445 GiB RSS. Minimum one signed load of raw likelihood, layout, identity, scores and model receipts plus 4,096 component draws, ~.8 CPU-s/.35 GiB. Expect 2–9 CPU-s (.0025 CPU-h) and .95 GiB RSS. Retain only the signed aggregate alongside the issuer's frozen receipts.

### 2026-12-11 · Frozen inputs before resolving outcomes

37640 passed 22 synthetic checks in 1.74s pytest, 3s elapsed in cpujob, .42 GB sampled anonymous and .43 GB resident. The tests use the issuer's actual schema on inert data. They reject replaced weights, altered dependencies, reordered, truncated or nonfinite scores, nonzero permutation errors and changed grade code. A one-ULP adversarial winner, fractional top ties and unequal component sizes exercise the endpoints.

The lead supplied these two SHA-256 digests and authorized one grade. Both match the on-disk receipts. The source fingerprint covers 30 files including the corrected tie-aware measure. Require the fit and issuance source inventories to match all current files before opening scores. Resolve only the historical local development choices after authentication.

| Input | SHA-256 |
| --- | --- |
| 37632 fit | `e182def85f3bc6dbe08ba9e82257782d385c16721e7ee73d84f87156ff5e3a28` |
| 37635 local issue | `3dd9150bc615cf73c3ab0d40076c7b209fc0d55fb9d7f0db9f64e17ad6713d34` |
| Judge | `4649e1ca60a62b84b87bc79bfd047f2b2332368eaead76da700aa5a5bedc1332` |
| Sources | `ba00c299ac4095ca8bc54be2893204868f07871d5626dbdc479615f12600cd80` |

Use `scripts/host/cpujob --mem 3G --threads 2 --name v35-relation-hold --time-limit 38s -- env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 MKL_NUM_THREADS=1 .venv/bin/python -m scripts.v35.relation_hold ISSUE_SHA FIT_SHA SOURCE_SHA`. The command refuses existing results.

### 2026-12-11 · Independent grade

37643 produced the [aggregate grade](../../data/tmp/v35_relation_20261211/held/grade.json), SHA-256 `6bbcc67ded2448005db8f7f1b1b02474fc32c28d09860c3feba7415406b3af68`, 63,248 bytes. Process .539 CPU-s and .435 GiB peak RSS. Scope sampled .284 GiB peak anonymous. The estimate of the CPU floor was too high for this small array-only path. The 1s wrapper missed the peak. No GPU. All 6,408 acquisitions, 29,448 slots and 1,333,790 ions aligned with the signed axes. Both independent permutations matched exactly in the issued scores.

**The primary comparison does not resolve a gain.** On 530 ambiguous scans the recycled arm gained .002516 MRR [−.001385,+.006733] against local, inside the predicted range. Leaving out any one component gave gains from .001578 to .003505. The component bootstrap permits the influential components to recur or to be missing together. Its lower endpoint is negative.

| Arm | MRR | Top one | NLL, nats |
| --- | ---: | ---: | ---: |
| Local | .955566 | .915094 | .164135 |
| Paired | .954937 | .915094 | .161213 |
| Recycled | .958082 | .920755 | .162656 |
| Raw FoldA | .942471 | .896226 | .823700 |

| Ambiguous contrast | ΔMRR [95%] | ΔNLL [95%] | Top one saved / harmed / wrong to wrong |
| --- | ---: | ---: | ---: |
| Recycled minus local | +.002516 [−.001385,+.006733] | −.001478 [−.006520,+.003384] | 4 / 1 / 0 |
| Paired minus local | −.000629 [−.003379,+.002152] | −.002921 [−.006680,+.000506] | 1 / 1 / 1 |
| Recycled minus paired | +.003145 [+.000319,+.006600] | +.001443 [−.002780,+.006038] | 3 / 0 / 1 |

There were no exact top ties here. Recycling rescued three losses to the original measured partner and one to another structure. One correct local decision fell to the original partner. The gain in top-one fraction was .005660 [−.001956,+.013861]. Gross reciprocal rank gains summed to 2 and losses to 2/3. The descriptive advantage over the paired arm depends on three rescued top choices. The paired arm retained the best point estimate of log loss. This comparison leaves uncertain whether the extra cycle consistently helps.

| Scope | Scans | Components | Local MRR | Recycled MRR | ΔMRR [95%] | Saved / harmed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ambiguous after copy exclusion | 528 | 172 | .955398 | .957923 | +.002525 [−.001414,+.006953] | 4 / 1 |
| Clear | 2,468 | 311 | .999494 | .999696 | +.000203 [0,+.000672] | 1 / 0 |
| All multiway | 2,998 | 312 | .991728 | .992339 | +.000612 [−.000161,+.001490] | 5 / 1 |
| Multiway after copy exclusion | 2,978 | 311 | .991672 | .992288 | +.000616 [−.000164,+.001537] | 5 / 1 |
| Original partner similarity ≥.5 | 226 | 87 | .929204 | .933628 | +.004425 [−.004202,+.013889] | 3 / 1 |
| Other multiway | 2,772 | 311 | .996825 | .997126 | +.000301 [−.000118,+.000870] | 2 / 0 |
| Width 4 | 1,284 | 258 | .987993 | .989551 | +.001558 [+.000379,+.003185] | 4 / 0 |
| Width 6 or 8 | 962 | 109 | .994369 | .994369 | 0 [0,0] | 0 / 0 |
| Width ≥10 | 752 | 39 | .994725 | .994504 | −.000222 [−.002233,+.001771] | 1 / 1 |
| Binary | 3,410 | 1,119 | .989150 | .989150 | 0 [−.000588,+.000588] | 3 / 3 |
| Every scan | 6,408 | 1,190 | .990356 | .990642 | +.000286 [−.000204,+.000814] | 8 / 4 |

The copy exclusion did not change any winner comparison in the primary population. Four of five multiway rescues occurred at width four. Those overlapping subsets have descriptive intervals and too few switches to justify choosing a width-dependent policy. One guaranteed correct structure among matched measured competitors is much easier than identifying a missing answer in actual proposals. Transfer needs its own assessment.
