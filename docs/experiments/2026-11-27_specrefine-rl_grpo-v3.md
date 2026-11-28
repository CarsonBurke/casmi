---
date: 2026-11-27
line: specrefine-rl
arm: grpo-v3
status: completed
result: "Stop the online GRPO line under the W1 gate. Disjoint blind R@16 .5444→.5421 (−1/439, paired Δ [−.0342,+.0296]), R@48 tied .6446. NP500 R@16/48/100 .102/.154/.202→.120/.162/.206. Final KL .02462."
topics: writer, training-recipe, generation, metric-key, c3-absent-truth, eval-protocol
scratch: data/tmp/specrefine_rl_20261127/v3
---

## 2026-11-27: grpo-v3 (specrefine-rl)

`records find k16_3eng surprisal GRPO` found the [v2 comparison](2026-11-27_specrefine-rl_grpo-v2.md) and active-v7's [6/6/4 issuance](2026-11-27_writer-analog_active-v7-kaggle-bundle.md). V2 already charged -.30 for extra wrong-key draws with +3 per truth. V3 changes those rewards to -.25 and +1, strengthening the relative wrong-duplicate cost from .10 to .25 of the truth bonus while also strengthening the relative invalid penalty. The comparison tests both changes together.

Predict fewer redundant wrong drawings under V3, with uncertain exact reach because +1 also lowers the priority of a truth relative to other group members. The read compares blind raw exact-key recall at 16/48 on W1 disjoint and at 16/48/100 on NP500 and z_np against the identical SFT control. Restart the original V5 with the same measured guarded cohort, four prompts and sixteen draws per update, two PPO passes and LR 2.5e-6. Keep beta .05 and require sampled reverse KL <= .04 for trailing 100-update means and the fresh final 20-batch audit. Freeze FormulaHead and its inputs. H2 files remain sealed.

Compute minimum per update is 64 KV draws, one frozen encoding, one reference score pass and two policy score/backward passes. V2 is the matched performance reference at 553 ms/update, 566 GPU lease seconds including the audit, 3.76 GiB host resident and 4.15 GiB CUDA reserve. Forecast 540–690 lease seconds for 1,000 updates under the same load range. Declare 6 GiB host and 6 GiB VRAM, using the warmed v2 graph shapes. The final audit adds 1,280 training draws. Blind read costs the same raw draw counts as v2 and uses the grouped target-key reader.

The mechanism read compares V2 and V3 formula-admissible wrong-key repeats per query at 16 and 48 draws on the matched W1 disjoint and NP500 tapes. Expect fewer excess draws for repeated wrong keys with no large validity loss. The minimum is 90,144 draw slots and one formula parse per distinct complete spelling, followed by exact keys for possible collisions and targets. Forecast 2–5 CPU-min and 1.3–2.3 GiB host anon using the existing caches, under a 3.5G cap and three CPUs.

### Fit

Job 27931 completed 1,000 updates at 538 ms/update. Peak host anon was 3.66 GiB and CUDA allocator reserve was 4.15 GiB. The maximum trailing 100-update KL was .02139. The fresh post-update sampled reverse KL was .02462 on 20 guarded training batches, below .04. The blind decode jobs are 27933–27935.

The V2 and V3 fit receipts match on every admitted input and training setting except the reward version. The measured-only stream had 248,758 owners and 1,677,389 scans, with 248,602 admitted analog owners, zero guard scan overlap, zero logged W1/NP500/H1 metric-key overlaps and zero synthesized rows. Job 27983 confirmed all checkpoint tensors outside the decoder and its tied output were bit-identical to SFT.

Among training groups with no exact hit, the wrong-repeat cost relative to the invalid/wrong-formula cost falls from .60 to .50. V3 increases the wrong-repeat cost relative to exact hits only in groups with an exact hit. The held-out repeat measurement tests the resulting behavior directly.

### Blind recall and gate

Jobs 27933–27935 decoded the signed panels at the original budgets, then 27980 checked matching prompt allocations and non-checkpoint input digests against the SFT tapes and computed paired exact metric-key hits.

| Panel | n | Recall@16 | Recall@48 | Recall@100 |
| --- | ---: | ---: | ---: | ---: |
| W1 parent absent, disjoint | 439 | 54.44% → 54.21% | 64.46% → 64.46% | |
| W1 parent absent, strict | 531 | 54.99% → 53.30% | 65.35% → 64.22% | |
| NP500 | 500 | 10.20% → 12.00% | 15.40% → 16.20% | 20.20% → 20.60% |
| z_np | 204 | 0.98% → 0.98% | 1.47% → 2.45% | 3.92% → 3.43% |

The W1 disjoint @16 loss is one hit, −0.23 pp with paired 95% CI [−3.42,+2.96]. At 48 the total ties, with paired 95% CI [−2.51,+2.51] pp. NP500 @16 gained 1.80 pp [−0.40,+4.00] and @48 gained 0.80 pp [−1.40,+3.00]. Compared with V2, V3 restored three W1 disjoint hits at 48 but lost seven at 16. On NP500 it gained four hits at 100 but lost three at 16 and six at 48. The prespecified W1 @16 stop rule triggers. The data allow nearby effects on either side of zero and support closing this recipe, with SFT retained. The complete paired report is `data/tmp/specrefine_rl_20261127/v3/recall.json`.

### Duplicate-wrong mechanism

CPU read 27995 used 186.4 CPU-s and peaked at 2.51 GiB host anon. It counted only extra occurrences of formula-admissible wrong keys. It excluded every exact-truth occurrence. V2 → V3 excess counts per query:

| Panel | 16 draws | 48 draws |
| --- | ---: | ---: |
| W1 disjoint | 2.251 → 2.087 [−.305, −.005] | 10.743 → 10.139 [−.986, −.257] |
| NP500 | .904 → .786 [−.206, −.034] | 4.486 → 4.266 [−.462, +.008] |

Brackets are paired 95% intervals for the change. Formula validity at 48 was 85.64% → 85.44% on W1 and 68.73% → 69.60% on NP500. The wrong-key repeat rate improved, while W1 @16 coverage fell relative to both V2 and SFT. The joint reward intervention changed the ratio of duplicate and invalid penalties to the exact-hit bonus. This read establishes the measured trade-off for that intervention. The paired output is `data/tmp/specrefine_rl_20261127/v3/duplicates.json`.
