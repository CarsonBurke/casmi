---
date: 2026-11-27
line: specrefine-rl
arm: grpo-v2
status: completed
result: "Mixed. W1 disjoint blind raw recall .5444→.5581 at 16 (paired Δ +.0137 [−.0205,+.0478]) and .6446→.6378 at 48; v2 avoids the R@16 kill but misses promotion. NP500 .102/.154/.202→.126/.174/.198 at 16/48/100. Saved-checkpoint sampled reverse KL .02465 under .04."
topics: writer, training-recipe, generation, metric-key, c3-absent-truth, eval-protocol
scratch: data/tmp/specrefine_rl_20261127/v2
---

## 2026-11-27: grpo-v2 (specrefine-rl)

### Question and prediction

`records find GRPO specrefine` surfaced the [v1 negative](2026-11-27_specrefine-rl_grpo-v1.md). V1 improved formula validity and unique-key coverage but lost 8.20 pp of disjoint W1 top-three Recall@16. In a group with eight copies of the truth, v1 scored each .5625, below a valid formula-correct wrong singleton with Tanimoto .60 at 1.10. V2 gives every exact key +3, charges invalid or wrong-formula paths −.5, and charges only repeated formula-correct wrong keys −.3. It removes all dense similarity credit. The contrast changes reward and trust-region settings together.

Restart from the original V5 checkpoint and measured guarded cohort used for v1, with no synthetic target or analog additions. Four prompts, 16 draws each, the same two PPO updates and frozen formula/evidence path. Use beta .05. Set learning rate to 2.5e−6 because v1 at 1e−5 accumulated legal-token reverse KL to about .09. Require sampled reverse KL ≤ .04 over each trailing 100-update mean and over a fresh 20-batch post-update audit before saving the checkpoint. The audit uses guarded training-stream prompts. H2 files remain sealed.

Predict W1 disjoint top-three Recall@16 recovers at least half the v1 loss and could exceed SFT if the exact-hit reward increases truth mass without losing formulas. A repeat below .5444 kills this online GRPO line under the requested readout. Compare with unchanged v1 SFT tapes on W1 disjoint at 16/48 and NP500 and z_np at 16/48/100. Test exact target-key reach with grouped `keys_sharing`, with unavailable queries counted as misses. This read uses the original raw budgets.

### Compute prediction

Each of 1,000 steps needs 64 KV draws, one frozen encoding, one reference score pass and two policy score/backward passes. V1 measured 717 GPU lease seconds for the same tensor work and 4.15 GiB allocator reserve. The v2 reward skips Morgan cache reads and fingerprint computation. Forecast 660–735 GPU lease seconds and 4.2 GiB CUDA allocator reserve, with a post-update audit of 1,280 additional guarded training draws. The host anon minimum includes two model states, the optimizer, and three RDKit workers. V1 measured 3.7 GiB resident. Declare 6 GiB host and 6 GiB VRAM for the profile and fit. The three evaluation jobs reuse the archived SFT draws and the observed v1 treatment evaluation shapes. W1 needs 58,872 shared raw draws, NP500 up to 50,000 and z_np up to 20,400. Use v1 telemetry for evaluation admission.

The exact-key recall reader reproduced every v1 recall count on the recorded tapes (27918, 7 s). The first profile (27917) measured 557 ms per update and 4.16 GiB CUDA allocator reserve. Its audit attempted an extra compiler specialization for the trainable policy in no-grad mode and hit the declared variant limit. The audit now freezes the final policy before scoring so it can reuse the reference inference specialization. Replay the same profile to verify the audit before fitting.

The corrected profile (27919) completed at 531 ms/update, 3.69 GiB host anon and 4.13 GiB CUDA allocator reserve. Its fresh post-update sampled KL was .00690. The 1,000-step fit (27921) retains the profiled recipe. The 14-minute kill limit covers the warmed 531 GPU lease seconds plus observed host contention variance and the final KL audit.

### Fit

27921 completed 1,000 updates in 566 s of lease time including startup, the post-update audit and checkpoint save. The update loop averaged 553 ms, at 3.76 GiB host resident and 4.15 GiB CUDA allocator reserve. Maximum trailing-100 sampled reverse KL was .02009. The saved checkpoint measured .02465 on 20 fresh guarded training batches, below .04. A direct tensor comparison with V5 confirmed every tensor outside the decoder and its tied output was bit-identical. The targeted regression job 27920 passed 63 tests.

### Blind read and decision

Raw exact-key recall at the same blind top-three prompt schedule and draw budgets. Compare the new checkpoint with the original SFT tapes. Drop no unreadable queries. Tapes and non-checkpoint decode input digests matched by panel. Draw jobs 27922–27924 and recall job 27928 succeeded. The paired confidence intervals in `data/tmp/specrefine_rl_20261127/v2/recall.json` resample queries within each displayed panel.

| Panel | n | Recall@16 | Recall@48 | Recall@100 |
| --- | ---: | ---: | ---: | ---: |
| W1 parent absent, disjoint | 439 | 54.44% → 55.81% | 64.46% → 63.78% | |
| W1 parent absent, strict | 531 | 54.99% → 55.37% | 65.35% → 63.09% | |
| NP500 | 500 | 10.20% → 12.60% | 15.40% → 17.40% | 20.20% → 19.80% |
| z_np | 204 | 0.98% → 1.47% | 1.47% → 2.45% | 3.92% → 2.45% |

W1 disjoint gained 6 hits at 16 draws (paired +1.37 pp [−2.05, +4.78]) and lost 3 hits at 48 (−0.68 pp [−3.64, +2.28]). The prespecified W1 @16 kill condition did not trigger. W1 @48 missed the joint promotion condition. NP500 gained 12 hits at 16 (+2.40 pp [+0.40, +4.60]) and 10 at 48 (+2.00 pp [−0.40, +4.40]), and lost 2 at 100 (−0.40 pp [−3.00, +2.20]).

V2 recovered the v1 loss on the same W1 disjoint panel at both budgets (203 → 245 hits at 16, 267 → 280 at 48). This result tests the bundled exact-hit reward and tighter update. It cannot attribute the recovery to one reward or optimizer change. No serving promotion.
