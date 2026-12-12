---
date: 2026-12-11
line: posterior
arm: signed-reference
status: completed
topics: architecture, neural-ranker, library-matching, catalogue-prior, shortcut-leakage
result: "Full signed model .74876 vs .75453 control, Δ−.00578 simultaneous 95% [−.02188,+.01235] on 845 exact keys. Best .75612. C1 up, C2 down."
---

## 2026-12-11: signed-reference (posterior)

[First two studies](2026-12-11_posterior_rival-attention.md) found a +.225 C1 gain from a monotone match transform and a −.0715 C2 cost. Can signed reference evidence change source probability by the appropriate amount without penalising every candidate that competes with a noisy reference? [Route decomposition](../ideas/route-conditional-ranking.md).

Fix the earlier source_open setting. Cross (i) rival contrast on the spectral and retrieval leaders, (ii) signed rather than implicit match evidence, (iii) explicit updating of source odds from the change in spectral partition induced by reference information. In the last intervention, the no-reference context supplies the base probability. Compare every edge of the cube plus all three vs control and all three vs both v13 anchors and v32. Compare the primary full vs control with priors cleared. Use common family draws, 16,384 replicates, Bonferroni simultaneous bounds for the exact mix. Report all questions, misses, the 238 masked keys and every fixed slice. Previous study labels informed design, so no confirmation or submission authority. Predict +.05 to +.20 C1 from the full vs control, C2 −.03 to +.005, ambiguous C3. Expect −.015 to +.010 in exact mix. A C2 cost over .03 implies the match interpretation still transfers poorly. Recheck the off control against saved source_open, report any numeric drift.

Same byte-locked canonical data, 1,808 train, 1,012 development. Eight complete 32-epoch fits (928 updates each) on resident tensors, no per-epoch holdout access. Extra contrasts and masked operations should cost roughly 2× the .408 ms/batch baseline plus graph warmup. Estimate 7–20 GPU-s in updates vs ~4 GPU-s minimum reads/writes at these sizes, 10–90s compilation and other costs, .03 CPU-h, 2.6 GiB host / 2 GiB device peak vs 240 MiB tensor floor. mlq 4 CPUs 4G host / 4 GiB VRAM, 155s. External grading ~4 CPU-s / 1 GiB vs one 45 MiB score read and family draws. Use data/tmp/rival_attention_20261211/canonical/signed.

### 2026-12-11 · Signed evidence specification

For n matched peaks and learned convex combination c of full and fragment similarities, use λ × [log(1+n) − log(1+n×(1−c²)) − κ×log(1+n)]. Train positive λ and sigmoid κ from 4.02 and .25 respectively. The late update adds the evidence increment to within-source logits and the change of the prior-free log normalizer to the source odds. For each source the contrast head reads six channels measured under each of three soft leader distributions and their mutual inner products. This distinguishes agreement from conflicting evidence at identical marginal strengths. Source odds and contrast never see explicit DB popularity and the cached spectral scorer remains a possible implicit path.

### 2026-12-11 · Result

GPU 35989 [all eight fits](../../data/tmp/rival_attention_20261211/canonical/signed/train.json) at 34a08aa9 ran .749–.813 ms/update, 2.29 GiB RSS, .70 GiB allocated VRAM, 23.72 CPU-s. CPU 36000 [external judge](../../data/tmp/rival_attention_20261211/canonical/signed/report.json) 2.74 CPU-s, .56 GiB RSS. Raw spectral scores reproduce exactly within each reference treatment, including across early and late updates. The original control reproduced raw evidence bitwise, but 14 of 1,012 question RRs changed (mean absolute change .00047) and the exact control changed −.00023 after recompilation of the expanded training graph. Context logits differ by up to .53034. CPU float32 matched through one optimizer step. Attribute comparisons to the common compiled graph only. No explanation for the context trajectory drift has been established.

| Arm | Exact | C1 | C2 | Masked C3 |
|---|---:|---:|---:|---:|
| source_open | .75453 | .71085 | .81051 | .48199 |
| contrast | .74766 | .71319 | .79891 | .49565 |
| signed | .75390 | .79053 | .80102 | .49162 |
| update | .75478 | .87977 | .79515 | .48814 |
| contrast_signed | .75025 | .83333 | .79405 | .48445 |
| contrast_update | .74838 | .85764 | .78784 | .49346 |
| signed_update | .75612 | .76477 | .80475 | .49849 |
| full | .74876 | .76863 | .79675 | .48942 |

Full minus source_open exact Δ−.00578 simultaneous 95% [−.02188,+.01235], cleared Δ−.00123 [−.01236,+.00990]. C1 +.05778 marginal [−.01633,+.12725], C2 −.01376 [−.02552,−.00053]. The signed intervention limited the C2 cost of earlier positive-only matching but did not resolve the net tradeoff. Best after selection still below v32, no promotion. Replay via the standard posterior trainer with study signed and the external judge. [Selection stress](2026-12-11_posterior_selection.md) predates these eight additional fits.
