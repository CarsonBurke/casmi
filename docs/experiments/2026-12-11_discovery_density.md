---
date: 2026-12-11
line: discovery
arm: density
status: completed
result: "37744 scored 34,454 of 34,615 positions in 12.68 GPU-s, 12,169 affected by restoring measured responses. 37753 lost .01529 vs Direct on the 839 whole-library comparison."
topics: writer, generation, likelihood-q, decision-layer-2q, eval-protocol
scratch: data/tmp/discovery_density_20261211/
---

## 2026-12-11 · Score every retained structure with the same generative decoder

[The ledger](2026-12-11_discovery_c3-survival.md) found 32 writer-only answers, none ranked first. [The new native generator](2026-12-11_discovery_free-grade.md) has .497 standalone RR on those owners, compared with Direct .194. Decoding provides censored evidence. Even a plausible structure with high model probability may be absent from a short stochastic list. [The old sequence read](2026-12-11_discovery_leader-channel.md) used a separate count-based sequence model. [The 11,217-response repair](2026-12-11_discovery_writer-breakdown.md) has so far been tested only as an input change.

### Before reading the ranking effects

Run the frozen neural V5 decoder on each representable candidate spelling, with its own hypothesized formula. The hypothesis is determined by the *candidate*, without the answer formula or any owner-level oracle. Take the summed log probability of the next tokens including EOS under the original training objective. Compare formula alone, measured spectrum with no analogs, measured spectrum plus native analogs, and that same condition with the missing responses restored. Use the same spelling and token budget in all conditions and identical batching for each native/repair comparison. Preserve an explicitly unsupported entry wherever a spelling is outside the model domain. No illegal token interpolation or truth-conditioned fallback. These are scores of one spelling given one formula. They are neither marginal probabilities over equivalent keys nor normalized probabilities across formulas.

Use the [retained candidate projection](2026-12-11_discovery_density-input.md) and the [bound evidence](2026-12-11_discovery_density-evidence.md) from the same 54727b31 opaque release, V5 checkpoint 8bed6d33. Fresh inferences on the 34,615 retained positions and only these. Issue the probabilities before the [separate development judge](2026-12-11_discovery_density-grade.md) can use outcomes. Keep original search selection and the three flagged contacts explicit. The model does not consume label, prior, roster position, agreement or origin. No reserved evaluation or approval to release.

Prediction ≥95% usable spellings, ≤1/3 of slots with any acquisition response update. Whole-library Direct with native conditional information given spelling prior minus Direct −.010 to +.006 overall, +.005 to +.045 on masked. Prior-only will have different transfer between families and libraries. Predict |repaired minus native| <.003 averaged, with most response changes occurring where within-scan peak selection is severe. No deployment adoption from a small point gain.

### Compute before issue

Pool by unique anonymous owner and hypothesized formula. Compute every acquisition annotation just once for that pair. Keep a single token table. Issuing the two context models reuses every unchanged owner-formula score exactly. Bucket spelling lengths within an encoding block. Precompute the input separately on CPU to keep variant assembly off the GPU lease. Synthetic tests under cpujob 3G 2 CPUs 42s, expected 3–10 CPU-s (.003 CPU-h), .85 GiB RSS vs ~2 CPU-s and .4 GiB for libraries. Real preparation 6G 3 CPUs 106s, floor ~5 CPU-s and 1 GiB RSS for over 1.3 GB checked, nomination, slot binding and annotation, forecast 12–65 CPU-s (.018 CPU-h) and 2.7 GiB RSS. Retain compact signed source and outputs. The intermediate numerical buffers are disposable after publication.

GPU floor approximately 2–5s for a checkpoint load, verification and ~6M decoder positions × roughly 100M FLOPs at the sustained dense throughput of the 5090 plus memory operations. Expect 10–35 GPU-s, .011 CPU-h, peak 2.4 GiB host RSS and 3.4 GiB VRAM including the context. Use 2 CPUs, 5G host, 6G VRAM and 64s limit including startup, through mlq and gpuscope. Update the work estimate when the CPU stage supplies exact counts. Zero additional fit work on the GPU.

### 2026-12-11 · Implementation checks before scoring

37707 binds 34,454 encodable drawings with 1,883,435 target tokens, preserving 161 unencodable slots. 37714 binds 13,488 donor entries and the 11,217 changes. Require their exact projection, owner-order digest and source hashes at issue. A second worker compares grouped reads to direct teacher logits, including the ragged and unscorable cases. Synthetic oracle CPUjob 1 CPU 2G 29s, expected 2–8 CPU-s vs 1.5 CPU-s/.4 GiB import floor, peak .9 GiB. Escrow the transient input arrays for the independent, outcome-free spelling collision check before removing the buffers. No fitting here.

### 2026-12-11 · Sealed preparation and GPU budget

37736 consumed 14.18 process CPU-s, 1.76 GiB peak process RSS, 1.26 GB peak anonymous at the wrapper. 2,898 distinct hypotheses serve 34,454 spellings. The exact repair touches 847 hypotheses, 12,169 slots (35.16% of all slots, above the forecast), 298 owners and 11,217 original responses. Score 3 × 1,883,435 + 571,852 = 6,222,157 next tokens. Retain the 64s time limit and original resource prediction. The other 22,285 encodable slots share identical N/R scores by construction. Preparation SHA-256 f32c8ef004988237938c3f1ad2a04d02defe3768c66f0e81d4bd4891620fa5b4, 126,566,332 transient array bytes. 37737 caught inactive randomly initialized decoder projections in the oracle fixture. 37739 enabled them, verified the four conditions were distinct and reproduced grouped scores with direct CPU logits within 1e−5 including EOS on four fixtures (.47 GB anonymous).

### 2026-12-11 · Issue and forecast errors

[Producer](../../scripts/discovery/density.py) 1b8c0a7c, 37743 guards and oracle 12/12, .51 GB peak anonymous. 37744 issued [receipt](../../data/tmp/discovery_density_20261211/receipt.json) SHA-256 26ac702d98adb0474d953ea8f2e906ec199273a9e0742df03211f688d0014d5c and scores.npz c6f4ed08. All 12,169 changed positions had a numeric difference. 13.42s process region, 12.68s scorer for 6,222,157 useful targets, GPU peak allocated 1.79 GiB, reserved 2.95 GiB. CPU 14.74s, peak process RSS 2.02 GiB and anonymous 1.31 GiB. The two 10s device-log windows touching this short request averaged 283.65 W and max sampled board use 2.89 GiB, including startup and surrounding work. The scheduler attributed the first window only. Tighten the next lease to one CPU and 3G host. 37736 inputs retained temporarily to support the matched [uniform traversal control](2026-12-11_discovery_uniform.md).

[37753](2026-12-11_discovery_density-grade.md) found whole-library −.015289, beyond my forecast floor −.010. Masked −.05040 reverses the predicted positive sign. The shared support check passed. The repaired vs native refit −.000678 is within the prediction. The primary spelling prior alone costs .01278. The difference between member .02409 and masked .69831 standalone RR motivates an explicit same-convention test. No scores are used for a release.

### 2026-12-11 · Reuse of the preparation

Retain the 37736 preparation as a shared signed input, 126,572,409 bytes including prep.json, in the [registry](../reports/discovery-artifacts-2026-12-11.md). Both spelling projections and the reciprocal and canonical studies consume this exact serialization, including its timing-bound receipt. Recreating the same chemistry would give another receipt hash and break verification. These arrays hold no grades.
