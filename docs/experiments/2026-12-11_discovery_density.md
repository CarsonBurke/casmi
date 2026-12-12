---
date: 2026-12-11
line: discovery
arm: density
status: planned
result: unknown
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
