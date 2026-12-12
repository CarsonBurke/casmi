---
date: 2026-12-11
line: discovery
arm: common-e
status: running
result: unknown
topics: eval-protocol, forward-model, shortlist, kaggle-serving
code: scripts/discovery/common_e.py
scratch: data/tmp/discovery_common_e_20261211/
---

## 2026-12-11: common-e (discovery)

[37873](2026-12-11_v35_likelihood-proxy.md) found that the best physical linear approximation retained only 41 of 328 hidden leaders of calibrated ll_E and 46 of 332 of raw log_L_E. [37847](2026-12-11_discovery_live-replay.md) recovered the native v32 E forward exactly on 9,063 CPU rows, including the missing Spec2FP location shift. Searches for common-e, slate-physics, slate-prior and peak_ll found no actual E score over all the [34,615 retained Direct slots](2026-12-11_v34_slate-inputs.md).

Issue the frozen aligned f5341c45 E on every retained rival including 10,385 writer-only structures. Use the full query slate jointly, one shared measured peak axis, reference features disabled on every candidate, the same signed Spec2FP-v4 projection bff0a7d0, and the v32 recentering on valid candidates once. Preserve 7bf65f43 scan, drawing and literal formula groups, including singleton unknowns. This allows comparisons to the fixed prior projection. [Composition audit](2026-12-11_discovery_traversal-audit.md) found 550 more rival pairs under the writer's different formula convention. No rank, origin, prior, teacher, answer, judge or eligibility field enters E. No parameter fits or identification metrics. Development support only.

Primary v8 uses a separately authenticated three-domain Forward projection from the active physics worker. Pack the original observed channels with the native up-to-256-ion quota and scan aggregation, summing the three absence fields as in serve_scorer. Secondary v10_48 reads [22df6343](2026-12-11_v34_slate-physics.md), the corrected FoldA measured-ion projection retaining up to 48 fragment centroids per scan. Preserve all scan aggregates even on acquisitions without selected fragments. Share weight rounding by choosing the smallest physical drawing row per scan, then use the same stable candidate order for the entire model. Keep only three numeric vectors ll_fwd, log_L_E and delta_ll_E aligned to 1cf1dad8. Apply no cross-source pricing. Part 5's six-term downstream calibration is separate.

Compare to old raw log_L_E on all 24,230 previously measured keys, conditioning on the full new rival set. Report top-likelihood and sign agreement under recomputing both sides, including shared vs search-only same-formula pairs and the 332 cases where the old maximum was shared. These denominators permit checking rank transfer despite the E location changing under recentering. Old search slates included many more candidates, different reference and alternative-hypothesis context. Predict >80% agreement on non-tied shared vs search-only same-formula pairs for v8 and >50% shared-leader retention. Expect both to fall on v10_48. Measure old-vs-new likelihood transfer only. No claims about the correct answer or unseen queries.

CPU-only preflight and input proof per arm via cpujob 2 CPUs / 4G / 58s. Import and single-pass digest floor 1.5 CPU-s and .5 GiB. Estimate 4–25 CPU-s (.007 CPU-h) and 1.8 GiB peak RSS, including the native packing proof and measured peak geometry. Fixture check 2 CPUs / 3G / 32s, floor 2 CPU-s and .4 GiB, expect 4–9 CPU-s and .85 GiB RSS. Repeat once for corrections. CUDA through mlq and gpuscope after CPU proof on full real geometry and CPU parity with a small subset. One batch population per arm, sorted by peak count and grouped on complete queries. Estimate 5–21 GPU-s and 4–20 CPU-s (.006 CPU-h) per arm including imports and CUDA startup. Minimum ~.3 busy GPU-s at 5 TFLOP/s plus ~1.5s startup, .8 GiB host and ~1 GiB device including runtime. Expect 1.1–1.9 GiB host anon and <3 GiB GPU, declare 3G host and 4G VRAM, 2 CPUs, 37s each. Combined lead limit 90 GPU-s. CPU readout on authenticated scoring vectors and historical raw E 2 CPUs / 3G / 35s per arm, floor one 429k key alignment and digest ~1 CPU-s and .28 GiB, forecast 2–10 CPU-s (.003 CPU-h) and 1.2 GiB RSS. Discard transient collations after issuance. No writes to shared assets.
