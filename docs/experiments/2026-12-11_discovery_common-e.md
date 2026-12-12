---
date: 2026-12-11
line: discovery
arm: common-e
status: completed
result: "37935 measured v8 E for all 34,615 development positions. Replacing hidden raw likelihood retains 225 of 332 leaders vs proxy 46. Remeasuring every rival preserves 93.86% of shared same-formula pairs and 270.63 leaders. No identification grade."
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

## 2026-12-11 Input dimensions and empty support

37888 confirmed one 64×2 main E model, P256, learn_fwd_scale false, and s_ret_recenter_to as the sole config key lost in the main reader. Original packed spectra have at least one ion in each of 2,053 acquisitions. The V34 fragment selector has 82 slots across two owners with no selected fragments. Retain their valid all-ion Forward aggregates and retrieval values, pass a completely empty peak mask to E and separately report their count. Never inject a dummy observed ion or a candidate-specific maximum. The full v8 projection must have a measured ion on each owner. Schema read 1.35 CPU-s, .81 GiB RSS and .35 GB anonymous. Continue the registered CPU preparation cost for each full arm, one exact packed-vs-native model control on a median nonempty query and an empty-peak control where present.

## 2026-12-11 V34 control launch

37897 passed four synthetic tests including canonical restoration, candidate reversal, empty peaks, changed anchors, changed weights and refusing extra source fields. 37900 prepared v10_48, 3.42 CPU-s, .994 GiB RSS and .567 GiB anonymous. The 79,185 pooled centroids occupy 3,243,417 cells after native capping. Sorting by peak length leaves 3,313,497 padded cells across 66 batches. Median-length and empty-axis observations on 82 candidates agreed with the native CPU reader to 9.54e−7 across batching. Freeze float32 E and source hashes bound in 6e5debbb. Expect 5–15 GPU-s, 3G host, 4G VRAM, 37s as above. No training.

## 2026-12-11 V34 output and transfer measurement

37903 published the v10_48 projection 0c073975 after 1.605s of E scoring, 3.28 CPU-s, 1.68 GiB RSS, 1.14 GiB anonymous, .349 GiB CUDA allocated and .568 GiB reserved. The CUDA job used a peak .99 CPUs and 1.2 GiB VRAM with context. Price v8 at 1 CPU, 2G host, 2G VRAM, 24s, ~5–12 occupied GPU-s and 4–11 CPU-s. The cap on the size of padded attention stays the same. For both likelihood reads, include the old-style hidden-only replacement alongside recomputation on all the formerly scored keys. Count writer-only first places separately. This diagnostic tests whether the score shift travels under hybrid substitution. No model, grade, threshold or policy selection. Test tied, mixed and disjoint leaders and within-owner pair construction with the registered fixture budget. Correct the fixture description above. 37897 checked changes to measured ion weights and score-file tampering. Its checkpoint was synthetic and fixed.

## 2026-12-11 V34 comparison and movement attribution

37917 passed five checks including a case in which replacing only hidden scores changes a winner while comparing consistently recomputed evidence preserves it. 37921 on 24,230 previously scored positions found 84.09% agreement across 72,565 shared versus search-only same-formula raw E margins, 60.85% within one old likelihood unit. Keeping visible scores fixed and replacing hidden ones preserved 51.12% of 332 shared leaders. Recomputing both sides preserved 154.63/332. Including writer-only candidates retained 143.60/332 and gave writer-only 104.16 top slots across all 845 queries. Fractional leading counts reflect ties. 2.04 CPU-s, 1.05 GiB RSS and .60 GiB anonymous.

The [projection](../../scripts/discovery/choice_inputs.py) already carries raw E and delta_ll_E. Attribute movement among the known search keys by replacing either their implied original Forward anchor or the comparative residual alone. The two substitutions are diagnostic arithmetic. Changing Forward also changes what the residual network sees, so holding delta fixed is a direct-anchor effect only. Predict v8 changes fewer same-formula pairs via its direct anchor than through its residual. Report exact tie counts, role of E in moving a writer-only candidate to first, and discrepancies between implied anchor and archived v8 scores. One CPU-only joint read on the two completed arms, 2 CPUs / 3G / 35s, minimum one projection plus raw key alignment (~1 CPU-s and .3 GiB), estimate 2–10 CPU-s and 1.2 GiB RSS. No new GPU, grades, or learned model for this measurement.

## 2026-12-11 Native launch

37933 bound [37918](2026-12-11_v35_common-forward.md) 879662f9 on all 84,107 keys and 11,316,076 per-candidate peak measurements. Native p256 pooling retained 153,066 distinct query peaks with zero empty owners. Padding cost 72,790 of 6,340,896 cells, 189 batches. Exact oracle agreement on a median-length 41-candidate query. 3.68 CPU-s and 1.16 GiB RSS. Launch 750aee4c at the revised v8 limits above.

## 2026-12-11 Matched E and integration

37935 scored all 845 owners including every shared, search-only and V5-only slot. 1.676s scoring, 2.94 CPU-s, 1.745 GiB RSS, 1.20 GiB anonymous, .351 GiB CUDA allocated and .545 GiB reserved. Both CPU preparations were discarded after byte-verified readback. The two [signed directories](../../data/tmp/discovery_common_e_20261211/) contain receipt.json and scores.npz, 833,109 bytes for v8, 833,127 for v10_48. [Reader](../../scripts/discovery/common_e.py), [preparer and issuer](../../scripts/discovery/common_e_issue.py), [transfer](../../scripts/discovery/common_e_check.py), [movement audit](../../scripts/discovery/common_e_movement.py) and [fixtures](../../tests/test_discovery_common_e.py).

```python
from scripts.discovery import common_e
primary = common_e.load("fa6c32786fac5e2382060c31311d3e5e04e9f3c33f98c6a604714c54b66cace2")
control = common_e.load("0c073975f09571d381103ade8ac6a9c41f97d79c9615b6b53659468ba7d80ab5", "v10_48")
```

Use log_L_E for high-is-good raw common likelihood. Each arm returns three float64 vectors length 34,615 in the exact Direct slot order. ll_fwd + delta_ll_E recovers log_L_E in original float32 arithmetic. Both use one source-blind set of candidates, all positions with the same query jointly. C1 features are zero throughout. Historical queries also had many extra and alternate rivals. Discovery choice and v35 common calibration consume these arrays. The latter's fitted six-term ll_E has a different scale, ancestry and leader count. The common scorer consumes no such calibration.

37938 raw likelihood agreement on known search keys, 1.69 CPU-s, 1.12 GiB RSS, .72 GiB anonymous. A hidden-rivals-only substitution improved over 37873's raw-E approximation. Recomputing all inputs redefines the likelihood and its location. Replacing just the holes still puts scores from different contexts in competition.

| Transfer of earlier raw likelihood | v8 | v10_48 |
|---|---:|---:|
| 77,577 shared vs search-only non-ties | 94.03% | 84.65% |
| 72,565 same-formula non-ties | 93.86% | 84.09% |
| 17,327 non-ties within 1 old unit | 77.41% | 60.85% |
| Old top retained after replacing only shared, when old winner shared, out of 332 | 225 | 169.71 |
| Old top retained after rescoring all known, when old winner shared, out of 332 | 270.63 | 154.63 |
| Old top retained competing with all proposals, when old winner shared, out of 332 | 254.60 | 143.60 |
| Known-key overall MAE | .984 | 1.421 |
| Known-key MAE after within-owner centering | .484 | .927 |

37940 measured 2.03 CPU-s, 1.11 GiB RSS and .71 GiB anonymous. Earlier raw log_L_E minus delta_ll_E recovered the archived v8 Forward sum to 3.54e−6 on all known keys. Replacing just the anchor in the old sum with the new v8 anchor changed it by .00939 MAE, reversed only 73 same-formula pairs and retained all 332 shared leaders. Replacing just the comparative residual changed it by .98343 MAE, reversed 4,455 and retained 268. Replacing both reversed 4,449 with 11 ties and retained 270.63. For v10_48 the corresponding single-term reversals were 3,956 and 8,863. This localizes direct movement to the learned comparative pass on the new inputs. Raw per-peak Forward, learned channels, rival set and centered scores all contribute to that pass. The decomposition cannot separate them.

Across 845 owners the v8 anchor alone assigned 98.51 first places to writer-only rows, falling to 78.22 after the learned adjustment. Mean deltas were −.175 for writer-only, +.893 for shared and −.045 for search-only slots. No source tag enters E, but conditioning on proposal overlap changes the observed mix. The [channel intervention](2026-12-11_discovery_common-e-channel.md) will examine sensitivity to Spec2FP retrieval directly. These are prediction movements, not identification outcomes. No protected sample, probability calibration, leaderboard estimate or deployment decision.
