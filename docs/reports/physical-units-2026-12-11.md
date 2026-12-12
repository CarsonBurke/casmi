# V34 physical units · 2026-12-11

**Two ordering reversals on one synthetic centroid.** [Three CPU tests](../../tests/test_v34_physical_units.py) passed. They exercise the attribution helpers, grid extraction, physics-only neural normalization and conditional issuer. Global scores and mixture likelihoods are fixture inputs. No checkpoint or data read.

* **Intensity floor.** Packed square-root weights in ratio 1 to .00046 with grass τ=.01 produce weak weight w≈9.83e−9. Both predictions X=1e−7 and Y=1e−6 exceed w. X is closer in absolute log error. Forward floors w to 1e−6 for residuals, so X now has +ln(10) error and Y zero. The shared underprediction feature X−Y is +ln(10/8), while both individual imbalance values (w−p)/(w+p+1e−8) are negative. With only shared absolute error active at synthetic β=−1 and RMS=.5, raw +1 becomes 1−2 ln(10)≈−3.60517. Swapping graphs negates both margins. The uniform feature survives even at tiny positive w. The floor may be intentional stabilization. A positive residual below it cannot establish physical underprediction.
* **Cut depth.** For one matched item, X has one- and three-cut fragments with conditional probabilities .25 and .75. Y has a two-cut fragment. V34 gives 5/6 and 2/3, hence +1/6 in shared cuts. Substituting [serve_scorer.compute_peak_posterior_attribution](../../src/casmi/forward/serve_scorer.py#L685) gives row minima 1/3 and 2/3, hence −1/3. Preserve the channel-conditioned reduction when reusing cached attributions. The test uses the older helper for its identical residual formula and replaces its cut output with the live V34 helper. It does not execute the full Forward pass.

## Channel contract

[Forward](../../src/casmi/v33/joint_forward_pairformer.py#L1917) → [paired extraction](../../scripts/v33/response_physics.py#L61) or [grid extraction](../../src/casmi/v34/physical_grid.py#L101). Zero-based FP32 channels, natural logs. Let d be log gated signal density minus log noise density, q the softmax of log item probability plus Gaussian log density over edges matching this peak, and P the sum of normalized item probabilities on those edges before Gaussian weighting.

| Observed | Units and sign |
|---|---|
| 0 matched, 1 posterior, 2 llr | Finite signal support, sigmoid(d), d clipped to [−15,25] nats. Unmatched gives 0, 0, −15. |
| 3 peak_ll | Log mixture density per m/z, noise alone if unmatched. |
| 4 p_pred, 5 log_p_pred, 6 missing | exp(clip(ln P,−40,0)) capped at .99999, its log, zero-probability flag. Missing gives 0, 0, 1. Zero log here is a sentinel. |
| 7 w_safe | [Full-scan weight](../../src/casmi/forward/physics_v5.py#L424) from normalized √intensity, optional peak masking, grass suppression and count correction. No top-48 renormalization at extraction. |
| 8 ll_norm | (peak_ll − log noise density) / max(1, log range), clipped [−10,20]. |
| 9 intensity_residual | ln(max(w_safe,1e−6)) − ln P, clipped ±10. Uses P before storage clamps. Positive means prediction below the floored weight. |
| 10 water, 11 nl64 | q mass on water lanes and lanes ≥42 respectively. Lane 60 counts in both. |
| 12 cut_depth, 13 edge_entropy | q average of [conditional fragment means](../../src/casmi/v33/joint_forward_pairformer.py#L1329) of clip(cuts/3,0,1), then Shannon entropy of q in nats using terms q>1e−7. Channels 8–13 vanish on unmatched peaks. |
| 14 ll_obs, 15 ll_fwd | Broadcast global 1 then 0 on each selected ion. |

Global 0 is ll_fwd = ll_obs + absence_weight × smooth_log_m. Global 1 is ll_obs = sum(w_safe × peak_ll) over the whole scan. For valid scans with matched detectable mass M counting each item once, [global 2](../../src/casmi/forward/physics_v5.py#L3091) is unmatched_mass = 1−M (larger means more missing). Global 3 is smooth_log_m = ln((M+exp(floor))/(1+exp(floor))) ≤ 0, using −100 for missing log M in smoothing. Larger means better coverage.

## Two separate readers

[Neural fit](../../scripts/v34/fit_response.py#L74) and [inference](../../src/casmi/v34/physical_grid.py#L300) use asinh((asinh(x)−μ)/√(population variance+1e−6)) per observed channel, pooling fit ions across both sides before BF16 storage. Only globals 1 and 0 enter through broadcasts, so scans with more selected peaks contribute more copies to fitted moments. The [reader](../../src/casmi/v34/response.py#L69) sums X−Y contributions gated by confidence divided by √valid count. Its [auxiliary target](../../scripts/v33/response_intensity.py#L60) is the X−Y log ratio of fragment TIC shares from squared packed weights, clipped ±5 and oriented by paired_loss. At fixed w away from clamps, residual X−Y instead equals ln(P_Y/P_X).

[Conditional calibration](../../scripts/v33/issue_physical.py#L93) starts from unstandardized channels. It differences all four globals X−Y and separates unique and shared positive-weight support. Peak deltas use 1/√count or w/‖w‖₂ over usable peaks with pair-mean w. LLR is clipped again to [−5,12] for the basic LLR feature. Explicit log_p_pred is unused. [Ridge logistic fitting](../../scripts/v33/physical_correction.py) leaves raw Δll_fwd as offset and adds β dotted with 100 X−Y features divided by fit RMS (fallback 1 below or at 1e−8), clipped ±8, including raw again. Positive log odds favor X. [Slate projection](../../scripts/v34/slate_model.py) sums signed edges per graph divided by slate size including self, then averages across scans.

[Same-formula loss .13562](../experiments/2026-12-11_board_loss-atlas.md), [strict cross-channel override Δ−.02567](../experiments/2026-12-11_v33_response-transfer.md) and [whole-slate raw .385115 → conditional .420765](../experiments/2026-12-11_v34_slate-model.md) describe different reads on 845 development owners. These fixtures establish neither mechanism's prevalence or fitted effect and cannot explain those results.
