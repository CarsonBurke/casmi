---
idea: angular-adam
title: Preserve the adaptive step length while sharing it with weak chemistry directions
status: open
since: 2026-12-12
pitch: Keep the precise displacement selected by an adaptive optimizer for each chemical map while rotating its update toward a direction that also learns the weaker contrasts.
---

# Preserve the adaptive step length while sharing it with weak chemistry directions

## Claim

Dominant spectral effects, such as confidence in a strong peak, can occupy most of a shared matrix update. Learning to separate isomers also needs subtle directions that explain intensity changes across otherwise similar products. Preserve the Frobenius norm of the actual adaptive update on each physical map. Split the angle equally between that step and its closest equal-singular-value action. Form the map in the coordinates in which it acts on a real decision, with opposite endpoints side by side, even if two halves share one stored weight tensor. Retain weight decay and per-coordinate moments. This lets independent chemistry contrasts develop alongside the strongest effects without a second model, an arbitrary matrix rate multiplier or additional owner visits.

## Attempts

### 2026-12-12: Conditional cleavage

[Cleavage dynamics](../experiments/2026-12-12_discovery_cleavage-dynamics.md) compares the rotation to the same unrotated coordinate update at identical rates and second-moment timescale, using symmetric treatment of both physical endpoint roles. Slow and fast variance and an extended plateau have separate controls.

Failure locus: pending

### 2026-12-12: Matched physical reader results

[40314, 40346/47, 40388/89](../experiments/2026-12-12_discovery_cleavage-dynamics.md). At fixed schedule and variance memory the rotation lowers final-pass NLL .85133 → .80766. Paired RR gains +.00538 [.00398,.00681] on the 18,038 supplied joint development menus. On 1,438 raw products it adds +.00284 [−.00181,.00756]. The complete training recipe improves raw RR by .00940 [.00381,.01523] versus the original reader, mainly within a formula. Product and mark cumulative leading displacement energy falls from .730 to .311 while one-step norms match to rounding on the rotated trajectory. Reuse [the same optimizer](../../src/casmi/inverse/angular_adam.py) with explicit extra maps to test whether the effect carries into graph propagation.

Failure locus: none
