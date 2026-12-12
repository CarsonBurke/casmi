---
date: 2026-12-12
line: discovery
arm: retrieval-response
status: running
result: unknown
topics: inverse, architecture, training-recipe, instrument-shift
code: scripts/discovery/retrieval_response.py
scratch: data/tmp/discovery_retrieval_response_20261212/
---

## 2026-12-12: Learn the response to weak evidence from molecular comparisons

Records find learned amplitude, learnable power, learned exponent and power transform recovered [40887](2026-12-12_discovery_retrieval-amplitude.md), separate amplitude pathways +.02801 [.02291,.03312] over width alone. The [orbit](2026-12-12_discovery_path-orbit.md) exponent concerns physical event counts. Found no analogous learned intensity map in this inverse. [38468](2026-12-12_discovery_mass-grade.md) precise fragment-grid replacement lost .00837. [40984/83](2026-12-12_discovery_duplex-regate.md) support retaining the separate pathways on production product order. Test [response curves](../ideas/retrieval-response.md) initialized to the two Duplex powers, keep its 202,415,104 core parameters and 1,680 update schedule. No amplitude fitting from other roles or answer joins.

For both response pathways apply a multiplicative correction exp(4*tanh(y)) to each power, retaining its row norm. Piecewise linear log2-amplitude interpolation of y at nine knots −16,−14,…,0, constant extrapolation. Allow nonmonotonic amplitude response. Global learns just two nine-knot corrections. Physical learns separate functions for each of the eight fixed observation channels. Conditional further allows linear modulation of y by clipped log2(n_eff / 64) / 3 where n_eff = sum(w)^2 / sum(w^2) over positive observed amplitudes, including common training dropout. Preserve zeros and recover Duplex at zero knots. Predict .605, .609 and .613 standalone vs .60215, .791/.792/.794 fixed joint vs .79070. Verify learned weights and inspect functional response before interpretation. Amplitude is pooled frozen token weight after per-scan and owner normalization, not detector intensity. This is an intervention on likelihood geometry.

Repeat the [occupancy protocol](2026-12-12_discovery_retrieval-occupancy.md) against 40887 on exactly 70,902 FIT and 18,038 held TRAIN owners with supplied formula, signed issue before answer join, Structure and Duplex verified on all four cuts, catalogue RR@25 primary, expected recall@128 and frozen physical offset secondary. Keep 446 misses and all 5,003 training-negative contacts, report complement. Six pairwise simultaneous family-bootstrap intervals per endpoint. No new roles, no production claims.

Costs from 41001/07. Fixtures and plan each cpujob 2 CPUs 3 GiB 28s ~.002 CPU-h and 1 GiB RSS vs 2s imports and .45 GiB. Two passes of all three models gpuscope 2 CPUs 5 GiB host 26 GiB VRAM 53s, ~21–34 GPU-s .011 CPU-h 3.1 GiB RSS, floor 6s load plus 10s replay, one additional 275 GFLOP contraction per step for differentiable input, 16–18 GiB device allocations. Full projected 142–176 GPU-s .05 CPU-h 4.5 GiB worker RSS vs 110.7s base replay plus coverage gradient and 2.43 GB signed publication. Revise after profile. Issue and grade costs to follow.
