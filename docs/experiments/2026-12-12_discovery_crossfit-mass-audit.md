---
date: 2026-12-12
line: discovery
arm: crossfit-mass-audit
status: completed
result: "39757 validated all 31 prefix positions and exact exclusions for 70,902 FIT owners against 360,990,403 prices. All 54,002,784 uniform contacts match. Residual k≥24 for leaders and k≥1 for stratified."
topics: inverse, eval-protocol, training-recipe
code: scripts/discovery/crossfit_mass_audit.py, tests/test_discovery_crossfit_mass_audit.py
---

## 2026-12-12 · Reconstruct the proposal from raw FIT scores and native intervals

Records search for crossfit-mass and 39573 found [the new denominator](2026-12-12_discovery_crossfit-mass.md), [the physical OOF producer](2026-12-12_discovery_fit-structure.md) and [the complete 39580 price tape](2026-12-12_discovery_fit-structure-issue.md). No existing check independently reconstructs all eight projected competitors, all 31 eligible prefix entries, 24 uniform draws and their overlap under the [new proposal](../../scripts/discovery/crossfit_mass_bank.py).

Authenticate the physical 70,902-owner FIT roster, exact target addresses and 360,990,403 catalogue prices. Check every ordered unmeasured prefix against the full price tape using only strictly higher scores and earlier physical ties at the boundary. Verify all proposal positions belong to each owner's inventory, every FIT positive is excluded, the fresh randomization domains differ from ancestor domains, conditional overlap always leaves a finite exhaustive or sampled denominator, and the rank schedule covers every active stratum position over 24 passes. Replay the published uniform random ranks by sampling literal inventories after removing direct FIT witnesses. Compare physical positions without calling the builder's draw or selection functions.

Predict exact identity of 9,808,756 distinct sampled alternatives and the 10,857,045-position union, with 565,851 active positions among the first eight and 2,180,268 prefix entries including exhaustive small inventories. Predict minimum k≥24 on non-exhaustive top-8 proposals and k≥1 after removing 31 entries. Count the k=1 cases since they have no sample variance estimate. No new grades, receiver, reserve or physical product. Fixtures via cpujob 1 CPU, 3 GiB and 24s. Estimate .0015 CPU-h, 1 GiB RSS vs .43 GiB and 1.5 CPU-s imports. Full replay via cpujob 1 CPU, 4 GiB cap and 32s. Forecast 6–15 CPU-s (.0042 CPU-h), 2.5 GiB RSS, .9 GiB anonymous. Minimum one authentication and linear rank pass over the 1.444 GB tape plus 18,957 distinct formula inventories and ~55M overlap reads, 3 CPU-s and .7 GiB anonymous with imports.

### 2026-12-12 · Full physical replay

39752 passed both independent [fixtures](../../tests/test_discovery_crossfit_mass_audit.py) in 2.44 pytest seconds at .45 GB sampled anonymous. Tests move the included tie boundary, duplicate a physical slot, reorder a proposal, corrupt a turn and omit valid rows.

39757 checked [39727](../../data/tmp/discovery_crossfit_mass_20261212/bank/receipt.json) SHA-256 `4844f878aef79e616aa4232ab80f1d664e03f8911e7a8eb476d794d2313c976a`. All 70,902 ordered prefixes matched the native [39580](2026-12-12_discovery_fit-structure-issue.md) scores and physical tie order. All 54,002,784 uniform comparisons matched the literal lottery. Zero direct FIT-positive contact among 31,766,682 eligible representatives. The 9,808,756 distinct uniform rows, 10,857,045 rows after including all prefix positions and 565,851/2,180,268 entries at depth 8/31 matched the release. All 1,078 owners with at most 32 alternatives have exact coverage by the shared draw and no additional projection.

For 69,824 non-exhaustive owners across 24 passes, remaining sample counts after removing the first eight ranged from 24 to 32, with 2,181 cases at 24 and 1,371,323 at 32. After removing 31 positions, 38 cases reached one remaining observation, 761 reached two, and 1,022,194 retained all 32. No proposal saw an invalid denominator. The stratified arm cannot estimate within-draw variance on those 38 individual draws and uses no such correction. This replay verifies the schedule, independently of training and of whether the competitors improve learning.

4.532 process CPU-s, 2.347 GiB peak RSS including mapped scores, .555 GiB sampled anonymous. No outputs beyond logs and this record.
