---
date: 2026-12-11
line: board
arm: channel-limit
status: completed
result: "Even selecting among 28,815 intervals using all labels buys .00078 exact. Matching fitted v13 on 97 masked NP with one shift costs .30490 on 607 catalogue members."
topics: dev-panels, eval-protocol, neural-ranker
---

## 2026-12-11 · Can one source shift recover the v13 deficit?

After the [loss accounting](2026-12-11_board_loss-atlas.md), the NP masked deficit is .2533 vs v13 raw-window, with .2909 of label-assisted lift if every rival of the opposite route disappears. [Leading-rank interventions](2026-12-11_discovery_leader-channel.md) do not yet transfer. Measure how far a uniform generated-versus-catalogue score offset could go if an oracle chose it. Preserve every candidate, every within-channel order and all 845 cases of the direct fold and leave-library replay. Enumerate continuous rank transition intervals analytically. Use the canonical expected reciprocal rank at 25, fixed relative tie window on the original score scale to avoid obtaining artificial gains by changing the score origin. Recheck each chosen offset under the normal moving tie window. The ceiling concerns the continuous open intervals in the relative-price comparison, excluding isolated exact transition points. Include the exact zero baseline. Compare the best possible .85/.15 mix, the largest masked-NP score at that mix without exceeding the incumbent's catalogue-member loss, the least damaging member trade that could match v13 NP masked, and a query-specific choice oracle. No fit, no external calibration and no bias added to production. Prediction: a global shift buys less than .01 exact even with labels, and matching the v13 NP score this way loses more than .04 on members. The question is which score information is missing.

Use the 34,615 archived logits and read-only membership and formula roles. One pass for at most two change points per rival plus a sort, ~2 CPU-s and .5 GiB peak with imports. Expected 4–12 CPU-s, .004 CPU-h and 1.1 GiB resident, 4G, 2 CPUs, 49s via cpujob, 0 GPU. Tests on small synthetic cases include equal positions, repeated events, omitted answers, empty opportunity, tie limits and direct ranking parity. Combined fixture budget 3G/2 CPUs/45s, ~5 CPU-s vs ~2 CPU-s floor, .8 GiB RSS. No 992 or new model outcomes.

### 2026-12-11 · Fixed prices and conditional headroom

36399 measured 1.988 CPU-s, .872 GiB resident, 0 GPU. [All selected intervals and tie checks](../../data/tmp/loss_atlas_20261211/channel.json). Direct .78721 to .78799 under the best global offset (−.02901). Holding that original mix or better allows .52914 on NP, versus .51214 at baseline. To reach .76548 requires a large positive shift, at best .76676 NP and .51250 members vs .81740 originally, .54875 weighted. The perfect label-aware per-query offset gives .82348 exact. The difference from .78721 equals the gross gain from removing the opposite source's incorrect keys. Selected standard tie-window scores differed by <6e−14.

Holding a whole library out of the final fit, 28,737 intervals gave .77812 to .77980. Even dropping all competitors in the other channel gives .76359 NP and cannot match the fitted historical score. This maximum says nothing about changing the order of keys within each channel or extending the list. [Channel experiments](2026-12-11_discovery_leader-channel.md) test information available without labels. The [training exposure audit](2026-12-11_discovery_historical-exposure.md) prevents interpreting the v13 target as a clean expected outcome.
