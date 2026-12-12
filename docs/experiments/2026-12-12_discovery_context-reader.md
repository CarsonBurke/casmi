---
date: 2026-12-12
line: discovery
arm: context-reader
status: completed
result: "38973 supplied 18,038 context .70871 vs .70374 (+.00497 simultaneous [.00008,.00985]), donor .70887. 38974 historical .24590 vs .23761, joint .49757 vs .51083. Local context overfits newly visible states."
topics: architecture, inverse, training-recipe, analogs, dev-panels
code: scripts/discovery/context_fit.py
scratch: data/tmp/discovery_context_reader_20261212/
---

## 2026-12-12 · Can chemistry and donor context separate equivalent events?

Records search for in-context-library, attachment-shift, bridge alias, and local analog found [38852](2026-12-12_discovery_cleavage-reader.md) .70374 vs .59111 but only 115 of 2,490 top-one rescues over a rival with identical peak support. [38882–3](2026-12-12_discovery_cleavage-alias.md) found exact equivalent chemical inputs on 5,878 reached-owner menus, [36669](2026-12-11_discovery_attachment-rank.md) found poor transfer on equivalent formulas. [38841](2026-12-12_discovery_analog-memory.md) found +.0391 from conserved root inventories but .0326 from mere aligned peak presence. These can overlap with the new physical evidence.

Keep the same physical process, 70,902 family-routed FIT owners, constant transfer offsets, 4 epochs, and order objective for three from-scratch arms. Root enriches each directed side with learned chemical context one and two bonds from the actual cleavage. Donor uses common query-matched, copy-screened references and jointly optimizes conditional occurrence with evidence of shared structure and measured retained sides. Context learns both. The fourth arm adds a conditional scoring rule within the equivalence class of the true answer's measured peak support. Give no gradient to unreachable outcomes. The conditional rule is proper under the correct model because peak cover classes are determined before any answers are supplied and the relative probabilities within each class are still conditional softmax. This does not imply optimality under misspecification.

To avoid a matching-key veto becoming an anti-reference shortcut (659 menus), limit learned reference effects to monotone functions of conserved or common evidence. No detector for whether any donor is the proposed answer. The conditional position objective can learn to ignore a signal. Intervention at the fixed integrated arm deletes endpoint-context or donor terms. Never use the grating variables as model inputs. Treat the actual [historical masks](2026-12-12_discovery_ion-bridge-live.md) as a separate exposed reporting domain with independent donor checks. Keep transfer and public offsets separate. No board claim, no opening reserve.

Predict .719 root / .709 donor / .724 context / .725 conditional vs .70374 paired on 18,038 supplied-composition decisions. Forecast .761 joint, root Δ+.020 same coverage AUC and donor Δ+.004, and conditional Δ+.005 over context on the same coverage AUC. Predict historical .253 root, .529 root joint, mixture unresolved vs paired after choosing a harder class. Exact aliases may be reduced without being economically distinguishable. Primary contrast context versus paired RR on all 18,038. Protect conditional rule analysis by measuring all owners and the gain on signature peers jointly. Output plans and checks signed before scores or inclusion of labels.

Estimate .006 CPU-h for fixtures and plan, .002 floor import, 1 GiB anonymous vs .5 floor. Profile 20–29 GPU-s with 10s minimum upstream binding plus 2s compile. Fitted path ~72 GPU-s with clean startup, lower bound 12s from 38826 amortized updates plus 10s loading. 4 GiB host cap with 2–2.6 GiB expected anonymous and 5.5 mapped RSS, floor .95 anonymous, 10 GiB VRAM vs 6.5 GiB resident incidence + codes and signals. Issue all held energies in ~18s vs 5s floor reading and hashing, 4 GiB RAM, 5 GiB device. Grade after closure via CPU job ~.005 CPU-h, .0015 floor imports and family sums, 3 GiB peak, 1 GiB floor.

### 2026-12-12 · Profile and decision

[Endpoint coverage](2026-12-12_discovery_cleavage-context.md) finds only 244/14,662 supplied and 67/2,539 historical previously identical alternatives remain indistinguishable after adding neighborhood codes one and two bonds away. At hit-bearing roots alone 4,937/1,901 remain. The implemented context enters both rates (including absent events) and mark intensities. Eleven CPU fixtures 38942 passed using .36 GiB anonymous. 38939 prepared the reproduction inputs.

38943 all four actual optimizers: 12.47s upload, 14.93s worker. 5.651 GiB allocated, 6.838 reserved, 1.61 anonymous and 4.34 mapped RSS. Per 48 warm steps, donor .0942s, root .2117s, both .2127s and class objective .2138s. Identical graph capacities and >99.7% useful positions as 38810. Most additional work lies in sharing gradient across a handful of frequent chemical codes. The mark and activation graph remain fused. Budget from measured sums 33.82s CUDA updates, ~56s total with publication and full verification, 5 GiB host and 10 GiB GPU, bound 93s permitting disk or device co-tenancy. Subsequent coders should profile grouped reductions for the repeated indices.

### 2026-12-12 · Compared independently on complete menus

38948 trained all four arms, [fit](../../data/tmp/discovery_context_reader_20261212/fit/fit.json) 65644f27fd499dc862489411233cd9c9cfb95cb963ec3abb30c01df1cc8abaca. Worker 53.39s including 13.40s loading, 2.06 GiB host anonymous. 38963 tested outside odds retention and invalid price rejection. 38966 decisions cc24211df4160b207d480a0d0038e6139f7dcee21202492e25642434a0b42c1a and 9ac1e4d450c264a3049d78f2459e28e7a2d3d3e12f8afbbbeba6e2def2d3c661, peak RSS 2.83 GiB, 1.55 anonymous, 2.36 device reserved. [Independent grader](2026-12-12_discovery_context-grade.md) with 66 comparisons.

[38973](../../data/tmp/discovery_context_grade_20261212/receiver/grade.json) all 18,038 queries supplied formula, root .706070, donor .708874, context .708706, extra conditional .708347 vs paired .703740. Joint context .746511 vs .745698. Donor alone Δ+.00513 simultaneous [.00311,.00716]. Same coverage AUC .79360→.79425/.79785/.79745/.79909. [38974](../../data/tmp/discovery_context_grade_20261212/historical/grade.json) historical mixed root .238519, donor .244088, context .245904 (+.00829 [−.01505,+.03163]) and extra conditional .240256. Joint context −.01326 [−.03713,+.01060]. No supported gain from the auxiliary objective on primary RR.

The training accuracy difference .688 root vs .595 donor mostly disappears. NLL worsens .079 with root. Within 13,245 genuinely disambiguated bridge aliases localized by observed ends the root changes 868 in the correct direction and 881 in the wrong one. Root moves all 14,418 resolvable pair margins, none of the 244 unresolved. Capacity to express a distinction does not establish whether FIT determines its direction. Replace free learned code offsets with a shared smooth atom function, preserve the physical events and measure their false-positive rate on hard scaffolds. Donor training survives family shifts without demonstrating public deployment value.
