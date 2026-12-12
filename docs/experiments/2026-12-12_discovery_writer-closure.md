---
date: 2026-12-12
line: discovery
arm: writer-closure
status: completed
result: "38454 TRAIN 446 supplied formula absences. One exact rooted end in 410 generated menus, both sides of a legal donor join in 296, whole graph in 260. Of 98 donor-grammar failures, 70 still have a correct end."
topics: generation, writer, inverse, dev-panels
code: scripts/discovery/writer_closure.py, tests/test_discovery_writer_closure.py
---

## 2026-12-12 · Does the generated menu contain one correct piece, two separately, or neither?

Records search for join-decisions, inverse-writer-absent, two-port, rooted terminal and one half found [38424](2026-12-12_discovery_join-decisions.md), [the 446 scope](2026-12-11_discovery_inverse-writer-absent.md) and [earlier compact terminal classes](../ideas/compositional-complement.md). No matched decomposition for the new single-checkpoint Structure menus. Test the [conditional completion idea](../ideas/port-completion.md) by giving an oracle access to all balanced rooted sides that could be obtained by cutting any offered product graph at any non-ring single bond. The oracle may combine sides from different generated molecules. Test exact end identity, including atom labels, hydrogens, charges, bond order and connection site. Compare against (i) perfect selection from the actual balanced vocabulary and (ii) an oracle completing the rest of the molecule from scratch. Among baseline 260 reached check that both sides are recovered, not only their masses. Check 348 available under the 392,689-piece roster, legal when two distinct donor witnesses exist. Count non-neutral products and unsupported inventory, then inspect illustrative exact drawings and wrong turns. Keep diagnostic labels in the judge. No search or new model access.

Prediction before measurement. Of 88 available-but-pruned examples, ≥50 with at least one exact feasible rooted side somewhere in the menu but ≤30 with a matched pair recoverable across products. Expect fewer than 20 of the remaining 98 outside grammar support to have any intact balanced terminal. Any claimed bound is conditional on these offered products, the supplied correct formula and the physical roster. It grants the right choices and exact attachment, so it is intentionally optimistic. Preserve all 446. No confidence or leaderboard claim.

CPU only. Read existing canonical certificates and graph cache, use a signature prefilter and only canonicalize matching sides, no molecular parser or full cross product. Fixtures via cpujob 2 CPUs 4 GiB 50s, estimate 3–19 CPU-s (.0053 CPU-h), .9 GiB RSS against 1.5s/.45 GiB imports. Full audit via cpujob 2 CPUs 5 GiB 90s, estimate 10–44 CPU-s (.0123 CPU-h) and 2.1 GiB peak RSS, .85 GiB anonymous, vs 5s/.55 GiB anonymous for authentication, 446 query traces and a compact pass over offered certificates. Retain aggregates only in the record.

### 2026-12-12 · The lost complement

38452 passed three fixtures including a wrong attachment, a ring, a charged graph and an empty target set. 8.85 pytest seconds, .55 GiB sampled anonymous. [38454](../../scripts/discovery/writer_closure.py) bound [38424](2026-12-12_discovery_join-decisions.md) receipt `bd7e499dce20b7f53c50d88c287b79340b01b137dcd0d5a54c291546a046280b`. It recovered all 260 generated identities, all 348 legal balanced witnesses and both terminal matches by the ordinal of every whole hit. 4.401 CPU-s, 1.244 GiB process RSS, .553 GiB sampled anonymous. The 418,868 owner × product positions have zero non-neutral drawings under the signed total charge convention. This does not certify chemical plausibility.

| Owners | ≥1 balanced bridge | ≥1 side in lexicon | Matched end among 1 / 5 / 25 / 128 / all | Matched end of feasible pair, all | Both sides of same feasible pair, all |
|---|---:|---:|---:|---:|---:|
| All 446 | 443 | 439 | 208 / 283 / 351 / 382 / 410 | 339 | 296 |
| 98 outside the grammar | 95 | 91 | 14 / 29 / 48 / 56 / 70 | 0 | 0 |
| 88 pruned | 88 | 88 | 17 / 32 / 49 / 67 / 80 | 79 | 36 |
| 260 reached | 260 | 260 | 177 / 222 / 254 / 259 / 260 | 260 | 260 |
| 77 reached but below 25 | 77 | 77 | 27 / 45 / 71 / 76 / 77 | 77 | 77 |

Numbers use ranks by generated whole-structure prices alone, ties by release order. A matched end means exact rooted atom, hydrogen, charge and bond correspondence at the marked attachment after cutting any balanced single bridge in any offered structure. Ring and aromatic helper bits are removed from both sides before recanonicalizing. The lexicon check separately uses the original richer labels and distinct donor test. Both sides can occur in different drawings. An answer outside the two-donor grammar may have a matching end if the unoffered complement would have to be generated. There are 80 matches of some end among the 88 pruned but only 79 that support a legal existing-vocabulary pair.

The forecast of ≥50 with a usable legal end held (79), but 36 rather than ≤30 had both legal ends separately available. The biggest surprise is 70 rather than <20 among those whose full structure the vocabulary could never express. The first 25 scored drawings alone have an exact rooted end for 97 of 186 missed structures. This result grants which component is correct and makes no assertion about a decoder's conditional accuracy. A blind [terminal proposal experiment](2026-12-12_discovery_terminal-start.md) addresses selection cost.
