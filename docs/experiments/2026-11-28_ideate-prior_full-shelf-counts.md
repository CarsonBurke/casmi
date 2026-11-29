---
date: 2026-11-28
line: ideate-prior
arm: full-shelf-counts
status: completed
result: "Exact full W1: cap −.00054 [−.00692,.00553]; all four zeroing arms negative. Hindsight +.03597 [.02796,.04559], +.02677–.02915 at zero absent transfer. Rank 6+ contributes +.00675 [.00316,.01219]."
topics: catalogue-prior, popularity, ranker-gbdt, dev-panels
---

## 2026-11-28 · Can the learned prior fix truths beyond the top five?

The [exact count interventions](2026-11-28_ideate-prior_count-channels.md) have little top-five capacity after paying for genuine absence and transfer. They exclude deep true keys. The [W1 order audit](2026-11-28_ideate-order_shelf-audit.md) records 64 reached truths below 25, and its +.147 same-formula oracle includes deeper ranks. The stronger hypothesis is that a moderate catalogue change brings previously suppressed low-ranked isomers into contention. Other candidate explanations are that source holdouts change rank gaps across formulas, repeated library samples bias which low-rank keys persist, or a purified occurrence prior matters only for generated keys in actual C3. Begin by replaying the whole fixed native W1 slate.

Use the same signed disjoint 1,713-owner pool, whole eligible 853,685 archive drawings, and exact released family-fold trees. Reconstruct each adjusted input and relevant relative aggregate over the full ranked slate. Use two predeclared feature interventions from previous checks: the published v5.3-scale raw count caps (within the original e-m1 trees), and one-at-a-time zeroing of each count. Recover the raw counts from the shipped feature matrix and require exact original score parity (2e-6 tolerance). Recompute merged scores at all candidate drawings, collapse each distinct key by its current highest score within the incumbent-best formula, and leave occupied formula positions fixed. Reordering inside a formula retains the original association between formulas and rank. Include all attempted queries. Read full ordinal expected MRR, class mix and bootstrap; stratify changes by original truth rank 1/2–5/6–25/>25 or missing. Compute the hindsight selector over unchanged plus the five transformations. Prevailing candidates cannot appear with new identities or formulas. This compares sensitivity within the old ranker, outside any refit or actual writer rerun.

**Before scoring.** I expect full-shelf input capping and each single-count knockout to stay below +.005 net on W1 (P=.75). I expect the true-rank 6+ stratum to add at most .012 class-weighted potential beyond the earlier top-five hindsight control (P=.65), and the full hindsight upper budget may exceed .02 under .20 hidden absent weight because of additional scope (P=.60). A small upside even in the selector plus no fixed positive arm closes the cap mechanism's deep-tail argument. If headroom grows, price how much comes from C1/C2 and require an observable signal that selects rescue direction without knowing true rank.

Cost estimate 60–180 scoped CPU-s and 1.3–1.9 GB peak anon, floor 25–50 CPU-s for six compact prediction passes of 853,685 rows through the released 300-tree paths plus <.7 GB minimum resident matrices/metadata. Read the mmapped feature table in small fold-local batches. Hash once, reuse group contexts, avoid materializing extra full feature arrays and publish only compact score summaries. Two CPUs, 2.5 GiB at priority 2, no model fits, GPU, H2 access or new exposure.

### 2026-11-28 · Read

All 853,685 original scores reproduce with zero max error. Reconstructed original source features agree within 9.54e-7. Each arm recomputes only rows whose adjusted features differ at the release's float32 precision and compares all drawn competitors within the fixed formula slots.

| W1 full-shelf intervention | Class-mix delta [95%] |
| --- | ---: |
| Cap public counts | −.00054 [−.00692, +.00553] |
| Zero papers | −.00697 [−.01419, +.00033] |
| Zero patents | −.00208 [−.01002, +.00522] |
| Zero synonyms | −.02552 [−.03679, −.01490] |
| Zero CIDs | −.00679 [−.01699, +.00330] |
| Per-query truth-aware best fixed arm | +.03597 [+.02796, +.04559] |
| Hindsight contribution from originally rank 6 or lower | +.00675 [+.00316, +.01219] |

The oracle helps 190 owners, of which 71 are below rank five and add +.00589–.00611 after absence sensitivity. The overall oracle retains +.02677–.02915 after assigning zero gain to .27–.20 hidden absent weight. Converting roughly 69–75% of that budget is needed for +.02 before charging false moves. All preregistered forecasts held. The capacity disqualifies a claim that the earlier top-five oracle bounded the whole shelf. The exact full ranking still gives no positive fixed count intervention. Existing scoring context cannot distinguish these switches from the harms.

Failure locus: inputs. The observable publication channels can reverse the right decision in some lists and the wrong one in others. Perfect per-query intervention selection requires evidence not supplied by the recorded slope.

CPU job 29947 used 53.64 scoped CPU-s and 1.36 GB anon with the two-CPU batched projection. Runtime was below the cost forecast. No fit, GPU, writer rerun or new exposure.

[Code](../../data/tmp/ideate_prior_20261128/full_count.py) · [Full replay receipt](../../data/tmp/ideate_prior_20261128/full-count.json)
