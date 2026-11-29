---
date: 2026-11-28
line: ideate-prior
arm: report-width
status: completed
result: "Report selectivity Δ −.00042 [−.00112,.00016] W1, 0 H1, −.00686 [−.01157,−.00303] native NP500. Optimistic matched-slot ceiling +.01278 [.00636,.02068] W1 with C3 unchanged."
topics: catalogue-prior, popularity, dev-panels
---

## 2026-11-28 · Weight primary reports by the number of formula peers they nominate

The [matched DOI replay](2026-11-28_ideate-prior_occurrence-lineage.md) favored more works and lost. Its assumption that each work independently nominates one structure can fail when primary records report multiple same-formula structures in one series. The [temporal rollback](2026-11-09_legacy_lead-takeover-temporal-reach-of-new-natural-products.md) treats contemporaneous structures as a family of related discoveries. The record search did not find a held rerank that prices the within-formula breadth of one DOI.

Use the same three admitted source snapshots, including all raw classified COCONUT rows and the archived LOTUS plant DOI census. Form distinct triples of normalized DOI, raw structure formula and standard connectivity key. A single DOI nominates one unit of occurrence mass spread uniformly over its distinct same-formula standard keys. Give each candidate the mean report selectivity among the works where it appears. Compare only within a frozen formula and exact source bitmask, requiring at least one DOI per competing key. W1 and H1 freeze the capped-popularity coarse bin too. For the NP500 native proxy, raw popularity is unavailable. Report W1 C1/C2 as the primary transfer estimand and hold W1 C3 unchanged because current catalogued-report identities can reveal simulated absences. Use the same frozen formula slots and odds range as lineage. Compare a fourfold rank tilt based on mean report selectivity against the known true candidate's best possible slot in that matched report group. The estimator assumes that formula-peer width in the public indexes is proportional to effective reporting breadth. It misses unindexed and unresolved structures, and DOI text does not prove isolation.

**Before scoring.** I expect an optimistic ceiling below .02 on the W1 class mix (P=.75) and a fixed actual delta no larger than +.003 on each panel (P=.65). A true observation about specific isolation would require comparison across independent specimen groups. If the broad coverage headroom misses threshold and no held benefit appears, close report breadth as a standalone fix. This is the strongest simple alternate interpretation of the negative DOI count result under the existing tables.

Expected 10–45 scoped CPU-s and .8–1.6 GB anon, analytic minimum about 6 s for the signed source projection and exact-key shelf joins, two CPUs through cpujob at priority 2 and 2.5 GiB cap. No fits or GPU.

### 2026-11-28 · Read

W1 C1/C2 has 258 reached truths attached to a valid DOI and 117 linked to at least one report shared with a same-formula peer. Candidate-level selectivity differs in 99 matched groups and changes seven truth ranks. It moves W1 −.00042 [−.00112,+.00016], H1 .00000 and NP500 −.00686 [−.01157,−.00303]. The W1 oracle gives +.01278 [+.00636,+.02068], H1 +.00649 [.00000,+.02027] and NP500 +.03021 [+.01870,+.04210]. All W1 credit comes from C1/C2. The point-capacity prediction succeeds, while uncertainty overlaps .02. The frozen rule fails materially on NP500 and does little within W1. Park it pending metadata distinguishing a cited sample from a co-reported isomer.

Failure locus: inputs. Peer counts describe indexed compounds sharing a DOI and formula. The available fields cannot establish which compounds occurred in independent samples, which were confirmed by standards, or how many isomers went unindexed. Different registries also omit different portions of a report.

CPU job 29890 took 6.66 scoped CPU-s and 1.64 GB anon. No fit, new exposures or GPU.

[Code](../../data/tmp/ideate_prior_20261128/report_width.py) · [Signed reduction](../../data/tmp/ideate_prior_20261128/report-width.json)
