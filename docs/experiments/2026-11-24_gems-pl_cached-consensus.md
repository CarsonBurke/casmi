---
date: 2026-11-24
line: gems-pl
arm: cached-consensus
status: completed
result: "Cached NP500 unanimity gives 70 correct, 7 wrong and 29/500 truth-masked accepts."
topics: data-sources, np-chemistry, eval-protocol, formula-adduct, prior-shift
---

## 2026-11-24 · Cached NP500 consensus preflight

The registered GeMS mass index yields 956.2M scan/structure/adduct hypotheses at 10 ppm and 8.5% singletons across its three assumed adducts. These counts describe the guarded NP pool and impose no bound on the true in-window prevalence. The historical writer feasibility read reached .98 conditional closed NP precision with .008 false acceptance after removing truth, yet only .69 estimated precision at 10% prevalence. The newer IsoFormer k128 headline is 98/103 (.951) on closed truth-formula bags and excludes singletons and absent truths. IsoFormer 1B and Omni kinetics share a frozen scoring backbone. Their agreement must be judged empirically. [GeMS index](2026-11-24_simdata_gems-precursor-index.md) · [Earlier open-set feasibility](2026-11-17_legacy_unlabelled-spectra-as-supervision-for-the-writer-feasibility.md)

**Prediction before the CPU read.** On the matched cached NP500 roster, unanimous distinct-metric-key top-1 across raw Omni likelihood, genuinely scored IsoFormer k128 rows, and writer-lossless PMI should achieve closed precision above .90 by abstaining on most bags. We expect at least some apparently accepted open shadows even after a PMI floor and minimum standardized margin. This diagnostic removes the exact truth at readout without rebuilding the IsoFormer context. The cached head still sees the original truth-formula and bag context, so these open shadows do not validate production. Report all twelve registered thresholds, the corresponding point precision at in-window shares .05/.10/.25/1, simultaneous one-sided bounds per fixed rule, and the minimum prevalence required for a .95 lower bound. No rule in this screen is an authorized release threshold.

**Compute.** Read four registered projections over 303,162 rows, exact join on physical IDs, reduce aliases and inspect the per-key scores twice. One scope, two CPUs, peak anon .7 GiB/minimum .18 GiB, cap 2.5 GiB. Expected 3 CPU-s, analytic minimum .5 CPU-s for one source read, exact join and bounded summaries. Zero GPU. Check the focused reliability fixture in a single capped CPU job, predicted 4 CPU-s, minimum 1 CPU-s, .5 GiB anon/minimum .2 GiB.

`24886` stopped before scoring at the physical-roster check. The archived kin2 table also contains 511,922 generated rows. All 303,162 DB keys have a corresponding kin2 row, and the IsoFormer and writer tables match exactly. Filter kin2 by the signed DB roster before enforcing one-to-one equality. Re-run the same diagnostic and the focused fixture under the same forecasts.

### 2026-11-24 · measured read

`24887` scored the retrospective consensus from the signed cache. Unanimity with PMI ≥0 gives 70 correct and seven wrong selections on 500 closed queries (.909 accepted precision), and accepts 29/500 truth-masked queries. PMI ≥10 with unanimity gives 41 correct and zero wrong closed picks but accepts nine truth-masked queries. Its point precision at 10% hypothetical in-window prevalence is .336. Across the 12 rules, the best point precision at that prevalence is .368, and the largest fixed-rule simultaneous lower bound is .150. No rule clears .95. The false-admission screen runs before context recomputation and calibration on domain-matched rows, so it provides neither a numerical GeMS precision estimate nor a production policy. Two fixture tests passed. CPU job peak anon 0.28 GiB. [Cache and per-rule counts](../../data/tmp/gems_pl_20261124/cached-consensus.json)
