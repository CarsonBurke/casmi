---
date: 2026-12-11
line: discovery
arm: canonical-grade
status: running
result: unknown
topics: writer, neural-ranker, metric-key, eval-protocol, shortcut-leakage
code: scripts/discovery/canonical_grade.py
scratch: data/tmp/discovery_canonical_20261211
---

## 2026-12-11: canonical-grade (discovery)

### Before receiving the triple

[37753](2026-12-11_discovery_density-grade.md) and [37804](2026-12-11_discovery_uniform-grade.md) found a severe role dependence of Writer V5 teacher-forced scores, reduced by one common traversal. That recovered a loss on held acquisition libraries but added −.00020 [−.00338,+.00355] to Direct on the 839 refit roster. [Training](../../src/casmi/aligned/wdata.py) picks the first canonical spelling when available with probability .5 and otherwise samples among all available spellings, including that first one. The common traversal in 37804 used a different atom order. [Earlier canonical PMI work](2026-11-26_codex-writer-pmi_discriminative-margin.md) used different populations and scoring contracts. Records search found no directly matched canonical-grade study.

**Primary.** On the same 839 exposed development owners, leave one acquisition library out and purge held families from training after excluding V5 contacts and their relatives. Compare Direct plus canonical formula-only P and native conditional lift N−P against Direct, retaining the full 34,615 slots across all 845 owners. Apply the identical within-query transformations for both sums and per-token scores as 37753. Use expected RR@25, weighted .85 members and .15 masked. Bind the 36169 Direct fits, reconstruct archived scores and both published full orders. Keep ordinary cross-fitting and all 845 secondary. Bootstrap the frozen grades with 8,192 common merged-family draws and give simultaneous exact intervals across registered contrasts. No private or new question, feature selection, retraining of the writer, policy changes or recommendation to ship.

**Matched counterfactuals.** In one signed triple, require common formula and support, lengths including EOS excluding BOS, original and uniform support/length agreement with 37801 on common slots, unchanged-triplet exact 37744 reuses and identical scores for every identical spelling. Report rebatched control drift and paired effects within this triple only. Keep unsupported rows in all fits with missing indicator and neutral new evidence. Standalone misses or unsupported answers pay zero. All evidence is built before loading the outcomes. No drawing-change flag enters the reader. Compare canonical joint vs original and uniform joint, plus Direct with P, F (spectrum without donors), N or N−P individually. Report raw and per-token standalone ranking, native N vs uniform N, P and F. Include first/paid changes, NP, Enveda, writer-only, same-route and origin credit. Count changed and unchanged supported answers relative to both original and uniform. These conditional cells are descriptive.

**Two-drawing probability ratio.** On common support take the log of the equally weighted mean probabilities across canonical and uniform for N, and separately for P. Subtract the two logs at each slot. Use float64 logaddexp with the same half weight even for identical drawings. Compare this ratio to single-drawing N−P standalone and as incremental Direct evidence, holding the number of new features fixed. Include a matched raw prior-plus-lift control. These mixture comparisons use whole-sequence sums for both sides because the events can have different lengths. No assumption that these two draws integrate over every representation of a key.

**Prediction.** I expect native canonical RR to exceed uniform on both members and masked by at least .10, reduce the gap between original and uniform on masked, and still trail Direct on members by >.15. On held libraries I predict the joint fit within .005 of Direct with a paired interval spanning zero, and the pooled log ratio less effective than native N standalone. I expect the pooled ratio to change held-library exact by less than .003 either way relative to the single canonical ratio. A consistent improvement over both controls in both the standalone and incremental contrasts would support integrating over more drawings.

**Cost.** [37804](2026-12-11_discovery_uniform-grade.md) took 8.16 CPU-s and .908 GiB RSS for 260 fits. Here 21 augmented prices across 26 partitions cost an estimated 14–30 CPU-s (<.009 CPU-h), projected 1.4 GiB process RSS and .95 GiB anonymous. Floor ~10 CPU-s and .85 GiB for imports, signed inputs, projections, fits and paired draws. One cpujob after explicit GO, 4G/2 CPUs/64s. Small synthetic fixtures 2G/1 CPU/28s, floor .55 CPU-s/.24 GiB imports, expected 1–5 CPU-s/.55 GiB. Zero GPU for judging. Persist one aggregate and fitted parameters under the registered scratch only.

### 2026-12-11 · Before scoring

[Judge](../../scripts/discovery/canonical_grade.py) SHA256 `4c70a44574bccc2ef1188e9206b108f05f332c10d4314d5f7cc47de50c178908`. CPU job 37812 passed [15 synthetic checks](../../tests/test_discovery_canonical_grade.py), .634 CPU-s, .253 GiB peak process RSS. The checks include all five equality partitions of the three spellings, transitivity, non-matching replays, counting supported targets independently of changed rivals, exact reductions to prior fits, a literal probability ratio over two sequences below ordinary exp range, missing rows and a crossing family. Fit 21 matched augmentations and compare 75 prespecified contrasts per roster. P, F and N refer to the same native producer inputs as 37801. The separate 37744 repaired analog arm has no uniform or canonical counterpart in this study. No grades have been read.
