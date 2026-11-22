---
date: 2026-11-19
line: legacy
arm: issued-list-ranking-budget-and-reader
status: legacy
result: unknown
parent: 2026-11-19: ms-pred multi-CE spectrum weighting on F's np-ex read (CPU, 1 s; null)
moved_from: ABLATIONS.md line 12336 at b2b89c7b
---
### Issued-list ranking budget and reader (2026-11-19, rerank)

C3 in these rerank studies denotes the evaluation class with catalogue truth rows deliberately
withheld. The [unmasked catalogue audit](#static-c3-versus-indexed-catalogue-membership) records what
the index contains before the evaluation mask. The archived C3 ranking and loss slices use the
original evaluation labels.

Allocation prediction (before the CPU read). C2 should carry the largest native-judge share, most loss should be within the truth's formula, and catalogue and generated blockers should both contribute. Rank 26–500 mass will depend more on removing several blockers jointly than on correcting rank 1. The hidden .13/.07 budget is an estimate from submission probes and is separate from the archived offline loss. Read plain W1, weight-2 incumbent and the shipped top 25 separately, one slot per competition key. Compute 0 GPU-s, about .005 CPU-h (analytic floor .002 CPU-h for one projected list decode, selected fingerprint gathers and three grouped rankings), peak process RSS .65 GiB (working-set floor about .19 GiB including runtime, one projected row group, blocked-pair rows and fingerprint batches). Use the native judge plus each unweighted source/class cell and published .510 keys.

Allocation rerun prediction. The first pass took 6.85 process CPU-s, 1.62 GiB RSS (1.04 GiB scope anon) and about 92 s wall. Keeping multiple full candidate tables and sorting across all rows exceeded the RSS prediction. The revised pass processes one slim order at a time, reads spellings only for selected non-DB SIDs, and gathers mmap fingerprints in SID order to reduce random reads. It should reproduce all loss totals, bound restoration with the exact within-formula slot oracle, and match each archive query. Estimate .004 CPU-h (minimum .002 CPU-h to project and count all lists), 0 GPU-s, .75 GiB peak RSS (minimum .20 GiB for one compact order, rank and key checks and interpreter). File RSS includes selected mapped pages.

Reader prediction (before fitting). The largest addressable strata are listed C2 and C3, particularly against lower-similarity rivals. A listwise conditional logit can separate a candidate's spectral margin from provenance and prevalence offsets. The primary read is the four-source spectral-slope arm (library provenance, NP DB, PubChem, generated-only), evaluated standalone on W1's existing formula slots, without W1 candidate scores and with one plain-W1 drawing per key. Compare matched spectral-only, catalogue-only, additive, and frozen c2 and f0 arms. Five formula folds and three leave-source-plus-source-formula-out refits test transport. Fit on each training query's labelled formula group. Apply the reader to all formula groups at inference, with no class, true formula or truth rank feature. The candidate features are cached c2 canonical, c2 PMI and prior, f0 full-bag mean per view, frozen legacy forward and inverse, archived library similarities, catalogue flags and PubChem counts. This is a score-level reader. The slope contrast does not isolate physical spectral resolution and the library inputs retain the served mirror policy.

Expected native-judge improvement over W1 +.005 to +.020, mostly pub C2 and NP C3. Predict +.005 for distinct provenance slopes over the additive control, with a smaller or possibly negative leave-source-out effect. Decide on replacement only at >= +.015 native-judge gain with paired formula-cluster 95% lower bound above zero and no np/pub C2 point loss greater than .01. Demand positive NP C3 source-held-out gain for a claim of transport in that cell. Publish gross gain and displacement on all queries and by original W1 rank tier. Loss comparisons condition on the fitted fold models and fixed panel weights.

Compute forecast about .015 CPU-h, 0 GPU-s, peak RSS 1.05 GiB. Minimum about .006 CPU-h at one BLAS thread for projected joins, feature formation, reading roughly 100 GB from dense float32 designs over the prescribed fits, list sorting, and cluster resampling. Minimum RSS about .52 GiB for the ~290 MiB shared design, largest fold design (~115 MiB), group indices, reductions and runtime. At most two Polars threads and one BLAS thread. Record convergence and coverage.

Reader preparation retry. The first input pass stopped before fitting because Polars propagated a null f0 likelihood into the receipt validity Boolean for legitimately unsupported drawings. Treat missing likelihood as nonfinite in that test and keep it missing as evidence. Predictions and fit configuration above apply to the retry.

Optimizer retry. The input pass then cleared the f0 receipt, but float32 objective/gradient evaluation stopped at an L-BFGS line-search failure. Keep the shared feature design in float32 and use float64 for the active fold/objective, with explicit finite input checks. No feature change. Revised estimate .020 CPU-h (analytic minimum .009 CPU-h for the same work with double-precision fold reads), 0 GPU-s, 1.10 GiB peak RSS (working-set minimum .63 GiB with the double-precision active fold).

Leakage correction before a complete fit. The legacy writer table scored only labelled truth-formula rows. The review caught that input's inherited coverage mask and the active scope was stopped. Use release q_cond, scored across candidate formulas without consulting truth, and drop prior/PMI from the old cache. The legacy forward and inverse columns are frozen W1 inputs for the full shortlist, with no truth-formula mask. Process the evidence joins in 250-query batches with parquet range pruning to correct the observed 1.40 GiB RSS on the failed float32 attempt. Predictions and replacement gate stand. Revised estimates with the smaller feature matrix and bounded joins are .014 CPU-h (minimum .007 for narrow scans, active fold reads and resampling), 0 GPU-s, .79 GiB peak RSS (minimum .53 GiB for shared 45-column design, active fold, grouped vectors and runtime).

Follow-up prediction (before fitting). The score-level reader trades NP C2 gain for NP C3 losses, while its measurement-score control ranks C3 better. Test a hierarchical reader. Learn candidate scores conditional on provenance, normalize their mass within each provenance/formula, then assign provenance probability using separately fitted listwise logits on frozen per-source maxima, runner-up gaps, means and agreement across channels. Compare a uniform provenance prior, learned measurement evidence for provenance, evidence plus provenance identity and abundance, and a truth-provenance oracle. The inference reader does not use W1 scores or query labels. The same five formula folds and three source-plus-formula holdouts apply. The source model uses only frozen features, so it never sees predictions from a candidate model trained on its own labels.

Predict at least +.02 native-judge over the previous conditional reader if separable evidence exists at the provenance level, particularly NP C3, with <= .02 loss of its NP C2 gain. The oracle should substantially exceed every learned arm. Keep the original W1 replacement and source-transport criteria. A miss means the source-level summary did not identify a reliable latent provenance; it leaves untested the underlying channels' physical resolution and richer cross-candidate learning. Estimate .010 CPU-h (analytic minimum .005 for two source-level logits and one within-origin fit per split, narrow joins, and cluster resampling), 0 GPU-s, peak RSS .68 GiB (minimum .33 GiB for bounded feature generation, candidate designs and grouped arrays).

Winner ledger replay prediction. Export the existing rank-1 blocker identity and its provenance, formula comparison and fingerprint band next to each per-query allocation. It should preserve all earlier allocation values and permit direct stratification of rescues by the original winner on the same formulas. No new fitting. Estimate .002 CPU-h (minimum .001 for cached narrow scans and mmap gathers), 0 GPU-s, .95 GiB peak RSS (working-set minimum .20 GiB plus file RSS for the selected mapped pages).

#### Allocation outcome

Plain W1's issued keys reproduce all 2,750 archived query RRs. The replay also matches every archived weight-2
and shipped-top-25 RR. W1 MRR@25 is .5724 unweighted and .5544 under the fixed native judge. The two W1 loss
tiers count .1924/.0418 unweighted and .2363/.0876 on the judge. These are deficits from putting the already
listed truth first. W1-shortlist absences are tracked separately. The judge weights have no e180 contribution.
The central public-fit sensitivity gives .1723/.0811. It matches historical anchors by construction and the
historical .510 holdout missed by .0755, so it does not identify private composition.

| Query source and class | W1 truths at ranks 2–25 / 26–500 | Native-judge MRR loss | Central public-fit loss |
| --- | ---: | ---: | ---: |
| NP C1 | 4 / 0 | .0064 / .0000 | .0004 / .0000 |
| Public C1 | 38 / 5 | .0156 / .0029 | .0130 / .0015 |
| NP C2 | 30 / 2 | .0023 / .0004 | .0023 / .0009 |
| Public C2 | 243 / 26 | .0884 / .0325 | .0747 / .0186 |
| e180 C2 | 98 / 7 | .0000 / .0000 | .0212 / .0055 |
| NP C3 | 57 / 13 | .0712 / .0248 | .0048 / .0086 |
| Public C3 | 264 / 61 | .0524 / .0269 | .0458 / .0451 |
| e180 C3 | 52 / 1 | .0000 / .0000 | .0101 / .0008 |

C1/C2/C3 account for .0249/.1236/.1753 of native-judge loss. The public-fit sensitivity puts C2 first in
ranks 2–25 and C3 first in the tail. Symmetric credit gives each unique higher key an equal share of the
query's loss. Same-formula keys account for .3096 of .3238 judge loss. Morgan Tanimoto <.5 accounts for
.2009, .5–.7 for .0751 and ≥.7 for .0477. Provenance totals are generated-only .1169, NP DB .0972,
PubChem .0694 and library .0403. Assigning each entire deficit to its W1 winner instead gives NP DB .1297,
PubChem .0806, generated-only .0621 and library .0515. The precedence is library, COCONUT/LOTUS, PubChem,
generated/guided, other. Library is the archived provenance flag. It does not imply an independent, usable
reference. Both allocations describe the ranking. A perfect reorder of the existing formula slots recovers
.2333/.0799 for a .3132 maximum on these keys. Removing only rank 1 recovers .0633/.0001. Of the weight-2
incumbent's .2179/.0758, the formula oracle can recover .2148/.0682. The shipped archive measures
.2323 of loss within its top 25, including emitted answers. Its archive ends at rank 25.

Replayed allocation used 6.82 process CPU-s, 0 GPU-s, .931 GiB peak RSS and .450 GiB peak scope anon. The
first replay after slim projection used 4.59 CPU-s and .941 GiB RSS (.558 GiB scope anon). The resident-file
component explains the gap above its .75 GiB RSS forecast. SID-sorted reads improved locality and removing
simultaneous full orders reduced anon memory. [Allocation](data/tmp/rerank_20261119/allocation.csv) ·
[Blocker attribution](data/tmp/rerank_20261119/rivals.csv) ·
[Queries and exact winners](data/tmp/rerank_20261119/allocation_queries.parquet) ·
[Resource receipt](data/tmp/rerank_20261119/allocation_usage.json)

#### Standalone readers on W1 slots

Each model orders the 1,315,060 unique keys in 44,778 candidate formula groups on all 2,750 frozen lists.
A key uses its earliest plain-W1 drawing. W1 supplies the formula slots and the candidate set. Learned
order within each group uses only the declared model inputs. Expected RR averages exact occupied slots
when within-formula scores tie, including zero credit beyond rank 25. Formula-cluster 95% intervals below
resample held-out formulas with fixed fitted models and panel weights. The new heads are cross-fitted.
Upstream checkpoints, W1 filtering, archived mirror rules, and curated catalogue provenance are inherited.
No hidden labels or leaderboard feedback entered head fitting or model selection.

| Arm | All-query unweighted delta from W1 | Native-judge delta from W1 | Central public-fit delta |
| --- | ---: | ---: | ---: |
| Frozen release c2 | −.0939 | −.1576 | −.1405 |
| Frozen f0 | −.2983 | −.3167 | −.3089 |
| Formula-fold measurement scores | −.0202 | −.0834 [−.1302, −.0342] | −.0745 |
| Formula-fold additive | +.0107 | −.0199 [−.0509, +.0121] | −.0070 |
| Formula-fold provenance slopes | +.0188 | −.0159 [−.0480, +.0173] | −.0018 |
| Source-and-formula held-out measurement scores | −.0210 | −.0753 [−.1185, −.0294] | −.0756 |
| Source-and-formula held-out provenance slopes | −.1769 | −.1358 [−.1754, −.0993] | −.1371 |
| Formula-fold hierarchical evidence + provenance | −.0013 | −.0193 [−.0532, +.0178] | −.0184 |
| Source-and-formula held-out hierarchical evidence only | −.0187 | −.0404 [−.0756, −.0036] | −.0407 |
| Source-and-formula held-out hierarchical evidence + provenance | −.1507 | −.0515 [−.0885, −.0134] | −.0999 |
| Formula-fold hierarchical truth-provenance oracle | +.1200 | +.1441 [+.1001, +.1905] | +.0867 |

The provenance-slope arm is +.0082 [+.0043, +.0121] over the additive model unweighted and +.0040
[−.0103, +.0155] on the judge. It trades classes. The unweighted NP C2 gain is +.134 with or without
training on other NP formulas, while NP C3 is −.118 (−.150 with all NP held out). In pub the corresponding
formula-fold changes are +.059 and −.010. Holding out pub and its formulas changes them to −.078 and −.004.
Removing explicit catalogue priors and slopes gives held-source +.129 NP C3 and +.154 pub C3, alongside
−.066 NP C2 and −.128 pub C2. These measurement-score arms include score availability, including archived
library matches.

The best learned arm gains .0385 net on W1 ranks 2–25 and .0079 at ranks 26–500 but loses .0623 on W1
rank-1 truths, in units of the entire native judge. Of the .0464 rescued net below first, .0352 comes from
queries whose original winner has Tanimoto <.5, .0081 from .5–.7, and .0030 from ≥.7. Total gross and
displacement are .0648/.0807. Adding catalogue features to measurement scores supplies .0635 native-judge
gain before provenance slopes, but the model's probabilities do not transport reliably between sources.

The hierarchical evidence + provenance arm slightly worsens the formula-fold judge result. It improves the
source-held-out judge by .0844 over the original conditional reader, with a residual deficit of .0515 to W1.
When given the truth's provenance, the same within-source scorer gains .1441 on the judge, or .1527
with sources and their formulas held out. NP C3 alone is +.407 on the judge's within-cell weights, pub C3
+.155. This contrast isolates the cost of comparing provenances under this factorization, with the true
provenance supplied by an oracle. It does not guarantee a recoverable .144. The pooled and source-held-out
fits give no promoted reader. Keep W1 as the fixed-list reference and .510 as the submission incumbent.
The measurements favor acquiring evidence that distinguishes competitors across provenance, with special
attention to wider structural bands. A new physical spectral representation was outside these tests.

The corrected score-level fit used 59.99 process CPU-s, .711 GiB RSS and .611 GiB scope anon. The hierarchical
fit used 14.11 CPU-s, .581 GiB RSS and .426 GiB scope anon. Both used zero GPU-s. The first two preparation
attempts did not produce fitted results. The float32 attempt used 8.14 CPU-s and 1.40 GiB process RSS before
the narrowed, batched joins and corrected fit. All completed optimizer calls converged.

Reproduce with the project Python, `PYTHONPATH=src`, `POLARS_MAX_THREADS=2`, `OPENBLAS_NUM_THREADS=1`,
and `systemd-run --user --scope`. Run `-m scripts.rerank.allocate`, then `-m scripts.rerank.reader`,
then `-m scripts.rerank.hierarchical`, each with `data/tmp/rerank_20261119`.
[Score-level read and outcomes](data/tmp/rerank_20261119/reader.csv) ·
[Score-level per-query results](data/tmp/rerank_20261119/reader_queries.parquet) ·
[Score-level coefficients and usage](data/tmp/rerank_20261119/reader_usage.json) ·
[Hierarchical read and outcomes](data/tmp/rerank_20261119/hierarchical.csv) ·
[Hierarchical per-query results](data/tmp/rerank_20261119/hierarchical_queries.parquet) ·
[Hierarchical coefficients and usage](data/tmp/rerank_20261119/hierarchical_usage.json) ·
[Exact inputs](data/tmp/rerank_20261119/inputs.sha256)

