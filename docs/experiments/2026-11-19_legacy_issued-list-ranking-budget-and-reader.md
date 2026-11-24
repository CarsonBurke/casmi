---
date: 2026-11-19
line: legacy
arm: issued-list-ranking-budget-and-reader
status: legacy
result: no reader beats W1: best formula-fold provenance slopes judge -.0159, source-held-out far worse; truth-provenance oracle +.1441; source-bar needs provenance AUC .85-.90, best measured detector .714
topics: ranker-gbdt, catalogue-prior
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

#### Source-accuracy requirement and listed-blocker placebo follow-up

Prediction before the CPU source-bar run. With the frozen within-provenance scorer held out by source and formula,
candidate-provenance AUC around .8–.9 should be necessary to beat W1. AUC alone will leave the result sensitive to
between-provenance logit scale. Use shared deterministic Sobol draws of independent Gumbel logits with a known
truth shift, logit(AUC), so every truth-versus-other-source comparison has the stated marginal AUC. Report actual
implied top-source accuracy on lists with several origins. Preserve W1 formula slots and use the same within-origin
scores in every scenario. Compare the fixed native judge, class/source cells, and Astra's central fit and sharp
bounds under all 24 public responses with fourfold and eightfold caps. These are modeled source errors, with no
correlation to particular chemistry or acquisition failures. The assay is a sensitivity curve and cannot set a
universal AUC threshold. Estimate .010 CPU-h (analytic minimum .004 for joins, archived score replay, grouped
rank counts and moment-constrained optimizations), 0 GPU-s, .62 GiB peak RSS (minimum .36 GiB for bounded joins,
grouped vectors and loaded runtime). The placebo prediction remains that far W1 blockers will retain some advantage
on matched donor spectra, most strongly for structure-only terms, with a weaker or mixed result for f0.

Prediction before the CPU provenance probe. The AUC bar is about .85–.90 on the judge and .90–.95 under the central
public-fit sensitivity. DreaMS and acquisition metadata should improve formula-fold source discrimination relative
to counts alone. Cross-source performance should be lower and is unlikely to clear the native MRR gate. Compare
five ridge conditional-logit heads on the same listed-formula provenance options. Inputs are counts/provenance,
plus acquisition metadata, plus cached bag-mean DreaMS, frozen score-shape evidence, and the combination. Query
features interact with provenance so they do not cancel in the listwise source logit. No library name or evaluation
pool/class label is a feature. Fit only with the frozen formula splits and source-with-shared-formula purge. Compare
AUC, top-source accuracy, log loss and actual fixed-slot RR, including missing truths. No equal-AUC comparison
guarantees equal RR. Primary evidence for continuation is positive transferred native MRR with the W1 gate.
Estimate .012 CPU-h (analytic minimum .004 for cached bag reads, bounded joins and linear fits), 0 GPU-s, .65 GiB
peak RSS (minimum .35 GiB for candidate design, projected embeddings, selected mmap pages and runtime).

Listed-blocker preparation prediction. Use the exact W1 key order and every key above a truth within ranks 2–500.
Assign equal blocker credit within a query, hold the acquisition layout fixed, and reuse Astra's coherent-bag
matcher with exclusion of both identities and acquisition mirror groups. Keep exact same-adduct/mode controls
separate from neutral-mass fallback controls. Expect limited full-layout coverage, especially on NP C3, and high
reuse of donor bags between edges in one query. The CPU ledger should match the .32385 native W1 debit before
support filtering, use about .008 CPU-h (minimum .004 to project the list, catalogue and request ledgers), 0 GPU-s,
and .95 GiB peak RSS (minimum .49 GiB for the catalogue, slim candidate tables and resident fingerprint pages).

Before the placebo library read. Catalogue any same-formula donor covers .23348 of the W1 judge debit; at least
one exact coherent bag covers .18545 and eight exact cover .12221. On far same-formula rivals the figures are
.13919/.10898/.07160 out of .18667 for any/exact/full-eight. Candidate library matching uses the original W1 pool
reference mapping and archived global exclusions. Apply existing registered acquisition-copy groups and the
known processed-copy exclusions to the replay. Predict far-rival positive native library margins to be sparse
across all blockers, and more of those margins than f0 to weaken under donor spectra. Compute .008 CPU-h
(minimum .003 to read endpoint mappings, build the selected pairs and evaluate entropy summaries), 0 GPU-s,
1.20 GiB peak RSS (minimum .56 GiB for reference metadata, projected reads and bounded pair arrays).

Library preparation retry. The shared mirror API returns a store-wide Boolean mask. The first pass mistook it
for row indices and stopped before entropy scoring. Index the copy group of usable endpoint references once and
query it for the selected bag groups, avoiding a store-wide scan per bag. Same forecast and scored rows.

Before the CPU placebo report. Read native minus donor margins after averaging multiple bags of a donor identity,
then weighting each donor equally. Primary tiers are one or more exact acquisitions and eight exact; any-adduct
fallback and strict acquisition-metadata equality are sensitivities. Catalogue terms are invariant by construction
and are reported as signed feature margins, without equating them to W1 tree attributions. For each spectral
feature report unsupported credit, positive native credit, and signs of the donor mean and real-minus-donor
remainder. Estimate .002 CPU-h (analytic minimum .001 for the bounded joins and group reductions), 0 GPU-s, .58 GiB
RSS (minimum .30 GiB), applicable both to the library-only report and to the repeat with complete f0 output.

Before shared f0 CPU preparation. Reuse Astra's ledger-parameterized stage and its corrected native
graph-to-fragment row receipt. There are 146,070 unique requested graph/scan pairs (145,242 new as of the ledger),
9,858 graph SIDs and 12,229 donor scans. Six archived controls check numerical matching. Estimate .010 CPU-h
(analytic minimum .003 for row selection, deduplicated observed-spectrum features and chunk planning), no
GPU work, 2.0 GiB peak RSS (minimum .55 GiB for imported runtime, projected indices, and donor peak arrays).
The full probe uses no new structures or fragment derivations.

Fragment recovery prediction. The shared CPU prep found 578 distinct donor-endpoint SIDs without a fragment
row in the frozen mappings, on 627 edges of .03492 judge debit (.03225 NP C3). These acquired native likelihoods
through archival reuse. A cache-only analysis would disproportionately drop the target cell. Materialize just
the missing exact graph drawings into the existing versioned molstore and price all affected new views; add
12 native archive controls forced through the same computation to verify compatibility. Estimated .010 CPU-h
(minimum .002 for the selected stored graph reads, fragment/record generation for unique misses and output),
0 GPU-s, .95 GiB peak RSS (minimum .35 GiB; 4 workers, no duplicated full store). No new per-structure cache.

Source-bar replay prediction. Review found deterministic Sobol points can coincide between origins, affecting
simulated ties at AUC .5, especially singleton origins. Count ties explicitly across all origin slots using the
same draws and leave the original design unchanged. Expect only a small change to the null grid and none to the
break-even grid. Revised estimate .006 CPU-h (minimum .004), 0 GPU-s, .62 GiB peak RSS (minimum .36).

Second shared f0 CPU preparation uses the recovered rows and 12 extra native comparisons. Reuse the original
preparation forecast. The CPU replay is expected to bind every requested graph without any new derivation.

Before the frozen f0 GPU read. Astra's k-bucket prepare binds 145,260 reads including 18 archival controls,
9,839 graphs and 12,195 acquisition inputs (54 already encoded). Physical view reads by bucket are 81,150,
47,160, 14,694 and 2,256. Astra's 34 microsecond per-view static floor gives 5.0 GPU-s of decoder
work. Include graph and scan encoding and the known fixed costs in the lease. Expect 45–130 GPU-s on the
registered compiler cache, with a 245 s limit allowing the prior 144 s cold capture instead of 16 s warm
capture plus warmup/I/O variance. CPU estimate .025 CPU-h (minimum .008 for fragments, input packing,
control writes, and GPU dispatch), peak process RSS 4.6 GiB (minimum .85 GiB for active batches, mmap pages
and CUDA host runtime), device peak 1.7 GiB (minimum 1.2 GiB for the loaded model and active fixed shape).
Native-vs-control agreement requires <.010 maximum and <.001 median abs LL difference, separately for recovered
fragment records. No model or score parameter selection on the results. The lead received the allocation,
prediction and price before submission.

Source bar outcome. The source-held-out candidate scorer replays the archived oracle on all 2,750 bags.
There are 2,218 listed truths and 2,214 have several provenances in their formula group. At scale 2,
native-judge gains for pairwise AUC .80/.85/.90 are −.0365/+.0034/+.0464. Central public-fit gains are
−.0638/−.0315/+.0031. AUC .85 implies 67.6% correct top provenance on multisource native-judge lists.
Across the four scales, the first positive grid point is .85–.90 on the judge and .90–.95 under the
central scenario. Fourfold query weighting under the 24 public moments and assumed class masses still
permits a scale-2 gain between −.065 and +.142 at AUC .95. Eightfold sensitivity is wider. There is
no graph-independent threshold guaranteeing a gain. The 512 deterministic draws share ties over their
occupied rank slots. Ordered likelihoods within provenance are held fixed. [Grid by class and source](data/tmp/rerank_20261119/source_bar.csv) ·
[Public response sensitivity bounds](data/tmp/rerank_20261119/source_bar_public_bounds.csv) ·
[Resource receipt](data/tmp/rerank_20261119/source_bar_usage.json)

Source probe outcome. The measured target is the provenance of the truth's represented drawing, conditional on
the truth appearing on the list. AUC is averaged over a query's truth-origin versus alternative-origin pairs
on multisource lists. MRR uses all queries. Within the existing provenance ranker the same controls apply.

| Input to provenance head | Native AUC, formula held out | Native AUC, source and formula held out | Top origin, source and formula held out | Judge delta, source and formula held out |
| --- | ---: | ---: | ---: | ---: |
| Provenance and candidate counts | .650 | .362 | .062 | −.277 |
| Acquisition metadata | .722 | .449 | .126 | −.215 |
| DreaMS bag mean | .699 | .528 | .286 | −.175 |
| Frozen score summaries including library similarities | .802 | .714 | .506 | −.051 |
| All inputs | .823 | .698 | .456 | −.067 |

The combined formula-fold judge gain is −.0137 [−.0459, +.0198]. The source-and-formula held-out score-summary
interval is [−.0885, −.0134]. The frozen score summaries add evidence to the provenance-and-count baseline.
Metadata and DreaMS do better than counts on the transferred quality measures, with negative transferred
MRR nonetheless. No classifier clears the gate for a new reader. Formula folds hold out exact formulas for
the new head. The cached upstream encoders and W1 retrieval masks inherit their archive exposure. Measured
CPU cost 23.80 s, peak RSS .658 GiB, scope anon .473 GiB, 0 GPU-s.
[Source discrimination](data/tmp/rerank_20261119/source_probe_quality.csv) ·
[Fixed-slot paired read](data/tmp/rerank_20261119/source_probe_rr.csv) ·
[Fit and usage receipt](data/tmp/rerank_20261119/source_probe_usage.json)

Source-probe replay prediction. Keep exactly the fitted recipe and add per-query outcomes and bounds for each
real detector under the same 24 public moment constraints. The additional read should reproduce all native
outcomes and still admit negative mixtures for every detector. The metadata alignment assertion now explicitly
verifies selected corpus spectrum IDs. Estimate .009 CPU-h (minimum .005 for existing inputs/linear fits and
40 constrained solves), 0 GPU-s, .70 GiB process peak RSS (minimum .36 GiB).

The source probe replay reproduced the native view and added exact per-query public reweighting. A fourfold
cap gives [−.1963, +.0068] for the transferred score-summary detector, [−.2261, −.0084] for the transferred
combined detector and [−.1105, +.0995] for the formula-fold combined detector. Every measured detector
has a compatible negative mixture. The replay used 20.36 CPU-s and .713 GiB of process RSS (.513 GiB scope anon).
The tie-corrected source-bar replay used 14.63 CPU-s and .676 GiB of process RSS (.473 GiB scope anon).
[Detector query ledger](data/tmp/rerank_20261119/source_probe_queries.parquet) ·
[Detector public-mixture bounds](data/tmp/rerank_20261119/source_probe_public_bounds.csv)

CPU placebo observations ahead of the f0 result. The 12,870 listed blockers reproduce .3238476 judge debit.
The same-formula subset is 11,399 edges (.3095911), including 8,295 at Tanimoto <.5 (.1866726). Native
entropy-max and at least one exact donor (with usable references on either side) overlap only .01249 of that
far debit. Here the weighted rival-minus-truth margin is +.3209 on the real spectrum, +.2227 on donors and
+.0982 for real minus donor. Of .00983 positive-native debit, .00974 retains a positive donor mean. This is
feature availability/background advantage on a small reference subset. Candidate references use the original
W1 row mapping and holdout masks. Registering the same copy component between donor and reference removes it,
and the preexisting processed-copy ledger excludes native-query rows. Arbitrary processed donor copies and
inherited training exposure remain possible. Donor matching preserves adduct/mode/precursor in the exact tier.
The strict metadata tier also matches instrument, domain, library and annotated CE (including shared missingness).
Within all same-formula far blockers the fixed popularity proxy is larger for the rival on .07514 of judge
debit and for the truth on .06332. The guided flag favors the rival on .05469 and the truth on .02781.
These signed feature margins do not decompose W1's tree score.

Resource receipts before the GPU result. The listed ledger took 9.21 process CPU-s and 1.15 GiB RSS
(.892 GiB scope anon). Fingerprint file pages contributed to RSS. The library read took 11.78 CPU-s and
1.39 GiB RSS (.821 GiB scope anon); simultaneous store metadata and projected library/pair views make up
the excess over the working-set forecast. The corrected shared f0 prep took 7.98 scoped CPU-s and .754 GiB
scope anon with no unbound graph remaining. Fragment recovery took 22.10 scoped CPU-s with four workers,
.691 GiB scope anon and .438 GiB main-process peak RSS. These stages used zero GPU-s.

Job 21750 showed fresh Inductor lowering in successive buckets despite the shared cache. Bucket starts at
10.7, 69.5 and 128.5 s imply 59 s per completed bucket, replacing the earlier 144 s total cold-capture estimate.
The remaining two cold buckets at the measured pace bring predicted scoring to about 248 s plus flush and
wrap-up. Preserve the already-made work with a 275 s live limit, leaving 27 s for observed I/O/setup variance.
The required graph/view workload and peak-memory predictions are unchanged.

Before the final report retry, the six registered-layout controls passed (median .000615, max .002795).
The twelve native controls on recovered fragment rows are all finite and have median .001035 and max .005231.
The median misses the prespecified .001 tolerance. Do not weaken that gate. The primary f0 read drops any edge
touching a recovered graph, and the complete ledger enters a labelled numerical sensitivity only. In particular,
coverage loss is not random and predominantly affects NP C3. The CPU report now adds formula-cluster intervals
and uses the previous bound of .002 CPU-h (minimum .001), 0 GPU-s, .58 GiB RSS (minimum .30).

The first combined report stopped on a dataframe type mismatch between the Float32 forward outputs and
Float64 library outputs. Promote the cached LL values before subtraction and retain the same report forecast.

#### Listed-blocker placebo result

The confirmed forward read distinguishes the two mechanisms within the covered panel. A positive margin
favors the original W1 blocker. Values are judge-weighted nats per view. The inference held the exact
drawings, f0 EMA step 4737, and original acquisition layout fixed. Matched support is conditional on measured
same-formula donor identities.

| Far same-formula f0 stratum | Covered judge debit | Real margin | Donor mean | Real minus donor |
| --- | ---: | ---: | ---: | ---: |
| At least one exact bag, 227 weighted formulas | .0986 | +.0826 | +.0281 [−.0678, +.1409] | +.0545 [−.1238, +.2389] |
| Eight exact bags | .0653 | +.1609 | +.0669 [−.0661, +.2239] | +.0941 [−.1142, +.2990] |
| Exact plus same library, instrument, domain and annotated CE | .0234 | +.3108 | −.0245 [−.3464, +.7495] | +.3353 [−.5155, +.7558] |
| NP C3, at least one exact bag, 16 weighted formulas | .0172 | −.1425 | +.1210 [−.0542, +.4581] | −.2635 [−.3740, +.0323] |
| Pub C2, at least one exact bag | .0418 | +.2008 | +.0282 [−.0839, +.1935] | +.1726 [−.1262, +.4219] |
| Pub C3, at least one exact bag | .0305 | +.0486 | −.0657 [−.2691, +.0826] | +.1143 [−.1365, +.4199] |

Intervals resample 4,096 formula clusters and condition on donor availability and the selected controls.
The .0986 experiment support represents 53% of the .1867 same-formula far debit. On .0460 of the support debit,
the real spectrum gives the rival a positive f0 margin. Of that subset, 58% [48%, 71%] retain a positive
donor mean and 42% have a positive donor mean at least as large as the real-minus-donor remainder.
The donor term persists for many blockers, but neither the signed means nor the dominance count supports
a general offset-only explanation. Public C2 has a larger real-minus-donor point estimate than its donor
advantage. NP C3 has the opposite pattern. Its measured real spectra move f0 toward the truth relative to
the donor background, with broad uncertainty and constituent support on .0172 out of .0474 of far NP C3 loss.
The eight-bag and strict-metadata panels are smaller chemistry subsets. The donor mean can retain
formula-conditioned chemistry, acquisition and training-exposure effects. The residual is a matched contrast,
not a causal measure of physical resolution.

The full fragment sensitivity raises exact far debit coverage to .1090. The decomposition becomes
+.0790 = +.0481 + .0309. NP C3's residual is −.2634 on .0261 of matched debit. Qualitative conclusions agree.
Ordinary f0 controls pass. The recovered-fragment median was .001035, above the frozen .001 gate, so
recovered rows stay out of the primary read. This is primarily an NP C3 support restriction. The
entropy-max result on its .0125 reference subset remains more consistent with donor-persistent advantage
than the broader f0 result. The study does not attribute the W1 tree's margin to these features, and f0 is a
separate frozen reader. It does not justify another pooled offset classifier on current inputs. The
NP C3 directional contrast and the public C2 residual point to different tests if infrastructure later
supports same-formula controls at adequate coverage. No follow-on LR was fit.

Job 21750 succeeded, scored 145,260 graph/view reads and published its physical score and acquisition files
for Astra to reuse. It used 259.03 scoped CPU-s, 2.313 GiB peak main RSS, 3.404 GiB scope anon and 3.304 GiB
peak device allocation. The loader to score path was 233.9 s and the native scoring program 237.3 s.
The four first-two-batch intervals sum to 195.4 s and include cold lowering/capture. The measured
optimally packed static GPU floor is 5.69 s. Typical steady batch times times batch counts total about
6.9 GPU-s. Model setup and host/loader overhead account for the remaining wall time after removing these
intervals, subject to overlap. Cold per-shape work accounts for most of the forecast gap. All four
static batches and captures coexist in this reader; the 1.7 GiB forecast understated the measured
device peak. There is no per-stage allocator trace identifying how much of that gap is workspace versus
persistent graph allocations. CPU report used 2.51 CPU-s and .339 GiB RSS.

Reproduce from the project worktree with `python -m scripts.rerank.placebo ledger OUT`, `library OUT`,
and `report OUT`, using `OUT=data/tmp/rerank_20261119/listed_placebo`. Between library and report,
Astra's shared `challenge_placebo_score.py prepare-f` and queued `gpu` use the same absolute
`CASMI_PLACEBO_LEDGER_DIR`. If preparation exposes genuinely absent fragment rows, use
`recover-fragments OUT` before repeating preparation. Published acquisition and F score files can be read
without re-extraction. [Matched edges](data/tmp/rerank_20261119/listed_placebo/edges.parquet) ·
[Donor bags](data/tmp/rerank_20261119/listed_placebo/bags.parquet) ·
[Paired margins](data/tmp/rerank_20261119/listed_placebo/paired_margins.parquet) ·
[Feature summary](data/tmp/rerank_20261119/listed_placebo/summary.csv) ·
[Formula-cluster intervals](data/tmp/rerank_20261119/listed_placebo/uncertainty.csv) ·
[Invariant feature controls](data/tmp/rerank_20261119/listed_placebo/structure_controls.csv) ·
[GPU and numerical receipt](data/tmp/rerank_20261119/listed_placebo/scoring/gpu.json) ·
[Report and recovery checks](data/tmp/rerank_20261119/listed_placebo/report_usage.json)

The scorer checksum matched while job 21750 was already reading its first bucket. Astra subsequently
edited the shared script in place for cross-ledger reuse. The recorded checksum is a launch receipt,
and the current worktree version contains later edits. [Preparation and launch receipts](data/tmp/rerank_20261119/listed_placebo/)

#### Exact mix24 transfer and within-provenance placebo join

Prediction before the CPU replay. Score-level provenance evidence is the best source-held-out detector under
the judge, but should remain negative at both fourfold full-pool-absence extremes and compared with the .510
release. Some formula-only fits might improve at an individual witness. Keep the exact fitted outcomes and
all 12 mix24 witnesses with the 24 public anchors, not a new prior fit. Check every historical moment and
weight cap. Estimate .0007 CPU-h (minimum .0002 for loading the compact ledgers and matrix products),
0 GPU-s and .33 GiB peak process RSS (minimum .17 GiB for the runtime, historical panel and query matrices).

Prediction before the placebo join. Astra's placement edges are mostly listed-to-written crossings. Same-origin
insertion edges should carry little judge weight, and overlap with listed W1 comparisons is likely negligible.
On covered same-origin listed far edges, f0 should retain a material but mixed donor component. Treat a listed
q read as supported only when both endpoints have exact drawing/formula/ordered-bag scores. Supplement Astra's
cached donor q with published exact native matches and report the selection, without scoring new pairs. Inspect
one exact bag, full eight, relaxed and strict metadata separately. Estimate .002 CPU-h (minimum .001 for the
projected cached joins and reductions), 0 GPU-s, .63 GiB RSS (minimum .32 GiB for the process and projected
manifest/q ledgers). The origin label and crosswalk are used only in evaluation.

Placebo join retry. Project the published native scores to the same four columns as the insertion cache before
combining them. The first pass stopped because the native projection also retained its original qid. Same
selection and compute forecast.

Review replay prediction. Astra published its recovered-fragment exclusions after the raw donor file.
Apply both published exclusions to the insertion F join only, leave independent q unchanged, and require
Astra's numeric CE flag for its strict metadata tier. Restrict the native c2 read to wanted drawings
before joining the query bags to reduce the first result's .756 GiB RSS. The listed primary result and
overlap counts should reproduce exactly. Same CPU work forecast, .63 GiB peak RSS, 0 GPU-s.

Report units replay. Use whole-panel MRR units for the unweighted credit column in both populations.
Astra's raw debit is a sum of query RRs, so divide by 2,750. This rescales the unweighted totals and
preserves the weighted mean margins and native judge results. Same compute forecast.

**Exact witness replay.** All 12 saved 24-anchor vectors reproduce their historical moments and query caps
(maximum equality residual 1.04e−14). The replay covers 18 frozen reader/control arms on the same 2,749
physical queries. Endpoint reweighting changes evaluation only. The detectors use serving inputs such as
observed-spectrum features and candidate-score strength and competition. Truth class and panel identity are evaluation metadata.

| Frozen arm | Gain vs W1 at .09737 pool absence | Gain vs W1 at .39463 pool absence | Gain vs .510 at low / high |
| --- | ---: | ---: | ---: |
| Source/formula held-out score evidence without explicit provenance/count terms | −.0379 | −.0470 | −.0639 / −.0730 |
| Source/formula held-out score evidence with provenance/count terms | −.0967 | −.1009 | −.1227 / −.1269 |
| Source/formula held-out metadata, DreaMS and score-summary head | −.1049 | −.1219 | −.1309 / −.1479 |
| Formula-fold combined head | +.0004 | −.0226 | −.0256 / −.0486 |
| Source/formula held-out within-provenance scorer given the true provenance | +.1311 | +.0418 | +.1051 / +.0158 |

No learned source head beat .510 on any saved witness. The best learned source-held-out arm is −.0379
on the best fourfold witness and −.0306 on the best eightfold witness vs W1. The formula-fold combined
head sometimes gains against W1. These are actual absence-extremizing weights, from the 24 public responses
and assumed class masses. The score-extremizing bounds were separately reported above. Neither family
identifies the private population. [All witness and arm results](data/tmp/rerank_20261119/exact_mix24.csv)

**Within-provenance join.** Listed far same-formula rivals sharing the truth's five-way candidate provenance
account for .06123 of the judge debit, versus .12545 across different provenances. Exact matched f0 covers
.03038 of the within-provenance debit on 155 positively weighted formulas. Its mean rival-minus-truth
margin is +.1238 nats/view, with +.0904 donor mean [−.0369, +.2115] and +.0334 real-minus-donor
[−.1654, +.3196]. The donor sign persists on 70% [53%, 85%] of positive-native debit and the positive donor
component is at least as large as the residual on 56%. Across listed provenances, covered debit .06818
gives +.0642 = +.0003 + .0639. The within-provenance read leaves a plausible persistent offset, with
wide uncertainty on its magnitude. Donor chemistry and acquisition exposure may still contribute.

There are zero shared ordered (query, truth key, rival key) pairs between the listed blockers and insertion
crossings. Match c2 only on ordered physical acquisition IDs, exact drawing and formula. The two caches
supply 28 complete listed donor-pair bags. The exact within-provenance listed q read carries .00135 of
debit on four positively weighted formulas. Its shape is insufficient to decide the q mechanism. In Astra's
crossings, sharing an insertion channel means both were written, a different grouping from the listed
provenances. Its same-channel far exact f0 and q read covers only .00023 debit on two weighted formulas.
Across insertion channels the exact q margin +2.57 nats/bag decomposes as −6.04 donor mean and +8.60
real-minus-donor on .05562 judge debit. These estimates describe cross-channel insertion. The parallel insertion f0 read respects both of Astra's recovered-fragment
exclusions and covers .05312 debit (+.2196 = +.0954 + .1242 nats/view). The within-listed q question remains
open. The join reuses the frozen score caches.
[Margins by channel, tier and class](data/tmp/rerank_20261119/within_origin_placebo.csv) ·
[Formula-cluster intervals](data/tmp/rerank_20261119/within_origin_placebo_ci.csv) ·
[Coverage before support cuts](data/tmp/rerank_20261119/within_origin_placebo_coverage.csv)

Exact witness replay used .67 CPU-s and .218 GiB peak RSS. Final placebo join used 1.72 CPU-s and .347 GiB
RSS, down from .756 GiB after filtering requested drawings before joining the native q bags. Both use zero
GPU-s. [Replay usage](data/tmp/rerank_20261119/exact_mix24_usage.json) ·
[Join usage](data/tmp/rerank_20261119/within_origin_placebo_usage.json) ·
[Frozen input hashes](data/tmp/rerank_20261119/exact_mix24_placebo_inputs.sha256)
#### Calibrated provenance requirement and diagnostic reliability

Prediction before the simulated posterior run. The earlier curve used several scales of a shifted Gumbel
score. Here the logit is the Gumbel density ratio induced by the controlled signal. For a roster with a
uniform source prior, it is the model's exact Bayesian posterior. Match the same physical query loss and
within-provenance scores, retain deterministic Sobol draws and tie rules, and report each exact mix24
witness. The calibration model is a symmetric simulation, so it is not a claim about calibration of real
source detectors. Expect native break-even near .85–.90 AUC, with worse results for at least one absence
extreme. Estimate .004 CPU-h (minimum .002 for projected cache reads and rank counts), 0 GPU-s and .63 GiB
peak RSS (minimum .36). Plot the saved views with system Matplotlib.

Prediction before the calibration replay. The strongest held-source head should remain below the requirement,
and its probability calibration should vary under public witness reweighting. Add AUC by acquisition source,
multiclass NLL and Brier, and ten-bin top-origin reliability with probability mass and effective sample size.
Keep the archived fitted recipe and verify its frozen RR before exporting calibration. A distinct source
holdout also purges training formulas equal to or one CH2 step from a test-source formula, keeping all other
element counts fixed. This is an explicitly defined homolog sensitivity for the source detector only. Expect
comparable or lower AUC. Do not score its downstream RR as formula-family held out because the within-source
ranker uses the archived exact-formula split. Estimate .011 CPU-h (minimum .005 for cached features and 55
linear head fits), .76 GiB RSS (minimum .37 GiB) and 0 GPU-s. No test-fold recalibration.

**Calibrated requirement.** Add a known location shift to the true source's otherwise independent standard
Gumbel observation. The choose-two AUC is the logistic function of the shift. Under a uniform prior over
available origins, a source's posterior logit is the Gumbel log-density ratio. Given observation z and shift
d, it equals −(exp(d)−1)×exp(−z) up to a constant shared across origins. Combine this posterior with the
frozen within-origin probabilities and score exact occupied slots. The curve is conditional on this
simulated signal and reference prior. It does not calibrate a real source head under a private mix.

| Pairwise AUC | Uniform gain | Native judge gain | 9.7% absent witness gain | 39.5% absent witness gain |
| ---: | ---: | ---: | ---: | ---: |
| .60 | −.1304 | −.0916 | −.0997 | −.1147 |
| .70 | −.0935 | −.0584 | −.0681 | −.0916 |
| .80 | −.0417 | −.0090 | −.0215 | −.0592 |
| .85 | −.0093 | +.0223 | +.0082 | −.0387 |
| .90 | +.0269 | +.0587 | +.0421 | −.0162 |
| .95 | +.0699 | +.1020 | +.0829 | +.0106 |

The first positive tested grid point is .85 on the judge and low-absence witness, .90 for uniform, and .95
at the high-absence witness. The figure's band gives the range across all 12 saved absence-extremizing
witnesses. Frozen reader probabilities, score slots and panel membership are preserved. [Requirement plot](data/tmp/rerank_20261119/calibrated_requirement.png) ·
[Exact grid](data/tmp/rerank_20261119/calibrated_requirement.csv) · [Compute receipt](data/tmp/rerank_20261119/calibrated_requirement_usage.json)

**Held-source AUC and calibration.** The original exact-formula outputs reproduce query RR. A stricter
source-head replay removes exact formulas and one CH2 homolog on either side of a held-out source formula,
preserving all other element counts. This scope guards the provenance head against immediate formula
homologs. The within-origin ranker stays frozen, so the homolog replay reports source discrimination and
reliability only. AUC averages truth-versus-other-provenance pairs within multisource queries. Source
strata below are uniformly weighted within each panel.

| Held-source and homolog-purged inputs | Uniform pooled | e180 (627) | NP (248) | Pub (1339) |
| --- | ---: | ---: | ---: | ---: |
| Counts control | .343 | .136 | .632 | .386 |
| Acquisition metadata | .383 | .136 | .376 | .500 |
| DreaMS bag mean | .452 | .118 | .647 | .572 |
| Frozen score summaries | .676 | .461 | .778 | .758 |
| Combined | .638 | .323 | .689 | .775 |

The strongest judge-weighted homolog-purged head is the score-summary arm at .715 AUC. At the exact
low/high-absence weights it gets .655/.706, below the .85/.95 first-positive simulation grid.
Its confidence, observed top-provenance accuracy, equal-width ten-bin ECE and multiclass NLL by witness
are in the calibration ledger. For the archived exact-formula held-source score-summary head they are
.614/.506/.126/1.047 on the judge, .617/.432/.187/1.357 at 9.7% absent, and .632/.552/.120/1.233
at 39.5% absent. The detector is overconfident under each of these mix weights. These calibration statistics condition on
listed multisource queries. The bins record their weight and the summary records effective sample size. Both readouts use the original softmax with no
test-fold calibration. Truth class and panel identity enter only the splits and diagnostics.

A new verifier needs stronger evidence that a candidate from one provenance explains the measured
spectrum better than its competitors, with discrimination and reliability that transfer across independent
acquisition sources and homologs. The measured score summaries have the strongest transfer here, and the
observed AUC gaps at the two absence witnesses are about .20 and .24 against the first-positive grid.
AUC thresholds depend on the assumed error law and confidence. Actual fixed-list MRR under the same
witnesses remains the deciding metric. The existing evidence does not clear that gate.
[Calibration by reader, source and witness](data/tmp/rerank_20261119/source_calibration.csv) ·
[Calibration bins](data/tmp/rerank_20261119/source_calibration_bins.csv) ·
[Fit and compute receipt](data/tmp/rerank_20261119/source_calibration_usage.json)

The simulation takes 512 deterministic draws over 2,750 query bags. It used 7.92 process CPU-s, .672 GiB
RSS and .453 GiB scope anon. The .63 GiB RSS estimate understated the file-backed working set. The
calibration replay used 19.45 process CPU-s and .744 GiB RSS (.544 GiB scope anon). Both stages reused
existing score or embedding caches and used zero GPU-s.
#### Static C3 versus indexed catalogue membership

Prediction before the CPU audit. Much of the oracle's gain on listed static C3 should come from truths
currently catalogued. The fraction on the complete C3 panel may be lower, including a large absent-cell
zero-gain component. Use the current registered full isomer store with no W1 masks or formula restriction.
Read certified metric-key-positive anchor mappings, then verify same-skeleton survivors across all
catalogue formulas by the existing exact competition-key cache route. Preserve unresolved results if a
certificate or key is missing. Do not equate either store membership or static evaluation class with
an actual existing W1 slot. Estimate .007 CPU-h (minimum .002 for the catalogue certificate scan and
projected score joins), 0 GPU-s, .95 GiB RSS (minimum .35 GiB plus file-backed pages). No inference or fits.

Audit replay prediction. Verify the full-store scan itself has no uncertified rows, check Astra's 382 edge
labels on their exact query and truth key, and add same/across-provenance placebo summaries with the same
membership distinction. Expect the same rank results. Budget .004 CPU-h (minimum .002), 0 GPU-s peak process
RSS 1.28 GiB (minimum .35 GiB plus the .68 GiB mapped certificate array).

**Audit result.** The current indexed catalogue is the unmasked 90,821,723-row `data/e2s/isomers`
build `a8aca4d06680`. Exact positive anchors account for 1,123 truths. The all-formula certificate
scan of the remaining 23 touches five candidate rows and verifies one additional exact competition key.
There are zero uncertified catalogue rows or unresolved queries. All 382 of Astra's selected verifier-
failure crossings on 51 static C3 queries match catalogue-present truth keys.

| Static C3 source | Catalogue present / absent | Listed by W1 among present / absent | Within-cell judge oracle gain among present / absent |
| --- | ---: | ---: | ---: |
| NP | 97 / 0 | 95 / 0 | +.4074 / — |
| Pub | 583 / 2 | 435 / 0 | +.1551 / .0000 |
| Enveda-180 | 444 / 20 | 109 / 2 | — |

This oracle uses the original formula-fold within-provenance reader and the true candidate provenance.
The independent source-and-formula-held-out oracle gives +.4078 NP and +.1525 pub, both in the
catalogue-present cells. The 22 indexed-absent truths contribute zero to either oracle gain. The two
indexed-absent Enveda-180 truths on W1 are already first. The fixed native judge assigns .38965 weight to
the static C3 indexed-present cells and .00035 to the indexed-absent cell. Every W1 static C3 loss at ranks
2–500, and every exact far f0 placebo edge in the reported NP/public static C3 cells, is for a current
catalogue truth. The NP f0 real-minus-donor margin remains −.2635 on .01716 judge debit, and the public
margin +.1143 on .03053 debit, both conditional on indexed presence. The membership split also accompanies
the witness reweights and same/across-provenance placebo tables.

**Protocol correction.** The split assigns C3 using the assumed .39 mix where the three-class
mixture applies. Candidate construction labels truth-equivalent drawings and removes those catalogue
rows for C3. These evaluation molecules come from the spectral library by construction. Finding 1,124
of 1,146 truth keys in the unmasked index describes the archive behind that simulation. The original
C3 labels remain valid, including for the listed loss and oracle-gain slices above. An evaluation
retriever must preserve the C3 truth exclusion. Using the audit to restore a masked truth would leak
the answer into the candidate list. The counts provide no estimate of hidden-set catalogue coverage
or of a gain from retrieval. Indexed absence is scoped to this registered build, which excludes some
raw-database structures. The two indexed-absent public queries, 677 and 1586, are permanently charged
quaternary ammoniums.
[Split construction](src/casmi/data/splits.py) · [C3 candidate mask](src/casmi/eval/candidates.py)

The replay used 6.40 process CPU-s, 1.406 GiB RSS and .542 GiB scope anon with zero GPU use. The certificate
scan's mapped pages contributed to the RSS above the process forecast.
[Per-query membership](data/tmp/rerank_20261119/catalogue_c3.parquet) ·
[Rank and oracle split](data/tmp/rerank_20261119/catalogue_c3_ranks.csv) ·
[Placebo split](data/tmp/rerank_20261119/catalogue_c3_placebo.csv) ·
[Binding and usage](data/tmp/rerank_20261119/catalogue_c3_usage.json)
