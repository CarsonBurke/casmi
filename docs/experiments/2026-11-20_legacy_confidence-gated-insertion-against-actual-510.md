---
date: 2026-11-20
line: legacy
arm: confidence-gated-insertion-against-actual-510
status: legacy
result: unknown
parent: 2026-11-19: ms-pred multi-CE spectrum weighting on F's np-ex read (CPU, 1 s; null)
moved_from: ABLATIONS.md line 12756 at b2b89c7b
---
### Confidence-gated insertion against actual .510 (2026-11-20, primary complete)

One promotion or abstention per query, using natural emitted candidates and every rank displaced by the promotion. Nested source/formula-held-out training and threshold selection. On 2,750 native bags (1,750 judged), the conditional gate gained .002970 and lost .003183 weighted RR, net −.000213 [−.003246,+.003173] versus .510. The immutable-head comparator gained .000015 [−.002441,+.003002]. Uniform net was +.003308 [.001756,.005153]. NP had zero gains and 11 harms, −.005452 [−.010751,−.001639]. Public gained .002491 and e180 .006725 (C3 .01344). The existing .510 coefficients had previously been trained using these historical eval structures; this experiment evaluates a change to the issued comparator. A central 24-anchor public weighting gives +.00540. Other weights fitting the same scores under a fourfold cap yield −.00547 to +.01871. Keep .510; the failed primary leaves the conditional fresh-decode test unopened. Primary fitting used 4.22 dedicated CPU-s, .531 GiB peak anonymous memory. [Frozen protocol and service contract](data/tmp/toys_20261119/astra/challenge_f0_placement/policy/CONTRACT.md) · [All-query outcomes](data/tmp/toys_20261119/astra/challenge_f0_placement/policy/emitter/summary.tsv) · [Public sensitivity](data/tmp/toys_20261119/astra/challenge_f0_placement/policy/public_transport/result.json)

The prospective evaluation panel was frozen before fitting. It contains 156 CASMI 2022 keys, 145 formulas and 2,022 original raw-verified scans. The 2,750 historical targets share no exact key or formula. All 156 are outside the eligible c2 training pools; the current full catalogue contains 154. Historical paired SD .081–.120 implies an approximate .018–.027 MDE at 80% power. This panel chiefly tests damage to new-to-writer catalogue standards. Its labels and joined data are for internal retrospective evaluation. [Receipt and exclusions](data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/RESULT.md) · [Source provenance](data/tmp/toys_20261119/astra/challenge_f0_placement/policy/external_sources/PROVENANCE.md) · [Organizer FAQ correction](data/tmp/toys_20261119/astra/challenge_f0_placement/policy/external_sources/PROVENANCE_ADDENDUM.md)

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

