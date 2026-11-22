---
date: 2026-11-20
line: legacy
arm: toy-c2rank-cached-listwise-judge-and-fixed-slot-residual
status: legacy
result: every residual judge fails to beat .510 on fixed slots: native C2 delta -.36 for judge arms, -.0009 to -.0013 anchored, threshold F0 -.0015 to +.0003 (CIs span 0), coverage +.001114 [+.000083,+.002457] C2 rank-1-held; keep .510
topics: neural-ranker, decision-layer-2q, toy
parent: c2 token-table reader latency
moved_from: ABLATIONS.md line 17415 at b2b89c7b
---
### toy-c2rank · cached listwise judge and fixed-slot residual (2026-11-20)

**Status.** Base, analog, writer-free archive, exact-slot residual and threshold F0 comparisons completed.
Placement uses the replay of the public .510 submission.

**Question.** Can a judge distinguish held-out truths from serving rivals and improve their actual ranks? The
first comparison learns over truth-formula lists that include writes. The residual comparison learns on the
exact movable listed set, with the .510 order as its starting point. Writer-free corrections use canonical
spelling tokens and permitted evidence channels. In the residual comparison, the incumbent itself still carries
the evidence that produced .510.

**Placement protocol.** Astra's [fixed-slot contract](data/tmp/toys_20261119/astra/challenge_c2_510/placement/CONTRACT.md)
binds all 2,750 queries, deduplicated metric keys, physical representatives and frozen formula folds. Eligible,
compatible scored identities of the W1-selected formula permute over their original listed slots. Ties retain
incumbent order. The primary outcome is paired MRR@25 delta over .510, with the native judge weights and
formula-cluster intervals. Rank-one locked, source-uniform, truth-formula RR, T1 and S2 reads are diagnostics.
Provenance inputs are confined to labeled diagnostic arms. No fitting on the fresh panel.

**Reference.** The native C2 baseline is .70899 across 892 positive-weight queries. Replacement by raw q, PMI
or W1 changes C2 MRR@25 by −.35558, −.58955 and −.000004. With rank one locked, their changes are −.03667,
−.07447 and +.00340. All-class changes are −.19461, −.48291 and −.02959. The [reference replay](data/tmp/toys_20261119/astra/challenge_c2_510/placement/RESULT.md)
includes coverage, losses from first place and leave-top-ten-out sensitivity.

**Residual treatment.** On registered exact-slot rows, add the judge's correction to −ln(incumbent absolute rank).
A zero correction preserves the permutation. Train on four of the five signed query-formula folds with the same
eight-epoch schedule across arms. The logistic loss weights comparisons to the truth by their exact incumbent
RR@25 swap utility, normalized per actionable query, plus a squared score correction penalty. Score the fifth
fold, including queries with no movable truth. Compare spelling only, spelling plus the conditioned analog bank
and the same analog arm with the archived q and PMI summaries. The input audit bound 922,852 movable rows across
2,744 queries and 2,175 movable truths before excluding zero-utility lists. Spelling and analog corrections use
the spelling store independently of c2's token likelihood table. The treatment is supervised by truth labels
only inside its training folds.

**Artifacts.** Frozen rows and folds are documented in [data.md](docs/data.md). Original jobs are 21816, 21863,
21864–21867, 21952, 21990 and 21991. Run receipts, pre-run cost and outcome predictions, and the handoff are in
[data/tmp/c2rank_20261119](data/tmp/c2rank_20261119/NOTES.md). The placement trainer is
[scripts/c2rank/placement_train.py](scripts/c2rank/placement_train.py). No trained-arm placement outcome is
available at this entry.
[scripts/c2rank/placement_train.py](scripts/c2rank/placement_train.py). Residual job 22019 ran from snapshot
`f01263b04dd6` at `656b36c`. Lead2 merged c2-rank at `dbe5e94` into the trunk as `487ebf2`.

**Fixed-slot outcomes.** Native C2 has 892 positive-weight queries, and the all-class native judge has 1,750.
Values are paired MRR@25 deltas against the .510 replay. Intervals are 95% formula-cluster bootstrap.

| Score over movable listed slots | Native C2 Δ [95% interval] | C2 Δ, rank one held | Native all-class Δ |
|---|---:|---:|---:|
| Token head | −.35580 [−.44503, −.26721] | −.04070 | −.19412 |
| Base judge | −.36365 [−.45234, −.27650] | −.04007 | −.20036 |
| Column-only kgroups | −.37115 [−.46074, −.28223] | −.03784 | −.21952 |
| Judge + analog | −.35770 [−.44901, −.26785] | −.03674 | −.18818 |
| Judge + analog, acquisition conditions zeroed | −.35768 [−.44899, −.26766] | −.03675 | −.18079 |
| Anchored spelling-only q0 | −.001234 [−.002407, −.000332] | −.001234 | −.001075 |
| Anchored analog q0 | −.001260 [−.002411, −.000343] | −.001260 | −.001115 |
| Anchored analog + archived q/PMI | −.000903 [−.001962, −.000085] | −.000903 | −.000815 |

All thirteen base and analog arms lose on native C2 and all classes. The base judge gained 30 and lost 274
correct first places in native C2. Analog minus base judge adds +.00595 [−.00361, +.01839] on native C2.
Analog minus zero acquisition conditions gives −.000024 [−.00309, +.00296]. On the anchored comparison the
analog q0 increment over spelling q0 is −.000026 [−.000554, +.000477] on native C2. The three residuals leave
the first-place truth status of every positive-weight query unchanged. Every residual changes the issued
top-25 prefix on more than 2,300 queries, chiefly below the head.
[Archive replacement results](data/tmp/c2rank_20261119/head1/slot_results) ·
[Residual results](data/tmp/c2rank_20261119/exact_slots_v1/slot_results) ·
[Paired arm contrasts](data/tmp/c2rank_20261119/slot_contrasts.json)

**Distance diagnostic.** In the retrospective true-nearest-library band below .7, the best residual's
within-cell native deltas are −.000972 in C2 (690 queries, 336 with weight) and −.000437 in C3 (524, 252 with
weight). Using observed maximum donor spectral similarity below .7, C2 contributes −.000172 and C3 +.000041
to the full native judge. The two strata are diagnostics, and the positive C3 contribution under the
observable proxy is smaller than the C2 debit. Neither comparison used a distance signal as a learned input.
[Crossed placement cells](data/tmp/c2rank_20261119/crossed_distance.tsv)

**Standalone.** On the full truth-formula roster, C3 with nearest-library similarity below .7 is 524 queries.
Uniform / native-weighted expected RR@25 is .408 / .207 for c2 q, .128 / .026 for PMI, .396 / .219 for the
base judge, .393 / .210 for kg-col, .403 / .227 for analog and .217 / .265 for W1+2c2. The native-weighted
effective sample size is 87.3. These scores use different candidate access from the listed-slot placement.
[Base diagnostics](data/tmp/c2rank_20261119/head1/diagnostics/base)

**Compute and decision.** Base attempt 1 stopped after 187 wall-s at an unsigned kgroups index. Attempt 2
replayed the 20 signed fold checkpoints and trained the other 18, taking 228 wall-s, 228 CPU-s, 3.277 GiB
anonymous peak and 7.981 GiB allocated GPU peak. The analog comparison took 236 wall-s and 222 CPU-s.
The residual fit took 92 wall-s, 91 CPU-s, 1.602 GiB anonymous and 2.004 GiB allocated GPU peak.
The observed time fell below the predicted occupancy range. Keep .510 for listed-slot ordering. The
curve, analog peak-cap and f0 replacement jobs were cancelled before start. The hard-negative job
21952 remains held because its training bags lack .510 incumbent ranks. A q0 comparison of own writes
has a separate purpose because listed-slot placement holds every written candidate fixed.

**Writer-free archive.** With q and provenance removed, native C2 replacement delta is −.6902 for structure
and −.6828 with analog. Holding rank one gives −.0752 and −.0761. Among own-write rivals of Tanimoto at
least .7, the fraction beating the truth is .4402 for structure q0 and .4356 with analog, compared with .1160
for c2 q and .0961 for the base judge (1,312 queries, 10,489 rivals, query-weighted). The outcome reverses the
pre-run prediction for own writes. On clean public T1, structure q0 has .523 row-A accuracy and .563
interaction accuracy. The raw writer has .800 and .932 on the same 144 queries. The archive token table has
no unread eval rows. The inputs mask writer likelihoods, and the underlying spellings and wrappers are
still shared with the writer-based experiments. These arms lack enough rival-discriminating evidence to
serve as independent verifiers for writes. [Own-write and T1 readouts](data/tmp/c2rank_20261119/head1/diagnostics/q0)

**Threshold F0 comparison.** The next residual compares the truth to each current rival score it must beat
to reach a paying absolute slot. The adjacent reciprocal-rank drop weights each threshold, with softplus
temperature .25 and the same correction penalty as above. The fold assignments and incumbent remain fixed.
The raw feature is the full signed step-4737 ledger per native view, available on all 922,852 movable rows.
The centred diagnostic adds a published background estimate on 826,645 rows. Its upstream centre
construction used a writer-selected frontier. No frontier flag, source label or writer likelihood enters
the structure or raw F0 model. The structure control receives zeros in both feature blocks with identical
parameter shapes. The final order still uses the incumbent anchor.

| Threshold comparison | Native C2 Δ [95% interval] | C2 Δ, rank one held | Native all-class Δ [95% interval] |
|---|---:|---:|---:|
| Spelling only | −.000120 [−.002234, +.002321] | +.000269 | +.000696 [−.001145, +.002769] |
| Raw F0 | −.001508 [−.005464, +.001904] | +.000463 | −.002158 [−.004867, +.000283] |
| Raw F0 + centred background | +.000315 [−.001616, +.002703] | +.000703 | +.000304 [−.001214, +.001964] |

Raw F0 loses five native C2 first places and gains two. Queries starting at first contribute −.000906
to the full native judge. C2 queries starting at ranks 2–5 and 6–25 contribute +.000096 and +.000132.
The centre arm loses two native C2 first places and gains none. Centre minus raw is +.001823
[−.000292, +.005518] on native C2 under this historical centre selection. Raw minus spelling-only is
−.001388 [−.004871, +.000636]. The best all-class point estimate is the spelling-only control. Keep .510.
[Placement](data/tmp/c2rank_20261119/exact_slots_f0_v2/slot_results) ·
[Initial truth rank](data/tmp/c2rank_20261119/initial_rank.tsv)

Job 22034 ran from `294766e`, snapshot `ab1a538e1397`. It used 69.7 wall-s, 70.4 CPU-s, 1.616 GiB anonymous
peak, 2.236 GiB process RSS and 2.006 GiB allocated GPU peak. The new objective made more head changes
with raw F0, and those changes cost score in this replay. This tests F0's scalar likelihood at the
fixed incumbent slots. Testing candidate-specific fragment evidence requires the corresponding signed
physics bank on that roster.

**All-peak fragment coverage.** Job 22042 tests eight candidate-level coverage features over every stored peak on
the same 922,852 movable rows. They measure unweighted and intensity-rank-weighted coverage by any compatible
ion, intact fragments, hydrogen transfer and water loss. Physics2's signed table covers every row. The
same-width control gets zeros. Both use the threshold objective, five formula folds and eight epochs, with
neither writer scores nor provenance in the learned correction. The .510 anchor stays fixed across fits.

| Placement arm | Native C2 Δ vs .510 | C2 Δ, rank one held | Native all-class Δ |
|---|---:|---:|---:|
| Zero contact features | −.001669 | +.000299 | −.000026 |
| All-peak contact features | −.000959 | +.001412 | −.000848 |

Coverage versus control adds +.000710 native C2 [−.000725, +.002155] with rank one movable and
+.001114 [+.000083, +.002457] with rank one fixed. The locked coverage arm's C2 gain over .510 still spans
zero [−.000600, +.004006]. The all-class paired delta is −.000822 [−.002625, +.000629]. Coverage wins no
native C2 first places and loses five. Its C2 rank 2–5 and rank 6–25 cells contribute +.000307 and +.000329
to the full native judge, against −.001067 from incumbent firsts. Keep .510. The pooled coverage result
does not measure the learnable peak-to-fragment channel. Lead2 parked the 64/128 pooled attention trial,
whose full-roster sparse edge streams are still pending.

The fit ran from `ac466e3` snapshot `ca09aa2681b5`, using 62.8 wall-s, 62.5 CPU-s, 1.555 GiB anonymous
peak, 2.270 GiB process RSS, and 2.024 GiB allocated GPU peak.
[Signed physical input](data/tmp/physics_20261119/slot_peak_contacts/usage.json) ·
[Fixed-slot outputs](data/tmp/c2rank_20261119/exact_slots_contacts_v1/slot_results) ·
[Paired contrasts](data/tmp/c2rank_20261119/slot_contrasts.json) ·
[Starting truth ranks](data/tmp/c2rank_20261119/initial_rank.tsv)

