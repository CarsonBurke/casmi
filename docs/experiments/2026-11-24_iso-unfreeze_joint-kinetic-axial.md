---
date: 2026-11-24
line: iso-unfreeze
arm: joint-kinetic-axial
status: completed
result: "Singleton joint fit misses promotion: np500 .59479→.59630 [Δ −.01776,+.02070], near-isomer Δ+.02655; kinetic Δ+.01479 and residual Δ−.01071. Wrong-acquisition residual rho .397→.693. Conditional clean-z Δ+.00082. Lead stopped pending H1 and W1 shards."
topics: omni, architecture, training-recipe, shortcut-leakage, np-chemistry, eval-protocol
code: scripts/iso_unfreeze/matched.sh
---

## 2026-11-24: joint-kinetic-axial (iso-unfreeze)

Does differentiating the same comparative ranking loss through Omni-NP chemistry improve the
separation of high-similarity isomers? The [matched profile](2026-11-24_iso-unfreeze_matched-bf16-profile.md)
defines the source and device gate. Both arms start at the same fixed guarded Omni-NP EMA and
seed-matched fresh axial parameters. Fit the same one-epoch 6,846-microbatch plan with equal gradient
accumulation, schedule, listwise CE, adapter loss and input bags. The treatment unfreezes the last
two molecule encoder blocks and kinetic heads, checkpointed at a .15 learning rate multiplier with
.001 L2-SP. The control keeps the entire native backbone frozen. Read both final-step EMA state
dictionaries after 3,423 updates. Use the internal 807 formula-disjoint bags for a diagnostic only.
Suppress periodic selection reads and publish separate resumable checkpoints at optimizer boundaries.

### Fixed decisions on evaluation

Compare expected-tie MRR@25 by exact `metric_key` with the same native rows and context membership.
Use all registered queries, with absent or unsupported truths contributing zero to the denominator.
Report truth reach and candidate count independently of ranking. Bind the two fitted checkpoints,
physical acquisitions and condition to each scored artifact and use paired query bootstrap intervals.
The same guarded right-spectra candidate nomination feeds both np500 arms and the fixed permuted
acquisition control. Candidate ordering, if needed for a 64/128 comparative context, is fixed by the
same eligible external scores. Fix the top 32 context members within each query and formula by that
order, then read every eligible candidate in bounded chunks. The two trained backbones do not pick
their own context members. No provenance features enter the verification model.

| Panel | Required read |
|---|---|
| np500, 500 | guarded right-spectra union-128, paired wrong-acquisition `rho_r_iso`, truth and candidate coverage, Tanimoto ≥.8 and heavy ≥40 slices |
| H1, 154 | sealed same-formula native rows, expected-tie paired MRR and support |
| W1, 2,750 | SetRank guarded union-128 with native source row and candidate context proofs |
| clean_z, 688 | guarded Omni-NP top 128 from the existing truth-inserted known-formula conditional roster, with z_np and z_other reads |

The 688 clean-z read uses the existing conditional source, then caps it without forcing a truth into
the shortlist. Report upstream truth insertion, post-cap support and paired rank across the roster.
The real C3 absence diagnostic stays in the generation records. Both training arms
inherit the newer combined exact-key, series and acquisition-copy exclusions. Never initialize the
axial model from the historical Stage 2 weights for this outer comparison.

### Registered hypothesis and decision

Predict an np500 paired improvement of +.02 to +.04, concentrated in near-isomer and heavy cases.
Predict positive paired H1, W1 and clean-z effects with wider intervals. The fixed admission gate is
at least +.02 np500 all-query MRR@25, clear gains on the registered slices and remaining panels,
permutation residual Spearman below .15, and steady GPU busy at least 75%. The archive’s .7029 or
.75–.82 ambitions describe the scale of the result. The matched stage-3 frozen control decides
the unfreezing effect. The raw singleton loss has no donor-cancellation guarantee. If the
permutation residual carries the new advantage, the A/B does not establish improved spectral inference.

Fit and evaluation resource declarations follow the measured profile and signed panel preparation;
no fit or held-scoring lease starts under this record until its numerical budget has been appended.

### CPU held-panel preparation

Bind the already available np500 and W1 controls now. On np500 nominate with guarded Omni-NP,
the cuts-only simulator and the signed analog channel from the right acquisition only. Reuse exactly
that union for the permutation. On W1 use the frozen SetRank guarded 351,632-slot union. Match
physical row and exact key on all three native source stores, require identical query acquisitions,
and require each real `(qid, formula)` context to stay in one source. Reuse the existing graph,
spectrum and kinetic arrays by reference. Forecast 18–90 CPU-s each (floor 11 s for signed score joins,
physical row projection and compact output), 1–2 GiB anonymous peak (floor .7 GiB), four CPU slots,
3.5 GiB cap and zero GPU. Admit H1 and the clean-z top-128 stage after their guarded score and
edge receipts are available, with the same limits per job.

CPU jobs 25286, 25285 and 25288 finished in six lease-seconds each. The peak anonymous
measurements were .77 GiB (np500), .59 GiB (W1) and .54 GiB (H1). The np500 cap issued 43,359
identical drawing rows in both acquisition views. W1's three native sources project 245,454,
100,107 and 6,071 rows. H1 retains 76,600 candidates. No chemical arrays were copied.

Split W1 and H1 native projections into whole-query files with nominal 64,000-row caps. Balance
candidate/acquisition work within each source, keeping physical candidates, proposal and full
query denominators identical. The count-weighted projection costs under 20 CPU-s per panel (floor
2 s for the parquet columns and the source-binding checks), under 1 GiB anonymous (floor .4 GiB),
two CPU slots, 2 GiB cap and zero GPU. The old manifests record the initial independent seals.

W1 job 25295 sealed seven parts, with 6,071–61,534 rows each. H1 job 25294 sealed two parts of
38,492 and 38,108 rows. Each job finished in eight lease-seconds. Peak anonymous memory was
.59 GiB for W1 and .51 GiB for H1. Keep the same fitted query bags and fixed proposal order.

CPU job 25301 finished the clean-z selection in seven lease-seconds at .78 GiB peak anonymous. The
held rosters have the following exact-key support before learned scoring.

| Panel | Candidates | Queries with a truth in the prepared view |
|---|---:|---:|
| np500 | 43,359 in both acquisition conditions | 482/500 |
| H1 | 76,600 | 145/154 |
| W1 | 351,632 | 2,032/2,750 |
| Conditional clean-z | 68,700 | 631/688 |

The GPU profiles stopped before admission. Fit and rank comparisons remain unopened. All held
manifests and their key labels are frozen and reusable. The final focused integration suites use
existing CPU fixtures, cost under 25 CPU-s (floor 5), expect under 1.5 GiB anonymous memory (floor .5),
and require zero GPU.

Integration job 25302 passed all 46 focused tests in 9.50 seconds. It peaked at .81 GiB anonymous
memory in the CPU lease. The existing optimizer fixture exceeded its advisory memory budget.

After incorporating the mainline Stage 3 heads, library attention, and zero-padding correction,
job 25309 passed 67 focused tests in 9.73 seconds at .90 GiB peak anonymous memory. This covers
the frozen reader, differentiable extractor, Stage 3 trainer interfaces, library and serving code,
both fixed-context modes, and the held adapter. The existing optimizer fixture used 315 MB against
the 300 MB advisory budget.

### 2026-11-24 · Fit admission after corrected profiling

The [corrected profiles](2026-11-24_iso-unfreeze_matched-bf16-profile.md) match initial score bytes,
input order and plan. Both arms finished 50 BF16 updates with finite gradients. The [warm trace](2026-11-24_iso-unfreeze_dispatch-trace.md)
attributes only 63 of 1,205 inter-kernel gap milliseconds to time before the next launch API.
Shared GPU scheduling prevents a steady utilization pass from those short jobs. Measure utilization
through the actual fit and keep the promotion threshold unchanged.

The frozen fit expects 900–1,250 useful GPU-s (floor 770 for all 6,846 native microbatches, joint
update and one 404-batch development read). The top-GNN fit expects 1,100–1,760 GPU-s (floor 900
including checkpointed kinetic backward) over resumable leases of at most 24 minutes each.
Matched hot measurement was 299 and 362 ms/update, with 501 ms/update in a co-tenant replay.
Each arm is p99-bounded by the same three physical caps. Declare 5.5 GiB device / 5.5 GiB host
for frozen and 10 GiB device / 6 GiB host for top-GNN. Profile anonymous peaks were 3.84 and
3.90 GiB. Expect 3.9–4.6 GiB fit anonymous, with floor 2.4 GiB for the graph, plan, collator,
optimizer and checkpoint publication. Use four CPU slots and priority 2, and no exclusive lease.
Keep fixed update 3,423 as the comparison endpoint. A paused lease resumes only from its sealed
exact boundary. Held score jobs remain contingent on both final EMA states.

Mainline `760debae` also incorporates deterministic candidate shuffling by physical batch and
the corrected RowContext checkpoint version. Cancelled frozen fit 25431 after its early updates
and top-GNN 25432 before admission because they were pinned to the earlier snapshot. No fit result
from those jobs enters the comparison. Restart both fresh on the merged code. Candidate membership,
physical acquisitions, batch geometry, loss and update budget are unchanged. Both arms use the same
remapped truth positions and exact candidate permutations. The earlier device declarations apply,
with the same reserved staging margin. Code verification uses the existing shuffle, checkpoint and
native gradient fixtures under the registered CPU test budget.

### 2026-11-24 · Held batch geometry before scoring

Fit jobs 25434 and 25435 share corrected snapshot `6b41f1388ace`. The premature frozen log
is archived under `data/tmp/iso_unfreeze_20261124/fit-before-shuffle`; the corrected outputs
start empty. Job 25433 passed 68 targeted tests in 11.49 s, .85 GiB peak anon.

Compute each held part's exact one-unit native read geometry once on CPU before admitting its
score jobs. Reuse the scorer's context selection, cached edge counts and batch packer. Record
real and padded candidate–scan work, padded edge slots and peak input capacity. The old
[whole-query production read](2026-11-24_iso-unified_serve-shared.md) observed 9.38 GiB GPU
and 2.67 GiB anon on 24,787 rows, with different context shape and weights. It cannot size each
held shard on its own. Forecast 6–40 CPU-s for the four layout jobs together (floor 4 s for
loading CPU libraries, projecting exact physical rows and summing the counts), ≤1.4 GiB peak
anon (floor .4 GiB), two slots and a 2.5 GiB cap per job, zero GPU. Scoring still waits for both
sealed final endpoints. Each score receipt must use a final EMA with its complete development
read and step 3,423.

The first CPU layout submissions (25437–25440) exited during argument parsing before opening a
table. Bind the missing layout output flag and rerun the same read with a dispatch regression,
same compute estimates and 2 GiB per job. The four rejected attempts consumed 28 lease-s total
and peaked below .50 GiB anon.

### 2026-11-24 · Expanded W1 acquisition quarantine

The [independent containment replay](2026-11-24_iso-rag_production-inputs.md) found three
scored W1 acquisitions and nine full query sources linked to scans eligible for the inherited
Omni-NP fit. The [backbone audit](2026-11-24_omni-np_v2-clean-restart.md) confirms exposure
in the V1 optimizer stream and found zero positive witnesses on np500, H1 or clean-z within
the audited scope. The Stage 3 fit audit found three native bags linked to the W1/reserve
components. Keep the matched V1 experiment. Rebuild only W1 with all nine signed source
flags excluded from physical scoring. Compare the complete 2,750-query denominator with
those queries at zero in both arms, and the exposure-qualified 2,741-query cohort. No result
from this lineage can certify a W1 score that includes the nine linked sources.

Jobs 25442–25445 produced exact CPU layouts after the argument fix. NP500 uses 1,107 batches
per view and 412,482–418,250 candidate–scan instances. Its heaviest bucket has 2,621,440
edge slots and 5,632 instances. H1 uses 1,143–1,155 one-unit batches per shard and at most
1,572,864 edge slots. W1's rest shards would incur 4,011 and 4,371 separate batch dispatches
at one unit, mostly on small formula groups. Clean-z has 218–381 one-unit batches per part.
Check amortization with up to four independent formula groups per batch on the guarded W1
geometry, and two groups on clean-z. Context membership stays fixed per formula. Freeze the
same max-units choice in both arms and record it in each individual score receipt. The W1
rebuild and both layout reads reuse existing edges and graph arrays. Expect 10–35 CPU-s
(floor 6 CPU-s), ≤1.4 GiB anon (floor .4 GiB), 2 GiB cap and two slots, zero GPU.

CPU 25457–25459 rebuilt the signed W1 projection in 25 lease-s across three jobs
(.69 GiB maximum anon). Its 350,480 candidates include 2,025 exact truth-present
queries before scoring. Four-unit packing uses 3,775 batches over seven parts
versus 14,452 one-unit batches on the pre-quarantine geometry. Single-part maxima
are 2,097,152 edge slots, 1,664 instances, and 51.1 MB encoded input per batch.
CPU 25455 packed clean-z at two units in 858 batches over seven parts, versus
1,707 with one unit, at .60 GiB anon. Clean-z capacity peaks are 786,432 edge slots,
1,280 instances and 20.5 MB encoded input. Jobs preserve all admitted physical candidates.

### 2026-11-24 · Fixed held-score resource admission

Score only after both sealed 3,423-update final EMAs are available. Use the same exact
graph cache, spectra, edge counts, proposal, finite scores and packing in the two arms.
Reuse the historical ~.083 s/batch hot GPU-event interval from clean physical work
in the [NP500 native parity profile](2026-11-24_iso-unified_serve-shared.md), excluding its
withdrawn ranking. Correct for our added graph work and higher physical counts. A scoring
time below is per arm and part. Lower bounds include one forward graph, kinetic likelihood
and axial read per physical pass, at the profile's calibrated local edge and attention rates.
Allow independent scheduling and tighten declarations on later jobs using the first
measured norms. These run in ordinary priority-2 leases with no exclusive controls.

| Panel and part | Max units | Approximate useful GPU-s (floor) | Attempt | Declared device / host |
|---|---:|---:|---:|---:|
| NP500 right or perm | 1 | 90–180 (60) | 8m | 13.5 / 5.5 GiB |
| H1 shard | 1 | 110–210 (72) | 9m | 12.5 / 5.5 GiB |
| W1 w1-00 to w1-03 | 4 | 36–95 (29) | 5m | 12 / 5.5 GiB |
| W1 w1-rest-00 or w1-rest-01 | 4 | 75–160 (59) | 7m | 11 / 5.5 GiB |
| W1 w1-fix | 4 | 6–18 (5) | 3m | 8 / 4.5 GiB |
| Conditional clean-z | 2 | 10–32 (7) | 3m | 8 / 4.5 GiB |

Expect NP500 and H1 devices to peak around 10.8 and 10 GiB (working-set floors 4
and 3.5), the heaviest W1 shard around 9.5 (floor 3.5) and clean-z around 6.4
(floor 2.5). Expect 2.6–4.4 GiB anon per scorer (.9 GiB floor for model state,
maps, two collators, four prefetched input batches and output workspace), with
three CPU slots to cover collation and launching. The NP500 A/B right and wrong
acquisition set is the first read. Admit H1, W1 and clean-z with limits calibrated
by that read, using the previously registered geometries. CPU rank reads require
1–14 CPU-s (floor .5) and .5–1.6 GiB peak anonymous (floor .4), 2.5 GiB cap and
two CPU slots. The final reads include paired intervals and original denominator
counts and independently verify the same sealed EMA files across each panel.

### 2026-11-24 · Exact formula context and read on H1

The independent held-path review found that the H1 native table missing its candidate
formula column had fallen back to query-wide context. Its 76,600 signed drawings include
13,081 other-formula rows across 143 of the 154 queries. Restore the formula column by
joining the independent signed H1 Stage 3 chemistry roster on query ID, drawing ID and exact
metric key. Preserve native row order via the physical projection. Score each formula once
with its own fixed anchors. Read the registered same-formula H1 comparison on 63,519 rows
and the 154-query full-list diagnostic from the same outputs, without rescoring. Dismantle
the old H1 score path before admission. Expect ≤35 CPU-s (floor 6) and ≤1.4 GiB peak anon
(floor .4) for the replacement preparation, sharding and exact layout. Use two slots,
2 GiB cap and zero GPU. Amend H1 GPU capacity from the resulting geometry before submission.

The fit copy review found two actual present training bags linked to the containment
correction. Bag 3561 includes reserve-linked scan 861946 and bag 13912 includes W1-linked
scan 1627651. Both are in the 13,637 fit bags. The third implicated bag, 20131, is ABSENT
and already outside this scorer-only fit. Both arms retain identical exposure. The
comparison qualifies only the registered held acquisition sets with the W1 embargo.
A future clean-lineage fit requires both a corrected Omni-NP initializer and the
Stage 3 fit-bag veto.

H1 preparation 25474 stopped at the one-to-one join because the independent chemistry
roster records present and ABSENT twins. Coalesce identical physical identity/formula rows
and keep the duplicate-key check for any conflicting formula. Rerun with the same registered
CPU inputs and budget. Tests 25475 passed 17 focused fixtures.

H1 rebuild jobs 25478, 25480 and 25481 preserved all 76,600 physical rows and all 145
truth-present queries. They took 19 s across the three CPU leases and peaked at .69 GiB
anon. The corrected formula-specific layout has 1,818 and 1,820 one-unit batches. Both
shards peak at 1,920 candidate–scan instances and the larger at 1,572,864 edge slots,
unchanged from their query-wide peak. Read the exact two-unit capacity to reduce repeat
dispatches, using the same .7 GiB expected peak, 2 GiB cap and two slots. If the two-unit
edge and shape peaks remain in the registered envelope, use that geometry in both arms.
The conditional clean-z candidate formula was independently verified in the isomer
store for all 68,069 catalogue rows. Its 688 truth keys match the signed C3 roster.

H1 layout 25486 confirmed 1,201 and 1,273 two-unit batches, 32% fewer dispatches
at unchanged physical work. Its peaks are 1,703,936 edge slots and 3,584 instances.
Keep the 12.5 GiB declaration, now based on those measured capacities, and a per-shard
GPU work forecast of 130–240 s (floor 80) with the same 9-minute attempt. Job 25486
used 8 s of CPU lease and .68 GiB peak anon.

Frozen job 25434 finished exactly 3,423 updates on snapshot `6b41f1388ace`. Development
CE was .55689 and top-1 .84387 over 807 bags. It used 717.4 lease-s and 1,230.7 CPU-s,
4.13 GiB anon and 4.37 GiB device. Per-job SM telemetry reported 37.7% average across
720 sampled seconds with co-tenants. This is a shared-lease measure. A standalone
utilization qualification is still open. Job 25435 started on the same snapshot.

Before opening the NP500 rank read, specify two diagnostic contributions from the same
published tensors. Compare expected-tie MRR@25 for weighted kinetic likelihood and axial
residual individually on the right-acquisition roster, including both registered slices.
The channel read separates where rank changes appear. It cannot identify the causal effect
of either component independently because they train jointly. It needs no additional
scoring passes. Score intervals use the paired family-cluster bootstrap when a panel has a
signed family column and paired query resampling otherwise.

### 2026-11-25 · Final code checks before held scoring

CPU job 25490 passed 71 targeted tests at .82 GiB peak anon and 20 lease-s, including
the fixed context, model loading, checkpoint stamps, native molecule-swap proof and
paired rank controls. The existing optimizer fixture took 2.55 CPU-s under an advisory
2 s budget. The scope of the inherited-copy audit remains its inspected reference
pool. NP500, H1 and clean-z had zero discovered witnesses. The latest mainline shuffle
hardening restores the option to leave development candidates ordered. Both fitted arms
are pinned to the earlier identical deterministic shuffles for training and development.

### 2026-11-25 · Locked fit endpoints

| Fit | Development CE | Development top-1 | Kinetic top-1 | Lease s | CPU-s | Peak device / anon GiB |
|---|---:|---:|---:|---:|---:|---:|
| Frozen, 25434 | .55689 | .84387 | .75960 | 717.4 | 1,230.7 | 4.37 / 4.13 |
| Top-GNN, 25435 | .56208 | .81165 | .77447 | 1,123.7 | 1,518.8 | 8.05 / 4.01 |

Both runs finished exactly 3,423 updates. They used the same immutable plan and validated
807 bags each. The kinetic-only top-1 moves +.01487 while the combined model moves −.03222
on development. Use the final EMA in both arms and challenge this sign pattern on fixed
held lists. The 29 and 36 MiB EMA files are in
`runs/isoformer/iso-unfreeze_20261124/{none,top-gnn}/ema_last.pt`. The independent monitor
measured 37.7% and 37.8% own-SM busy over the shared leases. Every sample carrying per-job
SM overlapped another GPU job. Standalone steady utilization has no passing measurement.

NP500 frozen right 25507, unfrozen right 25508, frozen wrong 25509 and unfrozen wrong
25510 bind the same sealed rosters and score snapshot `df916690b448`. All four jobs
use the registered one-unit capacity and priority 2.

### 2026-11-25 · Held admission from the NP500 runtime

Frozen right job 25507 scored all 43,359 drawings and completed in 109.0 lease-s
with 120 CPU-s, 10.32 GiB peak device and 2.88 GiB peak anon. Its 1,107-batch
native read took 102.0 s inclusive of setup. The first 200 batches reached the
log at 35.6 s, and the remaining 907 used 66.4 s. Keep the NP500 device cap
because the same cover geometry peaks at 2,621,440 edges. Read no MRR until
the matched dependencies finish.

Admit the independent H1, W1 and clean-z pairs using the existing sealed
layouts and score snapshot. At the measured .073 s/batch post-startup average,
H1's two physical parts each need roughly 88–94 s before heavier edge-work
adjustment. Keep the 130–240 GPU-s envelope for H1. W1's four main parts have
391–412 batches, and the two rest parts 1,031–1,079. Its input slabs peak at
51.1 MB versus NP500's 15.8 MB, so allow a 5 GiB host cap there. Keep the earlier
device budgets and attempt limits. Tighten H1 host memory to 4.5 GiB and
clean-z to 4 GiB based on the NP500 anonymous peak and smaller input
projection. These parts remain priority 2 with three CPU slots, and need
no different score or context recipe.

H1, conditional clean-z and W1 accepted 32 priority-2 scores as 25542–25573 under the same
snapshot. A subsequent right NP500 unfrozen run peaked at 10.3 GiB device and 2.8 GiB anon.
Frozen NP500 permutation job 25509 issued all rows, but used 15.2 GiB device with its 3.41M
item-formula capacity versus right's 2.10M, despite the equal nominal edge cap. Before
starting the remaining wrong-acquisition job 25510, raise its declaration from 13.5 to
19 GiB by controlled admission. Its inputs, runtime and score protocol remain fixed.

The lead requested a kinetic-only and residual-only wrong-acquisition read to distinguish
residual structure dependence from kinetic memorization. Compute both from the same
25507–25510 signed outputs, with unchanged metadata, exact keys and resampling. This
adds at most 4 CPU-s (floor .2) and no GPU. Unfrozen permutation peaked at 15.3 GiB
device under the 19 GiB scheduler declaration. The snapshot's RSS footer displays
its inherited 13.5 GiB environment value. The queue declaration is authoritative.

### 2026-11-25 · NP500 gate

CPU 25610 paired the four signed score receipts. Both arms scored all 43,359
drawings and exactly 482 natural DB truth queries; the other 18 contribute zero.
Right and wrong acquisitions share the same physical candidate identities and
fixed external context anchors.

| Right acquisition | n | Frozen | Top-GNN | Paired change [95% interval] |
|---|---:|---:|---:|---:|
| Total MRR@25 | 500 | .59479 | .59630 | +.00152 [−.01776,+.02070] |
| Nearest Tanimoto ≥.8 | 96 | .43867 | .46521 | +.02655 [−.01160,+.06791] |
| At least 40 heavy atoms | 162 | .61798 | .61315 | −.00483 [−.03351,+.02461] |
| Weighted kinetic only | 500 | .52913 | .54393 | +.01479 [−.00418,+.03520] |
| Axial residual only | 500 | .58495 | .57424 | −.01071 [−.03161,+.01217] |

Wrong-acquisition total MRR@25 rose .12827 to .13441 (Δ+.00614,
95% interval [−.00897,+.02070]). The median querywise right–wrong residual
Spearman rose .39712 to .69286 across 452 eligible queries. The total-score
Spearman rose .06048 to .21216. The point gain misses +.02 total MRR@25, and
both residual correlations exceed the registered .15 limit. The kinetic point
gain and near-isomer trend motivate a future donor-centred diagnosis, while
this singleton joint fit yields no promotion. The same result holds without
comparing to the withdrawn Stage 2 checkpoints.
[Signed NP500 report](../../data/tmp/iso_unfreeze_20261124/scores/np500/read.json)

CPU 25613 replayed the signed NP500 read with the wrong-acquisition channel split.
Weighted kinetic MRR@25 .08968→.09407, Δ+.00439 [−.00386,+.01302].
Residual MRR@25 .14929→.15767, Δ+.00837 [−.00889,+.02600]. The kinetic
right-minus-wrong change in point estimates is +.01040. The uncertainty permits
some wrong-spectrum improvement, so this does not certify the full +.01479
right-spectrum gain as acquisition-specific. The residual correlation failure
remains decisive. This CPU read took eight lease-s and .52 GiB peak anon.

The first ten clean-z score leases peaked at 4.06 GiB device and 2.83 GiB anon.
Both remaining parts have capacity within the already measured input geometry.
Tighten the remaining queued clean-z device declarations to 5.1 GiB and keep
the 4 GiB host cap. The repeatable fit/profile and score wrappers now default to
the measured declarations. No score inference or batch geometry changes.

### 2026-11-25 · Clean-z nullable key correction

All 14 clean-z native scores finished. CPU read 25616 failed while converting a
mixed NumPy object array of resolved exact keys and unresolved null drawing keys
back to a Polars string column. Update the exact-key frontier by scattering into
the typed nullable string series. Keep the same four rank buffers, candidate
keys, scoring receipts and denominator. Retry the signed read with 2.5 GiB cap,
two CPUs and the original CPU work estimate. No additional GPU scoring.

CPU 25619 completed on the same native score receipts in 11 lease-s and .64 GiB
peak anon. All 8 focused held fixtures passed under CPU job 25620. The 688-query
panel conditions on upstream truth insertion and fixed guarded post-cap nomination.
Both arms score all 631 present truths. These ranks measure scoring under that
candidate opportunity and do not estimate open-world proposal reach.

| Conditional panel | n | Frozen | Top-GNN | Paired change [95% interval] |
|---|---:|---:|---:|---:|
| All | 688 | .70789 | .70871 | +.00082 [−.01246,+.01360] |
| z_np | 171 | .51651 | .53089 | +.01438 [−.01599,+.04291] |
| z_other | 517 | .77119 | .76752 | −.00367 [−.01705,+.01003] |

[Signed conditional clean-z report](../../data/tmp/iso_unfreeze_20261124/scores/clean_z/read.json)

W1 fix completed both arms at a 4.3 GiB device peak. The first W1 rest scorer
25570 also completed, at 7.3 GiB device and 2.9 GiB anon for 1,079 batches in
130 lease-s. Its partner uses the same inference geometry. The other rest
part has fewer and smaller physical batches. Charge 9.5 GiB device on the
remaining rest work and 5.5 GiB for future fix reads.

W1 rest-00 top-GNN peaked at 7.5 GiB, supporting its 9.5 GiB admission.
The smaller rest-01 frozen part measured 4.8 GiB. Lower the paired rest-01
charge to 6.25 GiB with the same scoring geometry and host declaration.

### 2026-11-25 · Decision and stop

Reject promotion of the singleton fit. The registered NP500 gain and
permutation gates both missed. The lead stopped the remaining held work
after reviewing the total and channel reads. All 14 conditional clean-z
leases and six W1 leases finished. Cancelled H1 25542–25545 and W1
25560–25567 before start. The W1 outputs cover only the fix and two rest
parts, so the full 2,750-query MRR and the 2,741-query qualified MRR
remain unmeasured. H1 has no scored result. The
[terminal job ledger](../../data/tmp/iso_unfreeze_20261124/held-jobs/retired.tsv)
retains these states. The next experiment tests the same derivative path
in the donor-centred co-trainer with an explicit residual objective.
