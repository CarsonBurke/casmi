---
date: 2026-11-26
line: codex-writer-pmi
arm: discriminative-margin
status: stopped
result: "Step 640 fails NP500 table_perm (.17314 canonical, .16489 live PMI, .17546 frozen PMI) and W1 disjoint fusion (-.00196); frozen full-DB NP500 PMI +.06522 and fixed NP500 C3 PMI +.06625, but matched 256-draw recall@100 falls .354 to .196 NP500 and .23848 to .10569 clean_z. Full 512-draw read cancelled."
topics: writer, training-recipe, shortcut-leakage, c3-absent-truth, generation
scratch: data/tmp/codex_writer_pmi_20261126
---

## 2026-11-26: Fit admission and objective

The [v4 writer release](2026-11-25_writer-analog_stage2-v4-24k.md) reaches
205/500 NP500 C3 truths with 512 draws, but its canonical self-ranking is
.1622 MRR@25. Its DB rank is .4845. The prior
[verifier preference fit](2026-11-25_c3-iterate_verifier-preference.md)
learned to change sequence scores on fixed menus but did not establish
held generation improvement. The old DPO reference includes the same
spectrum, so it cannot supply a formula-only null.

First build an admission census over exact writer/Omni V4 joins. Predict
at least 2,000 fit owners with six or more certifiable same-formula rivals
and at least 40% non-Enveda owners. Reuse exact certified drawings and
existing writer token rows. V4 deliberately excluded legacy edits of
unverifiable ancestry. Count these separately and require a complete
series/copy proof before using a generated rival. Hold out whole
development formulas from the fit. Verify physical acquisition and
normalized owner identity, including each scan contributing to any
cached analog consensus. Use the V4 outer witness of 3,406 truth keys
plus 77,019 embargo keys and 477,600 copy scans, and preserve the parent
writer's existing guard. New fit admission makes no new assertion about
historical exposures of the inherited checkpoint.

The first objective is query-balanced listwise CE on EOS-inclusive
log p(writer | spectrum, context, formula) minus the **frozen parent**
formula-only canonical log p. Multiply the PMI by .20 before the
listwise softmax. Add a .5-weight binary spectral contrast on each of
two same-formula truths under its own and its partner's evidence, with
the same .20 scale and both directions already in the listwise slate.
Its gradient cannot be explained by a drawing-only score. Anchor with
one times the truth's mean token CE. Freeze the query and analog
encoders so the evidence is reusable and the first fit stays under
14 GiB. Keep the native decoder/cross-attention trainable. The exact
held permutation gate is still required because freezing a null does
not constrain all decoder updates to be spectrally specific.

For CPU admission, the lower bound is one read of the signed witnesses
and exact drawing manifests and one streaming join against existing
writer tokens. Budget .020 CPU-h against an estimated .008 CPU-h for
the bytes and keyed joins, with <1.5 GiB anonymous memory against an
estimated .65 GiB for the selected schemas and join workspaces. No
RDKit passes over prior rows. Fit/profile predictions follow the
admission counts and precede the GPU lease.

Compare the same candidate tables, within-panel top-25 denominators,
and physical donor exclusions. Predict NP500 DB >=.54 on the first
short fit, with .60 as the promotion target, and positive W1
disjoint_1713 fusion lift on E2E v7. Report native and frozen PMI,
NP500 table_perm <=.10, blind/placebo, top30, Tani <.30, H1, and
clean_z DB by z_np and z_other. On the matched 512-draw C3 portfolio
predict improved self-ranking with <=.01 absolute recall loss at
both 25 and 100. Promotion targets are NP500 .26 and clean_z .18
MRR@25. Rerank the fixed parent draws before measuring a regenerated
portfolio under the fixed seed slates.

### 2026-11-26 · Admission retry with bounded row groups

CPU 26961 timed out at 100 s and 2.27 GB peak anonymous memory during
the whole prior join. Switch to 65,536-row Arrow scans with exact
drawing membership checked before materialization. The prediction is the
same scientific count. The revised bound is .025 CPU-h and 1.5 GiB
anonymous for the join and up to 2,176 native evidence rows, including
their recorded source bytes. If the support is sufficient, pack 16
queries per step with one matched partner and six certified decoys each.
Formulas are disjoint across fit and development. One quarter of pairs
receive blind context and half are singleton reads by construction.

### 2026-11-26 · Reuse one membership index

CPU 26965 passed the physical join (89,079 owners and 1,037,225
signed negative roles) and mapped 934,845 exact drawings. It stopped
on the initializer header check at 110 s and 1.44 GB peak anonymous.
The checkpoint stores its holdout SHA as a string. The retry uses the
native header and reuses one membership index across Arrow batches,
removing repeated hashing of the same million drawing strings. Keep
the same count predictions. Budget .040 CPU-h and 2.1 GiB peak
anonymous including native evidence staging. The extra CPU budget
allows the first cold Numba evidence fill and memory-map reads.

### 2026-11-26 · Canonical support census

CPU 26967 reached the initializer and paired-row selection in 34 s
(1.41 GB anonymous) but found too few complete batches at six exact
cached decoys and the registered development reservation. Measure the
number of owners supported at each width and the exact matched pair
count before changing the pack. For the same bounded scan, predict
.012 CPU-h and 1.5 GiB peak anonymous. Query-side cached analog
retrieval also requires its owner's consensus to have zero embargoed
constituents. Exclude internal development formulas from fit analogs.

### 2026-11-26 · Reuse the kgroups5k canonical token tape

CPU 26968 closed the lexical route. Only 1,276 signed rival roles had
a byte-identical drawing in the raw de novo prior, spanning 2,175
owners and 550 groups. Only 170 owners had six matches, 167 non-E180.
The writer therefore uses the existing canonical `kgroups5k` token
tape (documented in `docs/data.md`), bound by packed row, formula and
metric key to V4's stricter roles. It contains 76,593 candidate roles
across 4,501 groups before the writer embargo and restricted owner
join. The first fit uses certified hard catalogue isomers and real
same-formula measured peers. Legacy switch-1 and drawn roles remain
out because their exact series/copy lineage is unavailable here.
Pair only disjoint V4 acquisition-copy components. Predict at least
2,048 paired fit queries, at least 40% non-E180, and a 128-query
whole-formula-disjoint internal read. Budget .025 CPU-h and 1.8 GiB
anonymous, against an estimated .010 CPU-h and 1.2 GiB for the fixed
joins, evidence rows and receipt hashing.

CPU 26969 exposed an ordering assumption in the copy lookup. The signed
copy tape follows the member order, so use an explicit physical scan
permutation before joining. Retry the identical registered arm and
budget.

### 2026-11-26 · Matched permutation baseline and warm profile predictions

The canonical intersection has 76,575 admissible rival roles,
21,582 owners with at least six canonical rivals, and 9,505 eligible
pairs after ion and copy checks. Among six-rival owners only
4,835 are non-Enveda (22.4%), below the predicted 40%. Hold the
source mix fixed for this first objective comparison and report it.
The older [discriminative C2 study](2026-11-20_dc2_c2-trained-on-the-decision-it-serves.md)
found -.0044 W1 standalone versus its original writer and -.0023
fused versus that comparator. The frozen writer null, separate
same-drawing contrast, guarded continuation, and C3 read distinguish
this arm.

Before a held read of the treatment, measure the frozen exact
parent on the separately nominated right and permuted Kin2 K64
tables and all 500 registered truth denominators. Predict parent
permuted MRR between .07 and .13 canonical and .06 and .11 PMI.
Use the pre-existing v4 score tables. Expected work .010 CPU-h
against an estimated .003 CPU-h for the paired joins and reads.
Predict <1.1 GiB anonymous, with roughly .45 GiB minimum for
the enriched working arrays and inputs.

Profile updates 11–28 of the genuine 640-update fit. The first
ten updates cover compile and warm-up. A prior guarded C3
preference profile on an older writer reached 98.4% active
and 6.83 GiB process VRAM at 128 candidate roles. Predict
75–95% warm activity, .09–.22 s/update, 9–12.5 GiB VRAM,
and <3.4 GiB peak host anonymous. Useful work is one frozen
read per distinct formula/spelling, a native query encode
per acquisition, and 28 forward/backward updates on 2,304
profile plus 1,280 warm candidate roles. Estimate 18–40
GPU-seconds of useful work against 45–135 lease-seconds
including cold compile, checkpointing and a fixed parent
development read. Remove masked analog positions from
cached decoder memory without changing attention over
valid tokens. Keep the 640-step fit at 1e-5, and run it
only after the actual warm profile meets 75% activity and
stays below 14 GiB. The profile checkpoint is the first
28 updates of the fit.

### 2026-11-26 · CPU pack and untouched parent read

CPU 26970 sealed 2,048 fit queries, 128 development queries,
5,351 physical scans, 16 queries per training batch and eight
candidates per query. The bundle is 76 MiB, with 1,632 queries
having routed analogs and 112 NP-member decoy roles out of
13,056 catalogue-decoy roles (0.86%). This is a test of hard
same-formula and paired supervision with mostly non-NP-member
negative supply. It will not measure the effect of enriching that
supply. The pack used 29.26 CPU-s and 1.04 GB peak anonymous.
Independently verify the realized key union against both the
original writer and outer guards before the GPU job. Budget
.004 CPU-h and .8 GiB anonymous, dominated by reading 76 MiB
and the guarded key tables.

The untouched parent missed the true permutation cap at
.17620 canonical and .13409 PMI, above both prediction bands,
with 246 finite nominated truths out of 500. Right K64 was
.52375 canonical and .48264 PMI (471 finite truths). The full
DB denominator under the same reference reader was .49014
canonical and .43280 PMI. Compare the treatment to these
matched baselines and retain the published .4845 for the
earlier writer read's scope.

CPU 26977 independently verified zero overlap at 8,886 realized
metric keys across both embargoes. The 2,048 fit and 128 development
queries are 21.73% and 28.12% non-Enveda respectively. The exact
formula-plus-token null deduplicates 17,408 candidate roles to
8,888 reads. CPU 26976 passed 15 focused objective, reader and
reducer tests. The broader aligned test grouping in 26971 exceeded
its 103 s shared-host limit after 33 passing cases.

Warm profile 26979 is queued at priority 2 on snapshot
`5afc151c3754` with a 160 s execution cap, 4,300 MiB host
and 12.5 GiB VRAM. The profile uses the independently checked
bundle and its frozen initializer. The full fit and held score
jobs depend on the measured warm gate.

### 2026-11-26 · Separate C3 generation and self-ranking

Read the frozen v4 portfolio with the archived canonical DB-rival
reducer and a separate generated-only canonical rank. Predict that
the archived merge reports .1622/.0608 NP500/clean_z and the
generated-only ranks are at least as high. Reuse the sealed reach
and canonical tapes. CPU budget .03 CPU-h against a .012 CPU-h
rank/IO floor and peak <1.8 GiB against ~1.2 GiB for aligned score
frames. The same reader will compare fixed-pool reranking with
regeneration. Fixed-pool recall is a constant by design and cannot
qualify a generation result.

The first CPU submission for the C3 baseline did not acquire a lease
while mlqd was unreachable. Retry the same read and prediction after
the controller responds. When both input paths are the v4 tape, share
the loaded data and rank arrays.

CPU 26980 reproduced the v4 C3 portfolio baselines in 32 s at
1.34 GB anonymous. Canonical generated-only MRR@25 was .17366 NP500
and .06294 clean_z. The matched read with DB rivals was .16224 and
.06078. Recall@25/100 was .346/.408 and .18428/.26016 respectively.
The original draw budget is 512 per query. Source scopes and paired
intervals are in [v4-c3.json](../../data/tmp/codex_writer_pmi_20261126/v4-c3.json).

### 2026-11-26 · Warm profile passed and continuation prediction

GPU 26979 passed the warm gate at .81254 active (0.8472 CUDA-s
of 1.0427 s, updates 11–28), with 8.87 GiB whole-process VRAM,
8.22 GiB Torch reserved and 2.35 GiB host anonymous. The compacted
decoder context width was 345. The whole cold profiling lease used
111.4 s and 4.5% sampled process activity. The warm measurement
excludes first compile and setup, which dominate that short lease.
Frozen null scoring and query encoding took 13.79 s including
model/bundle setup. The profiled prefix is bound by [profile.json](../../data/tmp/codex_writer_pmi_20261126/run/profile.json).

Parent internal development canonical/frozen-PMI MRR was .97331/.96549.
The 28 updates moved it to .97656/.97917 and moved the measured-peer
margin from 44.44 to 61.31 nats. This parent-exposed, easy 8-way read
does not establish held transfer. Its truth CE moved from .05850
to .05076 nats/target.

Resume the exact first 28 updates and end at fixed update 640.
The analytic warm work from the profile is 28.8 CUDA-s (612 ×
.8472/18). Measured warm wall implies 35.5 s for these updates
before setup. Predict 65–120 lease-s with warm Inductor cache
and scored development, 2.35 GiB anonymous and 8.9 GiB process
VRAM. Declare 3,050 MiB host and 11.1 GiB VRAM from the profiled
peaks. Expect internal frozen-PMI MRR at least .97 and last-step
truth CE no higher than the parent .05850. Transfer predictions
and the 0.10 permutation gate remain those registered above.

### 2026-11-26 · Held score jobs

Continuation 26984 is bound to the successful profile 26979. Run
each read on the standard P128 guarded inputs and the v4 analog
store. Reuse the archived DB candidate stores exactly. Score the
untouched parent and treatment by canonical, live PMI and frozen PMI
where both priors are available. Use the parent’s right-only scores
for top30/analog diagnostics and the separate Kin2 permutation
nominations for the strict gate.

| Read | Matched parent lease / work | Predicted treatment lease and bounds |
| --- | --- | --- |
| NP500 mixed + H1 | 127.4 + 24.8 s | 150–220 s, 2.97 GiB host anon, 2.91 GiB peak VRAM |
| NP500 blind + placebo | 114.5 + 68.2 s | 170–255 s, same memory bound |
| clean_z mixed | 378.9 s | 340–500 s, same memory bound |
| W1 mixed full shelf | 250.2 s | 220–380 s, same memory bound |
| C3 fixed canonical read | 28.5 s, 58,120 roles | 24–45 s, 1.65 GiB host anon, 2.60 GiB VRAM |

The required work is one teacher read per candidate per distinct
evidence view plus one formula-only read. The historical full scorer
used 41.4% sampled process activity, or about 324 useful GPU-s across
its four mixed panels. These are test-inference leases and do not
alter the warm training gate. C3 fixed canonical scores read the
existing emitted identities with no draws. For that read predict
at least +.015 canonical MRR@25 on either full panel and fewer
wrong-evidence false accepts on the separate NP500 permutation gate.
There is no fixed-pool recall change by design.

GPU 26984 completed 640 updates in 56.0 lease-s with 8.84 GiB
process VRAM, 2.02 GiB anonymous and 58.9% activity across the full
lease. The training profile’s warm activity gate passed independently.
The internal development PMI loss moved .24765 → .12501; raw/frozen
MRR moved .97331/.96549 → .97135/.96810. The acquisition gap grew
44.44 → 139.00 nats while truth CE rose .05850 → .09529 nats per
token. Loss fell and the CE prediction failed on these
parent-exposed formulas. The held scores and generation establish
transfer. Scorers 26987–26991 use the sealed step 640. Per-job logs
retain performance summaries for the shared mixed-mode output.

### 2026-11-26 · Matched generation and locked v7 replay

Regenerate the original 512-draw v2 portfolio on NP500 and clean_z.
Retain the exact ordered parent DB seed rosters, T=1, q-batch 32
and the original global slice IDs and RNG seeds. Split decode into
slices 0–3 and 4–7. Share a bound forward seed simulation bank and
reuse repeated identical library contexts. The exact draw axes and
order are checked at assembly. The parent decode used 1,235/1,432 s
for NP500/clean_z under co-residence, with 5.07/5.76 GiB peak VRAM
and 2.67/2.74 GiB peak anon. Predict 530–760 s per NP500 half and
590–850 s per clean_z half, of which older process observations
imply at least about 210/290 GPU-s executing per half. Declare
3,550 MiB host and 6.4/7.2 GiB VRAM from the observed peaks.
The compute floor is one teacher simulation per distinct seed and
the original 64 trajectories per query per slice. CPU assembly
cost floor is a few 60 MiB reads and sequential writes. Budget
.006 CPU-h and <1 GiB anonymous. Report sampled recall and
reranking separately. Based on the measured held-in CE ascent,
predict recall@100 could decrease by .02–.06 absolute despite
the original no-regression target of .01. That correction uses
no held treatment labels.

Replay W1 with the parent-only archived family coefficients,
full-shelf +2q, and the original authorized rank slots. Require
the parent disjoint_1713 score to reproduce .59860596 before
reading the treatment. For NP500-K128 use the fixed W1 coefficients
against E2E v7 and compare on all 500 queries. Neither replay fits
coefficients from new scores. Predict positive W1 disjoint lift
and at least +.01 NP500-K128 over the parent fusion. Budget .04
CPU-h combined, with the 1.37M full-shelf join/reorder and
the two official MRR reductions as the ~.02 CPU-h lower bound.
Predict 1.8 GiB anonymous against ~1 GiB for the exposed arrays.

Four matched regeneration shards are queued as 26999–27002 on
snapshot `1341c7195ff7`. CPU 26997 passed both shard assembly and
archived seed-roster tests. The held-native DB reducer will also
report parent/treatment CIs on the actual analog modes, top30,
and <.30 max Morgan similarity to the original top-four donors.
Any unindexed truth fingerprint is counted explicitly. Predict
the original mixed parent headline .4845 under the original
miss/tie handling, and no loss >.015 versus the parent on
Tani<.30 and on top30. CPU budget .03 CPU-h against about .01
CPU-h for exact joins and 2,000-draw interval reductions,
with <=1.8 GiB anonymous.

The archived W1 replay pointed to a mutable sibling worktree.
CPU 27005 correctly refused its changed allocator hash before
reading scores. The allocator in this branch has the exact
original SHA-256. Retry against that byte-identical file with
the original score prediction and budget.

### 2026-11-26 · Recover the score lanes after contention

GPU 26987 timed out at 255 s late in NP500 top30 while co-resident
with the other panel reads. It had scored 244,416/303,087 top30
spellings at 239 s. GPU 26988 fully published blind and timed out
at 290 s before writing placebo. Preserve the blind tape.
The original mixed job unnecessarily read every permuted DB row.
The retry keeps its full right and top30 reads and reads only
the exact separately nominated K64 permuted rows. This preserves
the primary permutation gate and all 500 denominators. Whole-
bucket treatment permutation MRR is outside this retry’s scope.
Predict 190–290 s mixed plus H1, with the observed >250 s load
as the upper-work anchor before dropping roughly 90% of the
permutation roles. Use a 340 s cap. Read placebo by itself,
with 68.2 s parent and 65–135 s predicted. Use a 170 s cap.
Both keep the existing measured memory/VRAM envelope.

CPU 27009 verified the allocator and stopped on the archived
raw-shelf binary metric-key dtype. Restore the original
byte-preserving cast to strings before joining the alias table.
Retry the same scientific baseline, capped at 2,000 MiB (observed
1.17 GB anon plus room for the uncompleted rank reductions).

CPU 27016 reproduced the parent W1 disjoint_1713 fusion
(.59860596), full-shelf read (.61103470), and raw base (.59446828)
exactly. NP500/H1 retry 27017 and placebo 27018 use snapshot
`09ccf79c07c1`. The fixed C3 canonical scores completed in 26991.
Reduce fixed clean_z first using its already published DB tape.
This is the same preregistered fixed-pool test, with .02 CPU-h
budget and 1.6 GiB predicted anonymous. Reduce the NP500
fixed scores when its DB tape is published.

### 2026-11-26 · Fixed clean_z and measured C3 reservation

CPU 27019 found that frozen PMI improved fixed-pool clean_z
generated-only MRR@25 from .04143 to .05720, +.01578
[+.00604,+.02617]. Live PMI gained +.00981
[+.00158,+.01813]. Conditioned canonical MRR was .06294 → .06159,
-.00135 [-.00858,+.00583]. With DB rivals, frozen PMI gained
+.01593 [+.00633,+.02638], concentrated in z_other
(+.02243) with z_np -.00109. Canonical C3 with DB rivals was
.06078 → .06005. This is a reranking effect on identical draws.
See [fixed-clean-z.json](../../data/tmp/codex_writer_pmi_20261126/fixed-clean-z.json).

Regeneration shard 26999 completed the first four NP500 slices
in 288 s, at 2.43 GiB anonymous and 8.2 GiB process VRAM, above
the 6.4 GiB declaration. It simulated the one shared 1,937-seed
bank in 35.9 s. Sampled GPU activity was 20% under co-residence
and cold startup. The remaining NP500 shard declares 10.3 GiB
from the observed peak. The larger clean_z panel’s two shards
declare 11.2 GiB to cover its extra query memory. No prompts,
budget, or model changes in the existing snapshots.

### 2026-11-26 · Held permutation, fixed NP500 and locked fusion

| Matched read | Parent | Treatment | Delta |
| --- | ---: | ---: | ---: |
| Full NP500 DB canonical | .49014 | .48556 | -.00458 |
| Full NP500 DB live PMI | .43280 | .47920 | +.04640 |
| Full NP500 DB frozen PMI | .43280 | .49802 | +.06522 |
| NP500 table K64 frozen PMI | .48264 | .53362 | +.05098 |
| NP500 table_perm K64 canonical | .17620 | .17314 | -.00306 |
| NP500 table_perm K64 live PMI | .13409 | .16489 | +.03080 |
| NP500 table_perm K64 frozen PMI | .13409 | .17546 | +.04136 |
| NP500-K128 locked v7 fusion | .67012 | .67767 | +.00755 [-.00310,+.01879] |
| W1 disjoint_1713 locked v7 fusion | .59861 | .59665 | -.00196 [-.00715,+.00292] |
| W1 disjoint_1713 full-shelf +2q | .61103 | .60785 | -.00319 |
| Fixed NP500 C3 generated-only canonical | .17366 | .14949 | -.02417 [-.03765,-.01029] |
| Fixed NP500 C3 generated-only frozen PMI | .04432 | .11056 | +.06625 [+.05145,+.08274] |
| Fixed NP500 C3 with DB rivals, frozen PMI | .04146 | .10373 | +.06227 [+.04766,+.07756] |

The strict .10 gate failed for all score forms. Frozen PMI buys
held right-spectrum discrimination and amplifies wrong-spectrum
ranking on this candidate pool. At fixed C3 reach the learned PMI
still trails v4 canonical. Treat the W1 and NP500-v7 fusion intervals
as inconclusive. The exact scopes and receipts are
[held-perm](../../data/tmp/codex_writer_pmi_20261126/held-perm.json),
[held-np500-fusion](../../data/tmp/codex_writer_pmi_20261126/held-np500-fusion.json),
[held-w1-fusion](../../data/tmp/codex_writer_pmi_20261126/held-w1-fusion.json),
and [fixed-np500](../../data/tmp/codex_writer_pmi_20261126/fixed-np500.json).
CPU 27021 stopped on the spectral query table's intentionally absent
SMILES field. Read the original analog builder's truth table for
Tanimoto and retry the same native scope and prediction.

### 2026-11-26 · Native acquisition and chemical controls

CPU 27026 reproduced the original native tie/miss protocol and all
500 NP500 fingerprints. Canonical scores (parent → treatment) were
mixed .48445 → .48032 (paired -.00413 [-.01763,+.00986]),
blind .46960 → .47065, placebo .46891 → .46717, and top30
.47949 → .47386. At Tanimoto <.30 (239 queries) the change was
.37519 → .38315 (+.00796 [-.01090,+.02714]). On clean_z it
was .54976 → .53893 (z_np .31509 → .29791 and z_other .63941 → .63100).
H1's native 105 covered queries scored .14211 → .13709 for
same-formula canonical and .21125 → .20613 for the original +2q
fusion. See [held-native](../../data/tmp/codex_writer_pmi_20261126/held-native.json).

Live truth PMI fell from 7.43 to -25.92 nats on clean_z and
from .09 to -27.54 on H1. Decompose the change into the actual
conditional score and formula-only score on finite common truths.
Also compare the within-query candidate changes from right and
permuted blind reads on the exact perm K64 rows. Predict the
truth deterioration comes primarily from conditional scores
and that some candidate preference transfers to wrong spectra.
Budget .006 CPU-h and .75 GiB anonymous, with an estimated .002
CPU-h and .4 GiB for the selected parquet schemas and centered
covariance.

CPU 27027 decomposed the common-truth shifts. Conditional log p
fell 34.71/49.46/40.39 nats on NP500/clean_z/H1, versus formula-only
decreases of 10.29/16.10/12.76. Of 24,771 scored perm-K64 roles
across 497 queries, query-centered candidate score shifts on right
blind spectra correlated .803 with shifts on permuted spectra.
Formula-only shifts correlated .689 with the permuted shifts. These
results support the explanation that the continuation learned a
large candidate preference shared across acquisition views, and
that correct-spectrum calibration deteriorated beyond the null
change. The correlation does not isolate encoder and decoder
causality. See [score-drift](../../data/tmp/codex_writer_pmi_20261126/score-drift.json).

### 2026-11-26 · Regenerated portfolio post-processing

Keep the queued shards’ per-query 512-draw rail. Assemble the two
ordered halves per panel, then run the released canonicalization and
rescore preparation. Parent CPU 26712 used 66.6 wall-s, 259.4 CPU-s
and 2.63 GiB anonymous on that stage. Use 3,450 MiB and four
workers, with .075 CPU-h predicted and ~.065 CPU-h from construction
of the complete candidate tape as the analytic minimum. Predict
<=2.7 GiB anonymous. Conditional and prior scores on the new
canonical draws require one pass per writer because the frozen
null is the untouched parent’s exact formula-only tape. Each pass
follows the observed 28.5 s fixed-pool lease, with 25–50 s
budgeted against 15–30 seconds of device/packet work, 1.65 GiB
host anon and 2.6 GiB peak process VRAM. The final CPU reduction
uses canonical, live PMI and frozen PMI and reports common
generated-only and DB-rival denominators. Budget .025 CPU-h and
1.7 GiB anonymous against .012 CPU-h and roughly 1.2 GiB for the
matched frames. Transfer and recall predictions above apply.

### 2026-11-26 · Read the completed matched half-portfolios

GPU 27000 and 27002 were cancelled before start. The 512-draw
generation chain 27029–27032 was skipped. The first halves
completed in 26999 and 27001, preserving ordered slices 0–3,
the exact seed menus and 256 draws per query. Compare those
tapes to the untouched parent’s exact first four slices, with
no further GPU work. Report @25, @100 and @256 sampled reach
and sampled conditional MRR@25. This partial-dose result has
a different draw budget from the full release. Predict a
negative recall@100 change on at least one panel, as above.
Parent CPU 26712 canonically processed the same aggregate
number of draws in one 512-draw arm. Budget .075 CPU-h,
2.7 GiB peak anon and 120 wall-s for bounded canonicalization
and paired reduction. The approximate minimum is .065 CPU-h
to canonicalize the completed draws.

CPU 27038 failed at import because a scratch script was invoked by
path. Run the same read as a repository module under the previously
registered cap.

### 2026-11-26 · Parent permutation score components

The scorer disables analog context on the swapped pass. Verify
the archived mixed/control swap tapes agree on the exact permuted
Kin2 K64 support, and price the parent formula-only score on
that same common support. Predict the swap signal survives
removing analogs and its PMI residual remains structured across
isomers. Budget .004 CPU-h and .6 GiB anonymous for the tape joins
and two reductions.

CPU 27040 found bitwise-identical swapped scores under the two
analog-mode labels over 24,771 jointly finite K64 roles. The
control swaps are blind by construction. On that exact permuted
support, formula-only MRR@25 was .17294, raw swapped .17620,
and the swapped-minus-formula-only residual .13409. The residual
retains candidate rank information even without analogs. This
comparison does not by itself attribute the residual to NP
catalogue membership. See [parent-perm-components](../../data/tmp/codex_writer_pmi_20261126/parent-perm-components.json).

The fit already paired copy-disjoint same-ion and same-formula
acquisitions, including both directions of each spectrum contrast.
The matched held-in gap rose from 44.44 to 139.00 nats, but the
external swapped PMI gate worsened. Drawing-only shifts cancel
in the paired loss; the register's listwise term still has only
0.86% NP-member decoy roles. The observed result is specific to
this objective and cohort. A matched NP rival arm remains distinct.
The [ancestry audit](2026-11-24_iso-unified_lists-s3-ancestry.md)
gives an existing direct-parent switch route. The legacy
`switch1` key and original z veto alone do not certify writer
outer and series exclusions.

### 2026-11-26 · Matched 256-draw generation result

CPU 27039 finished in 59 s at 2.46 GiB peak anonymous. The
ordered seed menus matched both parent panels and both regenerated
tapes covered original slices 0–3. Sample ranks use the original
canonicalization and metric-key read.

| Panel | Recall@25, parent → treatment | Recall@100, parent → treatment | Recall@256, parent → treatment | Sample conditional MRR@25, parent → treatment |
| --- | --- | --- | --- | --- |
| NP500 (500) | .3260 → .1920 | .3540 → .1960 | .3540 → .1960 | .17314 → .12567 |
| clean_z (738) | .17480 → .10569 | .23848 → .10569 | .24119 → .10569 | .06611 → .05566 |
| z_np (204) | .09314 → .05392 | .10784 → .05392 | .10784 → .05392 | .03770 → .02273 |
| z_other (534) | .20599 → .12547 | .28839 → .12547 | .29213 → .12547 | .07696 → .06824 |

Recall@100 fell .1580 [-.1920,-.1280] on NP500 and
.13279 [-.15718,-.10705] on clean_z. The fixed-pool PMI gains
therefore coexist with a large loss in sampled discovery at
the completed matched budget. The 512-draw generation comparison
has no treatment result. See [regenerated-256](../../data/tmp/codex_writer_pmi_20261126/regenerated-256.json).

### 2026-11-26 · Restore the full regeneration after lead instruction

Requeue only global slices 4–7 and the skipped reduction chain.
Keep the exact same frozen decode snapshot and cached seed banks.
The completed first halves are inputs. The 256-draw losses motivate
a negative 512-draw recall prediction on both panels, without
assuming the same absolute loss. Use the already registered
runtime and memory bounds, including the revised 10.3 and
11.2 GiB admission declarations from observed first-half peaks.

### 2026-11-26 · Stop the full regeneration retries

Both replacement tails (27044 and 27045) were cancelled before
start. Their assembly and read dependants 27046–27049 skipped.
The matched 256-draw diagnostic above is the final regeneration
evidence for this arm. The full 512-draw estimate is unmeasured.
