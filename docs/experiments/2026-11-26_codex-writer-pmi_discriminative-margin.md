---
date: 2026-11-26
line: codex-writer-pmi
arm: discriminative-margin
status: running
result: "Sealed 2,048 fit + 128 development queries with 0 of 8,886 metric keys in either embargo; untouched v4 NP500 table_perm .17620 canonical and .13409 PMI versus .10 gate. Treatment profile and held reads pending."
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
