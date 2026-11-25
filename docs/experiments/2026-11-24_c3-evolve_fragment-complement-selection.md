---
date: 2026-11-24
line: c3-evolve
arm: fragment-complement-selection
status: completed
result: "gate missed. Two-round unranked clean-z support 15/204 z_np and 97/534 z_other versus 12/204 and 78/534 for the previous beam. Round-one np500 support 175/500 versus 148/500. First-round guarded clean-z delta MRR@25 versus direct −.00007 z_np and +.00243 z_other."
topics: generation, editsearch-guided, c3-absent-truth, np-chemistry, shortcut-leakage
---

## 2026-11-24 · Formula-exact fragment complement selection

The [previous beam](2026-11-24_c3-search_switch-guided-beam.md) retains only 12/204 z_np truths after
nomination even though the exact two-edit plus direct audit supports 68. All 46 one-edit witness
queries have an eligible parent, so a larger verifier cannot rescue that slate. The [old crossover
census](2026-11-20_writer_absent-truth-system-reach-ceiling-independent.md) found .279 exact reach
against .180 for direct writing across 1,424 queries. The [fixed donor-cap crossover
read](2026-11-22_gen_crossover-read-at-donor-cap-512.md) gained .010 MRR from 35 new keys and lost
.011 on incumbent keys. Its large batches of near-isomer decoys make reach alone insufficient.
[Stage 2 registration](2026-11-24_gemini_isoformer-stage2-fragbind-rebal.md) motivates the independent
np500 verifier. Its catalogue ranking and the C3 result measure different decisions.

### Frozen panels and scores

Reuse the signed C3 204 z_np, 534 z_other and 500 np500 bags at their observed formulas. Reuse the
exact key, held-series and reference-copy vetoes, including the six quarantined acquisitions and the
single empty bag retained in the denominator. The DB plus unguided writer slate is the normalization
anchor. The direct control adds the sealed guided writer lane. The crossover arm adds to that same
direct control. Compare it with the previous two-round beam plus guided/selected rewrite, with common
verification, and record stage-wise nomination counts. The writer-analog donor archives may enter only
if their fit, selection and physical donor scans satisfy this same embargo.

On clean_z use the existing guarded switch joint, cuts-only forward and lossless writer PMI checkpoint
bindings. On np500 substitute the frozen IsoFormer Stage 2 epoch-one score for switch. Fix its
comparative context for every scored row to the same top-32 DB plus unguided writer anchors by the
archived clean verifier. Standardize each of the three heads by the fixed query anchor's mean and
standard deviation, and add them with equal weights. A held-out label does not select a scorer,
weight, checkpoint, attachment, or continuation parent. Use the common heads when rescoring both
the old and evolved candidate memberships.

### Search and predictions before evaluation

Enumerate reusable typed bridge fragments once for admitted unique parent drawings. Index by elemental
counts and search exact complements lazily, using fragment mass evidence and parent rank to order legal
two-parent joins and three-parent assemblies with a two-port middle fragment. Deduplicate end-of-round
drawings by the exact metric-equivalence check. Allow at most 96 final nominations/query/round and
24 seed draws/source with a broad donor pool in round one. In round two retain up to 12 guarded,
Tanimoto-diverse high-scoring offspring and a smaller fixed seed pool to preserve exploration.
Model scores are provenance-free. The proposer can use within-lane parent rank to spend candidates
across chemically distinct donors. Read round one and both rounds at matched maximum budgets.

Predict untruncated exact reach from the full evolved slate of .14–.24 on z_np, .20–.32 on z_other
and .30–.46 on np500. The effect can be smaller than the old large-budget crossover result if the
formula menu's attachment ambiguity dominates. Predict positive common-score MRR delta on np500
and z_other, with a wide interval around a modest z_np effect. Report exact issued Reach@25/100,
expected-tie MRR@25, paired intervals against direct and incumbent controls, and incumbent-displacement
cost. Count the registered one-step witness queries whose truth was emitted by the new proposer.
Promotion requires the brief's .15/.28/.35 Reach@25 targets and positive paired MRR at all panels.

### Initial compute budget

At most 118,848 nominations before equivalence per round, plus the fixed archived control. The
structural minimum is one cache lookup or decomposition per distinct admitted parent, one formula index
lookup per distinct emitted piece, and one drawing assembly per attempted nomination, with batches
limited by matched complementary formulas. The first CPU arm expects .20–.60 CPU-h for caching,
formula search, assembly and exact collisions (working floor .16 CPU-h) and 2.8 GiB peak anon (floor .9).
The cost of elite keying and pair preparation is registered before their lease. No GPU during
decomposition, structural search or metric-key certification.

Reuse archived guarded scalar scores for unchanged drawings. Price GPU stages by the new
candidate/acquisition rows and native batch shapes. The prior forward job spent 587 s over 315,916 rows
on the generic reader, with 144 s memory-full. Avoid re-reading its archived candidates. IsoFormer
replays must bind to the np500 rosters and process bounded fitted shards, with a measured per-shard
memory and time declaration below the 20-minute hard cap.

### Processed-copy and reference binding

The conditioned writer's donor store excludes the 14,991 held identity keys. Its active donor archives
contain at least one C3-blocked physical scan for two clean-z and four np500 questions, with 414 blocked
scans across 161 otherwise admitted donor molecules in the backing store. The np500 conditioned decode
archives also stop at their metadata. Use the sealed unguided and guided lossless draws and leave the
conditioned checkpoint outside these runs until its fit and inference donor scans are certified.

CPU reference binding validates the signed seed and acquisition files, reads the previous scalar score
tables and freezes the direct, incumbent and fixed 32-anchor rosters. Forecast 12–25 CPU-s (floor 9 CPU-s
for metadata and compact per-query joins), .85 GiB peak anonymous (floor .40), and zero GPU. The primary
seed labelling and proposal paths do not read the truth table. Structural and ranking reads do so only
after candidates have been sealed.

### 2026-11-24 · Freeze the registered first round

The completed seed audit gives five affected np500 donor lists. The reference job 25174 froze
306,925 incumbent and direct rows with their original scalar scores and separate np500 anchors.
It completed in 3 lease-s at .57 GiB peak anonymous memory. The guarded parent source pool includes
exact-delta and unrestricted library hits plus signed DB and both lossless writer lanes. The new
cache holds exact-drawing bridge records, including sparse bond orders, oriented fragment masks,
attachment atoms, and compositions. See the [seed receipt](../../data/tmp/c3_evolve_20261124/seeds.json).

Run full-population round one and the separately labelled structural comparison in the same CPU job.
The labelled read costs under 25 CPU-s (floor 8 for column reads, exact candidate/truth alias checks,
and paired query counts) with .95 GiB expected peak anonymous memory (floor .40). The first search
remains at most 96 nominations per query. No GPU.

### 2026-11-24 · First-round support and verifier admissions

Job 25176 completed the full first round using 650 CPU-s and 2.23 GiB peak anonymous memory in the
proposal scope. The bridge decomposition store occupies 30 MiB after this round. It emitted 109,683
exact-formula candidates after identity deduplication. The two controls keep every query.

| Panel | Direct | Previous complete beam | Direct + crossover round 1 | New exact keys | One-step witnesses emitted |
|---|---:|---:|---:|---:|---:|
| z_np | 11/204 | 12/204 | 14/204 | 3 | 2/46 |
| z_other | 69/534 | 78/534 | 88/534 | 19 | 9/97 |
| np500 | 110/500 | 148/500 | 175/500 | 65 | 48/216 |

This is exact support before ranking. Median nominations are 90, 92, and 90 per query, respectively.
Report the support independently of scorer outcomes. The z_np first-round improvement is two queries
over the fully accumulated predecessor. The next round tests whether selective parents widen that gap.
[Structural comparison](../../data/tmp/c3_evolve_20261124/support_round1/read.json).

Use the new rows only for the pointwise scorers. The np500 fixed-context replay includes the original
comparison rows and round-one offspring in the same preparation, with four query-wise balanced shards.
Round two uses only new rows and the same baseline anchor members for IsoFormer. The program prices the
following operations before submission. CPU preparation has zero GPU work.

| Stage | Expected work and minimum | Expected peak anonymous and minimum | Device declaration |
|---|---|---|---|
| Stage binding, per round | 8–20 CPU-s, floor 5 | .8 GiB, floor .4 | CPU |
| Writer/forward structure pack and inverse pair pack | 250–500 CPU-s combined, floor 160 | 3.4 GiB, floor 1.2 | CPU |
| IsoFormer pack, per shard | 30–100 CPU-s, floor 20 | 2.8 GiB, floor 1.2 | CPU |
| Switch scoring, clean_z per round | 12–28 useful GPU-s, floor 10, one native pair stream | 2.5 GiB, floor 1.4 | 7.5 GiB |
| Guarded cut-forward, per round | 27–60 useful GPU-s, floor 20, new acquisition rows only | 3.0 GiB, floor 1.5 | 5 GiB |
| Lossless writer, per round | 20–45 useful GPU-s, floor 15, canonical and formula-only passes | 2.0 GiB, floor 1.0 | 4 GiB |
| Fixed-context IsoFormer, per shard | 22–58 useful GPU-s, floor 17 for kinetic counts and fitted 64-row reads | 4.2 GiB, floor 2.0 | 17 GiB |
| Scorer joins and paired metrics, per read | 10–30 CPU-s, floor 8 | 1.0 GiB, floor .5 | CPU |
| Elite keying and round two nomination | .20–.52 CPU-h, floor .15 | 3.2 GiB, floor 1.1 | CPU |

The earlier 24,787-cell native IsoFormer read used 65.4 lease-s, with 15 GiB peak VRAM at two units.
This replay uses one unit and fixed 32-anchor contexts. The first shard's lease includes kinetic count
shape fitting and compilation. Use measured peak and timing before widening any declaration. Every
GPU attempt is capped below twenty minutes and submitted at priority 2.

Read the exact two-parent mechanical opportunity at the unchanged seed cap. Intersect each measured
truth's rooted cut signatures with fixed donor slices of complementary formulas, enforce distinct
allowed parent keys, and rebuild only witness routes for exact metric-key confirmation. The
truth decomposition is ephemeral. The result is a lower bound for the observed neutral Kekulé drawing
and one bridge. Other tautomers, alternative Kekulé drawings and three-parent routes are outside this
diagnostic. Predict more opportunities than the emitted round-one hits, especially for z_np, if the
nomination gap persists. Forecast .035–.09 CPU-h (floor .025 for the frozen keyed bridge lookups)
and 1.4 GiB peak anonymous (floor .55), four CPUs with 3 GiB reserved, zero GPU.

### 2026-11-24 · Bridge witness diagnosis and fixed fallback

Job 25186 used 54.7 CPU-s and 1.05 GiB peak anonymous. Under the exact observed-drawing two-parent
bridge grammar, z_np has 13 confirmed witnesses, of which six are outside the direct slate. Crossover
retains three of those six. The matched rows for z_other and np500 are 83/31/16 and 153/86/55
(confirmed / outside direct / outside direct and nominated). Of the 46 earlier one-edit z_np witness
queries, this single-bridge multi-parent grammar supports ten and the crossover slate retains two.
The current donor pool supplies few new two-parent bridge answers to z_np. Search order loses part
of that available support as well. This diagnostic does not count the three-parent grammar and does
not upper-bound broader donor or tautomer support.
[Bridge witness receipt](../../data/tmp/c3_evolve_20261124/witness_round1/audit.json).

Independent verification caught four nonempty queries without query-specific base anchors. For any
missing normalization head, use the fixed pool of baseline rows from that panel for its moments, with
an uncentered unit-scale default if the whole panel lacks support. This keeps adding candidates from
changing the fallback scale. The sole np500 query without anchor members uses the model's native
self context. All score receipts bind the frozen anchor source, and the paired output explicitly
compares with the direct guide and the previous beam.

Job 25182 passed all 45 cases in the focused pre-fallback suite. CUDA visibility was disabled in the
CPU fixture job, because the existing optimizer test's TorchDynamo setup queries the device RNG when
it sees a GPU. No CUDA work was used in those tests. The later fallback and witness tests are checked
separately.

The common pointwise input contains 108,094 previously unscored rows. The four np500 IsoFormer shards
contain 165,508 unique rows across all 500 bags and 15,893 fixed anchor members. Pointwise replay jobs
25191, 25192 and 25193 have all succeeded. For the first IsoFormer shard, use 15.5 GiB VRAM based on the
prior 15.0 GiB measured two-unit reader and this replay's one-unit cap. Retain the 6 GiB host cap,
native workload and checkpoint. Use its measured peak to price the other queued shards.

Read a clean-z-only ranked diagnostic from the completed first-round pointwise scores while the np500
IsoFormer leases wait for admission. Its candidate membership and 738 queries are unchanged. Expected
CPU work under 20 seconds (floor 8 for the frozen columns, exact aliases and per-query reductions),
working peak .9 GiB (floor .5), and zero GPU.

The clean-z read (25215) gives z_np Reach@25 .0539, Reach@100 .0686 and MRR .02293 for direct +
round one, versus the direct slate's .0539/.0539/.02300. The paired MRR delta is −.00007
[−.00381, +.00440]. On z_other the corresponding .1386/.1648/.03693 improves over
.1161/.1292/.03450, delta +.00243 [−.00140, +.00747]. The previously completed beam has MRR
.02172 on z_np and .03494 on z_other under the same clean-z heads.
[Clean-z first-round ranks](../../data/tmp/c3_evolve_20261124/read_round1_clean_z/read.json).

Start clean-z round two independently because its switch, writer, and forward heads are complete.
The clean and np500 parent choices are query-local and their normalization references are panel-local,
so this reordering preserves the registered comparison. Join the two sealed proposal shards after
the np500 continuation. For the 738 clean-z queries expect .13–.33 CPU-h (floor .10 for shortlisted
exact keys, fingerprints, bridge lookups and issued products), 2.8 GiB peak anonymous (floor 1.0).
The 500-query np500 job uses .09–.23 CPU-h (floor .07) and 2.5 GiB peak anonymous (floor .8).
Combining shards is under 12 CPU-s (floor 5), .8 GiB peak anon (floor .4). All three use zero GPU.

The clean-z continuation job 25219 issued 65,931 exact-formula rows with 1,688 CPU-s and
1.93 GiB peak anonymous. Keying the elite shortlists dominated the measured CPU budget. The
proposal workers used 132 CPU-s. Read the cumulative exact clean-z ceiling before new rows are
scored, keeping the same 738 denominators. Use under 20 CPU-s (floor 8 for the fixed roster,
drawings and identity comparisons), .9 GiB peak anonymous (floor .5) and zero GPU.

The clean-z forward, writer and switch jobs can score those sealed rows independently of np500.
Pointwise scoring is query-local and its original reader already flushes each panel independently.
Run the clean-z jobs now and reuse their results in the joined read. Combined CPU pointwise prep
for the 65,931 rows expects 170–330 CPU-s (floor 110), 2.8 GiB peak anonymous (floor 1.1), and zero
GPU. Reuse the registered pointwise lease limits. Expect clean-z forward at 90–170 lease-s with
24–40 useful GPU-s, writer at 17–32 lease-s with 9–16 useful GPU-s, and switch at 12–25 lease-s
with 8–13 useful GPU-s. These jobs score each drawing/acquisition once for each eligible head, then
reuse the same fixed score gauge. Plan up to .36 CPU-h for the np500 continuation after measuring
the high keying cost on clean-z. Use the same scoring joins and paired metrics allocation as round one.

Job 25224 measured cumulative clean-z exact support of 15/204 z_np and 97/534 z_other, up from
14 and 88 after round one. The matched predecessor has 12 and 78. The new slate contains a median
of 180 and 184 evolved nominations per query, versus 152 and 157 for the predecessor's combined
edit and masked-rewrite rows. Both search lanes used caps of 96 per main round. The legacy edit
search also permitted intermediate off-formula rows and a separate masked-rewrite allowance. The
observed structural ceilings of .0735 and .1816 already rule out the registered .15 and .28
Reach@25 promotion thresholds for this two-round grammar. Round two retains the same 2/46 z_np
one-step witnesses and raises z_other witness survival from 9/97 to 12/97.
[Cumulative clean-z exact support](../../data/tmp/c3_evolve_20261124/support_round2_clean_z/read.json).

### 2026-11-24 · Decision

The lead stopped the rest of the benchmark after the two clean-z structural ceilings ruled out the
promotion gate. IsoFormer jobs 25197, 25201, 25203 and 25211 and the clean-z continuation verifiers
25244, 25245 and 25247 were cancelled before GPU admission. Round-two issued ranks and any np500
IsoFormer metrics remain unmeasured. The first-round clean-z comparison above is the ranked result.
The first-round switch, cut-forward and writer leases used 14.1, 235.5 and 35.0 wall-s and peaked at
5.71, 3.85 and 2.47 GiB VRAM. Job-attributed GPU busy was 8.9%, 8.5% and 30.6%, respectively, below
the compute target. The cut-forward lease saw 48.1 seconds of memory-full pressure.

Both candidate supply and nomination order bind this implementation. On z_np, the observed-drawing
one-bridge audit certifies six truths outside the direct slate and the first round retains three of them.
The higher unrestricted one-step witness count measures a different edit grammar. The 96-drawing cap,
same-formula constraints and guarded controls were enforced. The archived writer-analog donors were
ineligible under the processed-copy evidence. Keep the engine and signed diagnostic as a research
comparison; the benchmark supplies no deployable winner.
