---
date: 2026-11-25
line: c3-iterate
arm: verifier-preference
status: running
result: "All four fit and shuffled controls completed 400 updates. On 64 fit-development bags DPO loss is .64682 vs .70276 shuffled and RWR 1.50123 vs 1.51394. Held draw comparison pending."
topics: generation, writer, c3-absent-truth, shortcut-leakage
---

## Offline verifier feedback in a separate guarded fit cohort

The [guarded parent diagnostic](2026-11-24_c3-iterate_guarded-feedback.md)
supports measuring whether the writer can use stronger parents. The
[earlier fitted rival exposure probe](2026-11-20_legacy_t-b-outer-reader-exposure-and-matched-spectrum-controls-cpu.md)
shows that a verifier may prefer examples it saw in training. Prepare a
stationary offline preference experiment first. Generated-policy training
and on-policy RL require a separate fit-rollout protocol.

Use distinct measured fit owners with verified ROLE_TRAIN spectra, excluding
all signed C3 outer identities, held series and processed acquisition
components. Verify candidate and donor keys as well as their physical scans.
Begin with the guarded fit menu and the frozen Omni/forward reward across
same-formula candidates. Keep identical candidates, queries and rewards for
RWR and DPO. Fit-only data may overlap the verifier's fit. Treat this as a
source of reward bias and check a matched within-query reward shuffle.
A fit-only development split must be disjoint in owner and acquisition
components. Commit the optimizer budget before opening held labels. The
held test samples a fresh checkpoint lineage at equal draw count.

Use one canonical conditional token score including EOS, without padding.
RWR forms Boltzmann weights from same-query verifier advantages and optimizes
weighted likelihood with equal bag weights. DPO chooses a higher/lower
ranked same-query pair, compares their policy log probability difference
against the frozen writer's, and weights bags equally. Cache the initial
reference read once per exact prompt/candidate/configuration. Freeze the
encoder in the first adapter arm so measured context representations and
formula evidence are fixed. Train the decoder and its context-attention
weights from the admitted writer. Record complete optimizer state and reference
binding for exact resume. Compare against untouched input and permuted reward
fits. Drop groups with no reward separation for preference comparisons.

Predict a positive fit reward shift and a small or zero gain in raw z_np reach.
Advance only on positive held lift against the reward permutation and original
writer with no copying-rate rise. Report Tanimoto/deduplication statistics,
held reach and MRR, reward gain and likelihood drift from the frozen writer.
Require a representative packed GPU profile before any sustained fit.
CPU staging floor is one existing identity and scan join with one writer
context per fit bag and one deterministic candidate spelling read for each
eligible candidate. Target .03–.15 CPU-h and <1.5 GiB anon initially for a
bounded 256–512 bag immutable shard, four workers max. Price GPU training
after the admitted checkpoint and exact resident shape are available.

### 2026-11-25 · Fit source admission before the writer release

Audit the existing Stage 3 fit menus against v4's signed carrier bank and the
guarded pack's ROLE_TRAIN overlay. Enforce joint exact key, acquisition-copy
component and owner checks. Count native same-formula query support and v4 donor
availability. No checkpoint, tokenization, rewards or held labels are needed.
Predict at least 512 fit bags with at least two reviewed same-formula rows.
This CPU source audit has a 2 CPU-s and .15 GiB anon minimum for metadata joins.
Forecast ≤15 CPU-s and .8 GiB anon. Reserve two CPUs, 2 GiB and zero VRAM.

Job 25528 admitted **19,024 distinct fit bags and owners** with native
same-formula choices against 78,620 excluded metric keys and 1,676,302 eligible
physical fit acquisitions. Raw v4 neighbors are available for 19,021 of the
admitted bags before per-donor exact key and copy rejection. The check ran
3 lease-s at .12 GiB peak anonymous memory.
[Source audit](../../data/tmp/c3_iterate_20261125/preference-source-audit/audit.json).

After writer admission, freeze a 512-bag shard with at most 12,288 candidate
drawings, then score the exact fit slate with the independent verifier. Reject
nonfinite reward rows from the trainer and require at least two distinct
finite rewards in each retained query, identically across RWR, DPO and placebo.
Use the actual singleton and donor attrition counts to interpret the result.
The source audit measured availability, before candidate tokenization,
per-donor filtering, reward attachment, or neural updates.

Reserve one eighth of the immutable fit copy-component groups for a development
diagnostic before score attachment. Transitive physical copy links stay together,
and owners are unique. Optimize neither objective on those rows. Keep the
development rewards unchanged in the shuffle control. Read one final
reference-relative preference loss and canonical logp drift on this split,
with no development selection of epochs or parameters.

### 2026-11-25 · Registered launch and throughput gate

Start the offline comparison after measured-only writer job 25579 and its signed
release. Use 512 queries, at most 24 distinct native candidates per query and
one shared fit cohort. Freeze two 400-update decoder-only fits with AdamW at
1e-5. RWR uses temperature 1 and DPO uses beta .1 with a zero minimum reward
margin. Each has a matched 400-update within-query shuffled control with the
same batch plan. Publish no held conclusion from the first 50 updates.

Start both real-reward fits with a 50-update resumable profile. Use CUDA activity
union over updates 11–50 and the measured steady wall interval to gate further
GPU time at .80 busy. Reuse the same frozen writer likelihoods across both
objectives and both controls. Stop a branch at its profiling boundary if it
misses the gate. Record compilation and startup separately from the steady
profile. No synthetic data or held label enters this fit.

For the 512-bag cohort forecast .03–.15 CPU-h and 1.0–2.0 GiB anon
(minimum .02 CPU-h and .45 GiB), reserving 3 GiB with up to four CPUs.
The verifier sees at most 12,288 exact graph rows. At two readable acquisitions
per query the working budget is approximately 24,600 graph-acquisition pairs.
Approximate the count path from one native shape and row read per pair. Forecast
15–100 CPU-s for native packing (floor 7 CPU-s), .65–2.5 GiB anon (floor .45),
and reserve 4 GiB. The native reward read needs one count and one score for each
physical pair. Expect 8–45 useful GPU-s (floor 6), peak 5–8.8 GiB VRAM
(floor 3) and 1.8–3.9 GiB anon (floor 1.2). Reserve 11 GiB and 5 GiB
respectively. The attachment pass needs a single joined read and compact
resident write. Expect 6–35 CPU-s (floor 3), .55–1.9 GiB anon (floor .4),
and reserve 3 GiB.

On the resident batch shape of 128 candidate spellings and up to 162 tokens,
eight d=512 decoder blocks spend at most about 4.2 dense TF per backward
update plus attention. The dense portion alone costs about 1 GPU-s at 50
updates and 8 GPU-s at 400 updates on the 5090. Forecast 2–16 useful GPU-s
at 50 and 12–125 at 400, with startup and one resume outside those numbers.
Forecast 2.2–3.9 GiB peak anon (minimum 1.4) and 4.5–8.8 GiB peak VRAM
(minimum 3.6). Reserve 5 GiB host and 11 GiB device, with three granted
CPUs. Set per-GPU-attempt ceilings below 18 minutes. The actual comparison
reports fill, fit-development diagnostics, and process scope peaks.

## 2026-11-25 · Rebind the clean writer release

The full V3 physical-copy closure replaced the earlier measured-only writer
fit. The [matched round controller](2026-11-25_c3-iterate_matched-rounds.md) now
follows terminal job 25966 and checks the rebuilt fit and carrier digests before
starting fit-only reward packing. The registered objectives, matched controls,
profile gate, compute budgets and late-read rules still apply.

### 2026-11-25 · Final release and fit/development copy closure

Writer 25966 completed and the producer signed step 12,000. The preference
stage now unions the older ISO-RAG containment copies with the exact V3
copy components named in the writer fit guard. Recompute the held-root
veto over the combined components before partitioning the fit and
development queries. Carry that proof from the fit stage into reward
attachment. This closes the fit/development transitive-copy gap.
Keep the registered 512 bags, 24-candidate maximum and objective profile
gates. Predict the extra guard still provides at least 512 informative
bags. The required union is one connected-component read and one
projection of the non-identity edges. Allow up to 20 more CPU-s and
.5 GiB peak anonymous over the existing CPU estimate, within the same cap.

CPU 26391 halted before staging. The signed writer release names the
umbrella C3 manifest while the physical guards and ISO-RAG roster bind its
nested panel receipt. Resolve and verify the nested receipt explicitly
before applying the V3 closure, then retry the same CPU stage.

CPU 26393 froze 512 distinct fit-derived bags, including 448 training
and 64 development copy components, and 12,085 native candidate
drawings. All bags have guarded donor context and no component crosses
the split. It used 11 lease-s and 1.19 GB peak anonymous. CPU 26395
built 31,756 distinct physical pairs with 1,340 acquisitions, and GPU
26396 took the fit-only verifier reward stage.
[Fit cohort](../../data/tmp/c3_iterate_20261125/dispatch/preference/cohort/fit-cohort.json)
· [Verifier geometry](../../data/tmp/c3_iterate_20261125/dispatch/preference/verifier/stage.json).

### 2026-11-25 · Sealed rewards and attached native fit rows

GPU 26396 sealed the independent Omni/cut rewards. It used
190.3 lease-s, 167.2 CPU-s, 3.88 GiB peak anonymous, 4.76 GiB
process VRAM and .085 lease-average activity. This is a slow
native preparation and read, with the training utilization
gate evaluated separately. CPU 26465 attached all 12,085
finite rewards and all 512 guarded parent contexts in 7.09
scoped CPU-s and .53 GiB anonymous. Each bag has unequal
candidate rewards. The 448 training and 64 development
copy components stayed disjoint. Profile 26466 starts
the registered 50-update RWR arm from this resident pack.
[Reward receipt](../../data/tmp/c3_iterate_20261125/dispatch/preference/rewards/scores.json)
· [Attached fit pack](../../data/tmp/c3_iterate_20261125/dispatch/preference/pack/pack.json).

### 2026-11-25 · RWR profile passed the training activity gate

RWR 26466 completed 50 updates. CUDA activity union on
updates 11–50 was 4.713 of 4.809 seconds (.9801) and
candidate minibatch fill was .9292. The full profiling
lease used 57 s, 2.59 GiB peak anonymous and 6.8 GiB
process VRAM including cold setup and save. This qualifies
the RWR training step only. The matched DPO profile is
26485 on the same fit/development split. Neither profile
opens held labels or establishes held conversion.
[RWR profile](../../data/tmp/c3_iterate_20261125/dispatch/preference/jobs/rwr-profile.json).

### 2026-11-25 · DPO profile passed

DPO 26485 completed 50 updates and reached .9836 CUDA
activity (3.152 of 3.204 seconds over updates 11–50).
Candidate minibatch fill remained .9292. Peak process
VRAM was 6.8 GiB. Both matched objective speed gates have
passed and the controller queued full RWR 26511. This is
a fit-stage measurement with held conversion still pending.
[DPO profile](../../data/tmp/c3_iterate_20261125/dispatch/preference/jobs/dpo-profile.json).

### 2026-11-25 · RWR fit completed

GPU 26511 resumed the profiled RWR fit at update 50 and
sealed update 400. It used 25 lease-s and 6.8 GiB process
VRAM. The untouched and shuffled controls remain necessary
for interpretation. The same controller queued shuffled
RWR 26548.

### 2026-11-25 · Preference training reservations from measured peak

The two 50-update profiles and full RWR measured a maximum
6.83 GiB whole-process VRAM on the same resident batch shape.
Set the queued shuffled control 26548 and the training
runner defaults to 8.6 GiB, rounding the measured 25%
margin up. Keep the model, pack, step counts, CPU caps and
separate verifier reservation fixed.

### 2026-11-25 · All four fit arms sealed

Jobs 26511, 26548, 26568 and 26570 sealed the real and
shuffled RWR and DPO endpoints at update 400. All three
later jobs peaked near 6.8 GiB process VRAM. The diagnostics
below use the same 64 fit-development bags and the same
reference-relative DPO loss for all arms, including RWR.

| Fit | Development preference loss | Mean conditional logp change |
| --- | ---: | ---: |
| RWR | 1.50123 | +28.83230 |
| RWR shuffled | 1.51394 | +28.87414 |
| DPO | .64682 | −31.50850 |
| DPO shuffled | .70276 | −6.55454 |

DPO learned a stronger fit-development reward ordering
than the shuffled control, with a larger conditional
likelihood shift. These checkpoints have no held draw
comparison yet, so the registered promotion gate remains
unread.
[Fit outputs](../../data/tmp/c3_iterate_20261125/dispatch/preference/).
