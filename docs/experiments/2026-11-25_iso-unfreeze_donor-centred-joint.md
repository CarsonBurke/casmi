---
date: 2026-11-25
line: iso-unfreeze
arm: donor-centred-joint
status: completed
result: "Donor-centred top-GNN misses NP500 promotion at 3,423 paired updates: .59055→.56835 MRR@25 (Δ−.02220 [−.03837,−.00574]), wrong .11715, residual rho .214 and kinetic acquisition contrast Δ−.02862."
topics: omni, architecture, training-recipe, shortcut-leakage, eval-protocol
code: src/casmi/isoformer/train_s3.py
---

## 2026-11-25 · Donor-centred backbone intervention

The fixed [singleton A/B](2026-11-24_iso-unfreeze_joint-kinetic-axial.md) found
weighted kinetic gains (+.01479 right and +.00439 wrong on NP500) alongside
a residual loss (−.01071 right), a +.00152 combined point change, and .693
right–wrong residual correlation. Challenge the kinetic gain in the unified
co-trainer. Each update uses one same-formula donor-centred Stage 2 batch
with CE, QCE and off-diagonal gauge and one native Stage 3 candidate bag batch.
Both arms use residual-only auxiliary weight .5 inside both routes, the same
signed copied-acquisition veto, random axial initialization, and the clean
Omni-NP V2 final EMA. The treatment opens the last two molecule GNN blocks
and the kinetic and emission heads at .15× learning rate with .001 L2-SP
and native activation checkpointing. Fit and score equal optimizer budgets
and issue the averaged axial and kinetic parameters together.

The accepted causal comparison requires the same physical Stage 2 and Stage 3
batch sequences in both arms, including resume. Start from
`runs/omni/omni-np/v2-clean/ema_9627.pt` with SHA-256 `f07f0c89…`, backed
by the [copy-closed V2 receipt](2026-11-24_omni-np_v2-clean-restart.md).
Use the copied-acquisition-closed S2 members and counted edge basis from
`data/tmp/omni_np_v2_20261124/clean-coverage/`, the signed independent
rival lists, and the strict Stage 3 bag roster with
`fit-input/blocked-fit-bags.parquet`. The baseline V2-weight profile using
old S2 donor membership can inform capacity but cannot certify this fit.
Avoid the legacy Stage 2 warm-start. Keep evidence features and any sidecar
identical, or disable both for the first direct co-training comparison.
Bind plan geometry, exact inputs and ABI before fitting or resuming.

**Prediction.** Expect NP500 total gain +.005 to +.025, stronger on ≥.8
near-isomers, with the isolated right-minus-wrong kinetic gain positive.
Expect the new residual objective and donor-centred pressure to reduce
permutation dependence relative to the singleton recipe. Clear the prior
promotion gate of +.02 combined MRR@25, wrong-spectrum total ≤.11 and
residual Spearman <.15, with H1 and W1 held checks and conditional clean-z.
Use the fixed signed candidate roster and paired family intervals. The
wrong-spectrum and acquisition-copy exclusions are binding regardless of rank.

**CPU tests before staging.** Exercise native optimizer grouping, exact
zero-step and resumed EMA overlay, deterministic candidate order under
permuted input rows, edge-overflow and fixed-update endpoint contracts.
Forecast 8–30 CPU-s (floor 5), ≤1.2 GiB peak anon (floor .55), two CPU
slots, 2 GiB cap, and zero GPU. CPU geometry and the matched BF16 run
require separate forecasts and exact plan witnesses before admission.

### CPU plan and exact coverage before CUDA

Fix one comparison budget of 3,423 optimizer updates. Plan one native S2 epoch
and one S3 epoch at two independent units per batch in each route. The audit
reads the copied-acquisition-closed donor members, independent S2 lists,
inherited selection ledger, exact graph/spectrum mapping, and S3 signed
exclusions. Count coverage of only the S2 prefix that can enter the fixed
optimizer run. Determine all Stage 3 exact edge counts and the peak bucket
shapes. Expect most pairs to reuse the V2 counted basis, with uncertainty
because the donor sampler, scan geometry and deletion logic differ upstream.
No fallback-size count may reach the signed GPU read. If exact counts are
missing, reuse verified older caches first, then count only the outstanding
unique physical pairs. Forecast .012–.040 CPU-h (minimum .008) and 2.2–3.3 GiB
peak anon (minimum .9) for loading native binds, packing the two streams and
joining the edge index. Declare 4.2 GiB, two CPU slots and zero GPU.

The first targeted CPU job 25632 passed 34 fixtures. The new EMA fixture used
an effective EMA horizon of one step, giving an identical raw and EMA value.
Use a multi-step horizon and repeat the fixture under the same test budget.

CPU 25642 passed all 35 targeted tests, including both fixed-step arms and
deterministic Stage 3 packing. It used 12 lease-s at .70 GiB peak anon.
Geometry job 25641 stopped before packing because it looked for the signed
zero-exposure field inside the training digest map. Read the top-level
manifest field and repeat the same plan and resource prescription.

Job 25645 built the donor cycle in 12 lease-s at 1.01 GiB anon, then stopped
because the fixed budget exceeds one pass of that cycle. The native co-trainer
recycles the donor loader within a single Stage 3 epoch. Audit the entire distinct
donor cycle and reuse the saved exact-path stream. Keep the 3,423-update budget.
The retry uses 3 GiB cap and the same 2 slots. No GPU work has started.

CPU 25647 sealed one distinct 3,124-batch donor cycle with 6,233 units. It
uses 2,049,606 unique physical keys, including 643,050 absent from the
V2 model's narrower count plan. Native Stage 3 has 13,309 PRESENT and 5,745
ABSENT training bags in 9,532 batches, all with exact edge geometry. Neither
scheduled stream contains an embargoed acquisition. Both existing count
archives report widest 16. CPU used 17 lease-s at 2.02 GiB peak anon.

Search matching V1, V2 coverage and canonical kmine2 kinetic count
archives for the incomplete S2 keys. Each archive must bind the same
packed row layout and count semantics. Stage only unmatched physical
keys as CPU-prepacked count batches. Forecast .010–.036 CPU-h (minimum
.006 for the shared mmap lookup, exact key merge, and batch encoding),
1.8–3 GiB peak anon (minimum 1.1), 3.8 GiB cap and two slots. No GPU
until the unmatched batch count and arithmetic cost are measured.

### Exact donor count

CPU 25652 reused 1,406,556 V2 clean keys, 277,683 V1 keys, 42,448 V2 coverage
keys and 114,023 canonical kmine2 keys. The remaining 208,896 pairs require
113 CPU-prepacked GPU batches and 112,212,613 fragment/peak arithmetic pairs.
It used 26 lease-s at 1.58 GiB anon. Its 1.38 GB buffer is row-major mmap staging.
Count only those new keys. Forecast 1.1–4 useful GPU-s (minimum 1.1 by the
77.5M-pair V2 native reference), 13–58 CPU-s (minimum 9), 1.5 GiB host anon
(minimum .65) and 1.5 GiB peak device (minimum 1.05). Use 3 GiB host, 2.5 GiB
device, two slots, priority 2, and 2m20 limit. Publish an exact pair index plus
a freshly bound CPU plan, with 8–30 CPU-s (floor 5), 2.1 GiB peak anon (floor
.9), 3 GiB host and two slots. Verify that the native donor cycle is invariant
to refitting bucket capacities with exact counts.

The updated focused CPU test prescription remains unchanged after making
completed fixed-step publication recoverable from the signed terminal EMA.

CPU 25653 passed all 35 focused tests in 8.95 s, including joint raw and
EMA weights and recovery of the terminal marker. Peak anonymous memory
was .67 GiB. The existing native gradient fixture used 305 MB against
its 300 MB advisory budget.

### Native Stage 3 held view

The first held read reuses the completed experiment's guarded NP500
nomination, exactly 43,359 physical right/perm drawings and 482/500
supported truths. The inherited V1 proposal channel had no discovered
NP500 exposure within the signed audit and neither fitted endpoint
affects nomination. Keep the exact lists and their externally ranked
top 32 anchors even when a list fits in one 64-wide chunk. Read through
the native Stage 3 bag adapter with formula IDs and its signed joint
EMA support. Right and wrong acquisitions must share identical candidate
order and anchor membership. Read MRR and residual permutation dependence.
The chunked ABSENT tensors are diagnostics outside the promotion gate.
CPU staging needs one projection, two exact edge-index checks, and
existing graph references. Forecast 2–12 CPU-s (floor 1), .8 GiB peak
anon (floor .35), a 2 GiB cap, two slots and zero GPU.

CPU 25659 built the two Stage 3 NP500 views and verified complete native
edge coverage. It used eight lease-s and .55 GiB peak anon. The matched
GPU counter for the donor fit is 25657 under snapshot `85d4a6ae066d`.

GPU 25657 counted all 208,896 pairs across 113 batches. It used 19 lease-s,
25 CPU-s, 1.44 GiB anon and 1.72 GiB device. The 10% whole-lease utilization
is a startup-inclusive count-stage measure. Seal the exact pair index and
compare the frozen donor cycle digest before and after fitting exact capacities.
Run that CPU read under the registered cap and step budget.

CPU 25663 verified zero missing donor keys and identical physical donor
cycle bytes after rebuilding capacity from the counted index. Preserve
the exact Stage 3 bucket plan on CPU so no GPU lease repacks its
19,054 fitted bags. Write only the compact plan arrays, with the large
native graph and spectrum mappings removed before serialization.
Verify fit and validation geometry hashes against the earlier exact
layout and bind the cached file digest. Expect 10–28 CPU-s (floor 6)
and 2.1 GiB anon (floor .9), within a 3 GiB, two-slot CPU lease.

### Matched BF16 profile

Freeze the signed 3,423-update schedule and compare the first 50 real
optimizer updates. Use the all-zero initial axial evidence heads, fixed
`r_only_weight=.5` and seed 0 in both arms, with no scalar/donor features
beyond each batch's native spectral and structural inputs. The warmup is
the first five updates. Compare first-score bytes on both routes, exact
plan digests, warm wall time, gradient norms, nonfinite failures, and
peak device and host usage. Expect all three backbone gradient groups
nonzero in the top-GNN arm, with no initial score difference. Zero
physical edge overflow is required.

Exact S2 buckets peak at 1,441,792 edge slots and 1,792 candidate–scan
instances. Exact S3 peaks are 589,824 edge slots and 320 instances,
with width 64 on both routes. The prior independent 25617 native frozen
profile used different sidecar and donor inputs and 8.5 GiB device,
4.3 GiB anonymous host, 338 ms/update after warmup, and 69 lease-s for
15 updates. Use this only as a cost anchor. The two first 50-update runs
forecast 9–25 frozen and 12–37 top-GNN useful GPU-s (floors 8 and 10),
45–175 lease-s including cold compile, 4.3–5.0 GiB host anon (3.0 floor),
8.5 GiB frozen or 13–15 GiB top-GNN device (floors 5.9 and 8.2).
Declare frozen 11 GiB device / 6 GiB host, top-GNN 18.5 / 6.5, four CPUs
and priority 2. Use the same snapshot, 5m45s frozen and 7m top-GNN.
Establish these measured caps before admitting fixed fits.

CPU 25669 wrote the 114 MiB Stage 3 fit/development cache in 17 lease-s
at 1.80 GiB anon. Its two geometry digests match the first exact layout.
The focused test job 25674 passed 42 fixtures and exposed that the
synthetic joint endpoint had no cached-plan witness file. Supply the
fixture with signed plan bytes and repeat the same CPU test budget.

CPU 25676 passed all 43 focused profile and held-contract tests in
9.35 s at .72 GiB peak anon. The existing native gradient fixture
used 324 MB against its 300 MB advisory limit. The shared Stage 3
plan omits its native store references and retains exact spectrum slots.

Profiles 25678 and 25679 use snapshot `0c098e5b6772`. Before admission,
independently reconstruct the runtime checkpoint binding from the staged
114 MiB cached plan and source files on CPU. This covers the real layout
receipt and immutable store attachment without running any model forward.
Forecast 2–12 CPU-s (floor 1), ≤1.3 GiB anon (floor .65), two slots and a 2 GiB
cap.

CPU 25691 validated the complete runtime binding against the real cached
plan and store roots in nine lease-s at .72 GiB anonymous peak. The
admitted layout and Stage 3 plan digests are `83dba6f152d8…` and
`529579712a26…`. Both profile attempts wait under ordinary admission.

Frozen profile 25678 passed all 50 updates, measuring 282.21 ms median
warm-step wall, 10.34 GiB device peak, 4.03 GiB peak anon, 52.1 lease-s
and 65.64 CPU-s. Initial score hashes are `de9691f7eb78…` (S2) and
`3b43f39810b5…` (S3). The donor plan hash is `5705a9edea0c…` and the
S3 fit geometry hash is `dd73c8259449…`. The top-GNN counterpart
remains queued with the original 18.5 GiB device declaration.

### Frozen fit admission while the treatment waits

The completed frozen profile sizes the control fit. Its prescribed recipe,
3,423 updates, sealed donor/S3 batch plans and holdout inputs are already
committed. Admit that fit independently within its measured envelope.
The treatment continues to require its own profile. Do not open any held
score until both fixed endpoints publish. The two arms retain the same
source snapshot, seeds, model, and loss objectives.

At 282 ms/warm update the control reference is 965 update-window seconds.
Forecast 720–1,280 useful GPU-s (floor 610 across the two exact forward and
backward streams), and .24–.52 CPU-h (floor .16 for all physical batch
collation, copies and optimizer dispatch). The 10.34 GiB measured process
peak implies a 12.93 GiB charge. Declare 13 GiB device, 6 GiB host with
4.0–4.8 GiB anon expected and a 2.6 GiB floor, four CPUs, priority 2.
Use 24-minute resumable attempts with the 1,260 s stop guard.

Frozen fit 25732 uses the same snapshot `0c098e5b6772`, consumed the
signed plans and reached at least 250 updates with finite gradients.
The treatment profile still awaits its own measured resource charge.

### First held read admission

After both fixed `ema_fixed.pt` files publish with identical roster,
config and step witnesses, run the Stage 3 bag read on both right and
wrong spectra. The previous native singleton compare scored this exact
candidate roster in 66–129 lease-s with 10.34 GiB (right) and 15.3 GiB
(wrong) process peaks. The extra Stage 3 absence route and formula planes
are small relative to its kinetic row arrays. Forecast 58–125 useful
GPU-s per view and arm (50 floor), 75–155 CPU-s (35 floor), 2.8–3.8 GiB
host anon (1.1 floor), with device working-set floors 5.0 right and 8.0
wrong. Use priority 2, three slots, 5.5 GiB host, 13.5 GiB device right
and 19.5 GiB wrong, with an 8-minute attempt limit per part. The sealed
rank read reuses the exact same-key expected ties and paired-family
resampling. Forecast .001–.004 CPU-h (floor .0006), .7 GiB anon (floor
.4), two slots, 2.5 GiB cap, zero GPU. Keep scores closed until the four
right/wrong leases finish.

Frozen 25732 completed all 3,423 updates and published the fixed EMA
`c097becd542a…`. It used 928.6 lease-s, 1,376.6 CPU-s, 10.72 GiB device
and 4.14 GiB anonymous peak. Own-SM telemetry averaged 48.3% on the
shared lease. The remaining treatment profile waits for device
admission while the frozen endpoint remains locked.

### Treatment profile and initial score check

The lead prioritized job 25679 after shared GPU pressure. The treatment
completed 50 updates in 46.6 lease-s and 60.58 CPU-s at 10.62 GiB peak
device and 4.16 GiB peak anon. Warm median was 239.58 ms under different
co-tenants. Median gradient norms were .91474 GNN, 4.01140 kinetic and
.58821 emission, each nonzero at every logged update. The exact S2 plan
and S3 geometry digests match. The initial losses agree to four decimals
(.6883 donor CE and 1.4191 bag CE), but initial score byte hashes differ
on both routes, so the bitwise prediction failed.

Replay both treatment and frozen-flag forwards on the same physical
first batches within one process, restoring PyTorch RNG across the
two initial forwards. Compare score, weighted kinetic and residual on
valid cells only, with `atol=1e-3`, `rtol=1e-4`, unchanged top-1 and
unchanged active mask. Report max live-cell error, byte equality and
first choice. Repeat the full registered 50-update treatment profile
to check the diagnostic leaves the normal update budgets intact.
Forecast 13–40 useful GPU-s (floor 11), 45–104 lease-s including cache
warmup, 4.2–5.1 GiB anon (3.0 floor), about 11 GiB device, with an 8.2
GiB working-set floor. Declare 14.5 GiB device, 6.5 GiB host, four
slots, 6-minute attempt and priority 2. CPU helper tests use the prior
2 GiB / two-slot budget. If the comparison fails, the fit stays
unadmitted.

Once the parity diagnostic succeeds, the top-GNN fit uses the exact
same training snapshot as the completed control and its unchanged
3,423-update recipe. Forecast 780–1,580 useful GPU-s (floor 670), and
.27–.56 CPU-h (floor .17). Charge 13.5 GiB device from the 10.62 GiB
measurement and 6 GiB host. Expect 4.1–4.9 GiB anon, with 2.7 GiB
working-set floor. Use four CPUs, priority 2 and resumable 24-minute
attempts. Keep held evaluation closed until both fixed EMAs exist.

CPU 25806 passed 29 focused tests in 8.58 s at .70 GiB anonymous peak.
The parity fixture excludes padded values and rejects a real live score
shift. The existing native gradient fixture used 309 MB against its
300 MB advisory limit.

Parity job 25807 stopped at the signed shape ABI check before a model
forward. Main added `OmniShape.matched_donors` after the fixed fit
snapshot, so the newer process saw a different shape metadata field
set on the cached objects. The dependency correctly kept study fit
25808 unadmitted. The rejected attempt took six lease-s at .6 GiB
device. Replay the numerical-only diagnostic patch in an isolated
checkout of the original `64265872` training revision. Keep the
registered parity criteria, exact packed inputs and original treatment
training snapshot. No need to rebuild or relax the signed plan.

Parity replay 25842 passed in 41 lease-s on original-ABI snapshot
`1aac80977d17`. For 258 live S2 cells the maximum total and weighted
kinetic deviation was 1.91e−6. For 84 live S3 cells it was 9.54e−7.
Both residual tensors and both first choices matched exactly. This
quantifies the initial byte divergence as a negligible kinetic
floating-point discrepancy on the observed batches. The repeat
completed all 50 updates with zero gradient dropouts, 241.07 ms warm
median, 10.6 GiB device and 4.1 GiB peak anon.

Treatment fit 25843 admitted after 25842 and uses the same original
`0c098e5b6772` training snapshot, controls and fixed schedule as 25732.

Before opening held scores, preregister the secondary kinetic
right-minus-wrong contrast. Within each signed query and each arm,
subtract the wrong-spectrum weighted kinetic reciprocal rank from
the right-spectrum rank. Compare these gaps with the same paired
family resampling and report the interval. This tests how much of
the kinetic change is specific to the recorded acquisition. It uses
the same four model passes and the existing CPU rank-read budget.

### Upstream integration checks

Merge the current mainline candidate serving, carrier extraction and library
readout changes while the production fit continues from its pinned snapshot.
Keep upstream relocation and sample filtering alongside the fixed anchor
option. Pass the carrier configuration through the shared forwards on both
fit routes. Check the joint endpoint, both scoring adapters, the new
right-minus-wrong reader, and the touched carrier and library fixtures.
Forecast 12–45 CPU-s (floor 8), .8–1.4 GiB anon (floor .6), two CPU slots
and a 2.5 GiB memory cap with no GPU.

CPU 25877 passed all 76 focused tests in 7.72 s at .61 GiB peak anon.
The additional fixtures pin carrier metadata on both native fit routes
and verify that the acquisition contrast joins by query identity.

The permutation control conditions on the right-acquisition nomination
and its frozen anchors. It estimates the scoring effect of replacing the
acquisition after holding membership and context fixed. The wrong-spectrum
MRR and its preregistered threshold apply to this conditional task.

An independent integration review found two reusable scorer gaps outside
the pinned 32-anchor/64-slot study. Reject wide candidate lists without
a remaining tail slot and bind the fixed anchor flag in native scoring
receipts. Test the affected scorer fixtures (3–20 CPU-s, floor 3,
.65 GiB anon floor .50, one CPU, 1.5 GiB cap, zero GPU).

The scorer follow-up 25882 passed 10 tests in 5.19 s, with .52 GiB peak
anon. The production paired read retains its original snapshot and valid
32-anchor/64-slot layout.

### Matched fits complete

Treatment job 25843 published fixed EMA `048d0802424f…` after exactly
3,423 updates, matching frozen job 25732 on update count and fit inputs.
Treatment used 841.7 lease-s and 1,311.5 CPU-s, at 11.29 GiB process device
and 4.27 GiB anon peak. Its own SM activity covered 79.4% of 850 sampled
lease-s. Memory-full pressure covered 35.1 s of the lease under the 6 GiB
cap, with a 5.70 GiB inclusive peak. Shared lease timings cannot establish
a relative throughput gain.

Queued both frozen views (right 25883, perm 25884) and both treatment views
(right 25885, perm 25886) at priority 2 on `0c098e5b6772` with the registered
resources. Neither endpoint was selected using a held view.

### Fixed-candidate held scoring

The lead promoted the four paired passes to priority 3 for the pending
decision. Each pass verified the same 43,359 physical rows with no missing
scores, across 500 NP500 queries and 482 truths in the nominated slate.
Both fits used QCE weight 1, gauge weight .03 and residual-only weight .5.
The shared fit binding is identical after removing the four treatment
settings.

| Job | View | Lease-s | CPU-s | Peak device GiB | Peak anon GiB | Own GPU busy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 25883 | Frozen, recorded | 77.6 | 86.5 | 10.35 | 2.77 | 46.5% |
| 25884 | Frozen, permuted | 78.6 | 88.6 | 16.23 | 2.80 | 52.1% |
| 25885 | Top-GNN, recorded | 70.8 | 80.3 | 10.76 | 2.83 | 51.3% |
| 25886 | Top-GNN, permuted | 87.4 | 98.1 | 16.23 | 2.83 | 46.7% |

The native read uses 1,107 single-unit batches per view. Its 46.5–52.1%
own-GPU duty cycle falls short of the 75% target. Its valid physical
scores are used for the accuracy decision. The resource table does not
establish throughput with all competing work absent.

### Decisive NP500 read

The signed 500-query rank read finished in CPU job 25958. It used 10
lease-s, .69 CPU-s on the rank calculation and .53 GiB peak anon.
The expected reciprocal rank uses exact metric identities and expected
ties, with 18 unsupported queries assigned zero in both arms. Reported
intervals are paired 95% family bootstrap intervals.

| Read | N | Frozen MRR@25 | Top-GNN MRR@25 | Paired change and 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Recorded, combined | 500 | .59055 | .56835 | −.02220 [−.03837, −.00574] |
| Near-isomers, Tanimoto ≥ .8 | 96 | .42810 | .40573 | −.02238 [−.05427, +.00791] |
| ≥40 heavy atoms | 162 | .59437 | .59359 | −.00078 [−.02292, +.02250] |
| Permuted, combined | 500 | .12013 | .11715 | −.00298 [−.01456, +.00865] |
| Recorded, weighted kinetic | 500 | .54380 | .51979 | −.02401 [−.03909, −.00928] |
| Permuted, weighted kinetic | 500 | .09600 | .10062 | +.00462 [−.00120, +.01079] |
| Recorded minus permuted, weighted kinetic | 500 | .44779 | .41917 | −.02862 [−.04418, −.01268] |
| Recorded, residual | 500 | .58257 | .56771 | −.01486 [−.03061, +.00210] |
| Permuted, residual | 500 | .14503 | .14864 | +.00361 [−.01203, +.01861] |

Across the 452 queries eligible for score correlation, median residual
Spearman was .21193 frozen and .21416 top-GNN. Total-score Spearman was
.03767 and .03445. The absolute residual correlation is lower than in
the singleton study, with a different initializer, training population,
loss and scorer. The matched read isolates only the specified top-GNN
and kinetic-head intervention under this donor-centred recipe.

**Decision.** All three promotion gates fail. The .02220 MRR loss and
.02862 reduction in acquisition-specific weighted kinetic discrimination
are supported by paired intervals. The wrong-spectrum .11715 and
residual rho .214 exceed their .11 and .15 limits. Stop at the NP500
gate. Secondary H1, W1 and conditional clean-z scoring remain outside
this donor-centred result.

Evidence is in `data/tmp/iso_unfreeze_donor_20261125/np500-scores/read.json`
(SHA-256 `f0a830d93cfd9ac873ef0795763863c921f9fff4421a0e2ae506d1ed8315f375`)
and its signed score receipts and per-query ranks in the same directory.
