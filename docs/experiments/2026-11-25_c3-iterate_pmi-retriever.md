---
date: 2026-11-25
line: c3-iterate
arm: pmi-retriever
status: stopped
result: "25994 completed 3,000/9,000 updates at 71.3% GPU busy, below the 80% continuation gate. Whole-process VRAM peak 14.6 GiB."
topics: c3-absent-truth, writer, training-recipe, shortcut-leakage, eval-protocol
code: scripts/editsearch/c3_parent_pmi_fit.py
scratch: data/tmp/c3_parent_pmi_20261125/
---

## 2026-11-25 · Measured-only recipient complement

None of the archived native writer PMI sources qualifies. Lossless S0 inherits a synthesized teacher with
outer exposure. The four-slot measured writer trains on the recipient owners and the old copy closure.
Use the [single common recipient holdback](../bench-crossfit.md) to train one fresh native lossless writer
whose fit excludes the 19,004 signed fit and local selection owners together with the outer panels.
Close both owner and physical-copy edges on the full signed V3 library ordinal space. Include corrected
exact keys, all acquisitions of recipient owners, the prior joint guarded fit set and C3 outer-copy and
series guards. Scrub the historical S1 selection and all archived prior arrays. Draw the formula-only
objective from the same distribution of admitted measured owners and spellings as the conditional
objective. Export the final EMA at a fixed update with no initialization, synthetic input, historical
selection or culling.

Prepare one CPU projection with the existing writer's immutable peak arrays and byte-verified roles.
Predict 19,004 recipient keys, zero training owner or copy overlap, and more than 50,000 complementary
measured owners. Estimate 18–60 CPU-s (floor 9), 0.7–1.8 GiB peak anon (floor .40), and under 8 MiB of new
resident metadata. Use four CPUs, 3.5 GiB, five-minute limit and zero VRAM. First check real native CPU
batch collation for formula-only rows from the admitted measured owner population.

Native PMI is canonical conditional log likelihood minus canonical formula-only log likelihood. The first
matched DB slate is the signed COCONUT/LOTUS physical representative pool, about 457k pre-guard recipient
pairs and 9.2k held pairs. Compare its per-query ranking to the pre-registered catalogue-order control
from the same universe. Use signed clean-z physical acquisitions and issued formula without loading labels.
Own keys and all outer embargo keys leave the DB slate before scoring. Keep only four exact physical
drawings per formula and retain holes for downstream admissibility. The final fit and held ranks bind the
same fixed checkpoint. This comparison is scoped to the allowed NP slate. The larger full catalogue needs
its own clean retrieval and budget.

Job 25819 sealed all 19,004 recipients and 50,537 recipient acquisitions. The complement contains
1,324,581 measured train scans and 218,669 train owners. It removes 356,168 base train scans and
30,146 base train owners after the full joint and common recipient closure. The emitted view is
5.8 MiB plus symlinks to frozen physical arrays. Scope reported 2.03 CPU-s and 1.01 GiB peak anon.
[Fit view](../../data/tmp/c3_parent_pmi_20261125/fit/fit_guard.json)

Run a native CPU batch using the production bucket geometry. Confirm all archive-prior arrays
are empty, all train molecule owners match the sealed view and both measured and formula-only
rows have valid target spellings. Resource floor is the one mmap metadata setup and one batch
collation, about 2 CPU-s and .21 GiB. Predict 3–15 CPU-s and .35–.85 GiB peak anon,
two CPUs, 2 GiB cap, zero VRAM.

Job 25821 opened the real native fit view with 218,669 owners and 1,324,581 scans. The measured batch
held 256 spectra rows, and the formula-only lane held 384 draws from the matched eligible owner
distribution. Both lanes had valid spellings and formulas, and archive prior and evaluation-query
buffers stayed empty. Peak anon was 0.60 GiB.

## 2026-11-25 · Fixed measured calibration fit

Fit the default 512-wide native lossless writer for 9,000 updates from scratch, with batch-local
canonical conditional and formula-only teacher forcing on the common measured owner distribution.
Use three registered 3,000-update continuations with a global cosine schedule, fixed EMA, no S1
reads and one common fit for recipient and clean-z rankings. The first slice provides actual
representative host and VRAM peaks before dependent leases are sized. Require at least 80% busy
during steady updates, measure compile/checkpoint time as well, and qualify the fitted reader with
the full signed source replay and ancestry rather than the first slice's loss.

The comparable [lossless native fit](2026-11-23_writer_lossless-evidence-encoder.md) achieved
5.97 steps/s, 20.9 GiB device and 6.4 GiB anon at 83% whole-lease busy. This recipe has fewer
evidence rows and more formula-only decoder rows. Estimate 430–640 active GPU-s (floor 400)
for 3,000 updates and 55–240 s prewarm, startup and finalization. Aim for 80% whole-lease busy with
the warm static cache and 85% or better steady GPU duty cycle. Declare 26.5 GiB device and 8 GiB
anon, four CPUs, priority 2, and a 20-minute attempt budget. The tape contributes 5.8 MiB metadata
plus mmap arrays. The host floor is the live model/optimizer, four independent batch-shape
buffers and immutable mmap metadata, about 4.1 GiB peak anon. Expect 5.0–6.4 GiB.

## 2026-11-25 · Label-free native score staging

Stage the full signed fit-recipient and held clean-z catalogue slates before the checkpoint exists.
Reuse prepared physical scans and one guarded spellable drawing bank. Produce query-major candidate
ordinals and the lossless native evidence once per supported query, with no held labels. Estimate
35–300 CPU-s (floor 18 for native annotation and canonical spelling of uncached drawings),
0.70–1.8 GiB peak anon (floor .42), and roughly 0.62 GiB mmap outputs. Use four CPUs, 3.5 GiB and
five minutes through cpujob. Amortize each native query encoder over its candidate list, and use
matched conditional/prior operations with one contiguous score result per candidate.

Score prep 25826 sealed 456,916 fit and 9,222 held physical pairs over 19,004 and 738 queries.
Supported query counts before ranking are 14,464 fit and 427 held. It reused 10,837 exact cached
writer spellings and addressed 85,618 distinct candidates. The native plan has 960 length-bucketed
batches and 39.1M actual posterior-plus-prior target tokens. It uses 42.0 CPU-s, 2.21 GiB peak anon
and 426 MiB on disk. The native training stream uses sampled spellings from the matched measured
population. The scoring path reads the cached canonical spelling once per physical drawing.
[Score input](../../data/tmp/c3_parent_pmi_20261125/score-inputs/meta.json)

The first fixed-update fit slice is job 25823, snapshot `02282a0e53f5`. Its final downstream
binding remains unavailable until the full 9,000-update fit is sealed. Fit and held pack readers
now require the exact recipient, full closure, ready checkpoint and physical catalogue proof.

## 2026-11-25 · Continuation and rank dispatch registration

Continue the fixed schedule only after a completed previous slice reports at least 80% GPU busy
and has a valid update-boundary state. Use the original training snapshot and 20-minute maximum
per slice. Size anon and whole-process VRAM declarations at 1.25 times measured peaks rounded
up by .25 GiB, with the 18 GiB host and 30 GiB device admission limits. The analytical minimum
and update geometry stay those registered for the first slice.

Seal the final EMA through CPU with both its native run state and the fixed final completion receipt.
The floor is one measured checkpoint and guard read plus digest pass, 4 CPU-s and .4 GiB.
Estimate 5–25 CPU-s and .5–1.5 GiB peak anon. After seal, use one native score lease for the 960 packed
batches. Estimate 55–170 GPU-s including CUDA graph warmup, with a 45 GPU-s floor for 39.1M true
posterior-plus-prior tokens. Historical native scoring used 3.4 GiB whole-device and 2.6 GiB
host anon. Use 5 GiB device, 4 GiB host, four CPUs and a six-minute attempt budget. The prepacked
input removes live spectral annotation work. Report actual busy and throughput.

Pack the fit and held clean PMI tapes once the full rank receipt is present. One outer closure
read, one signed catalogue scan and one writer spelling per unique selected physical drawing are
the floor (10 CPU-s and .65 GiB fit, 6 CPU-s and .55 GiB held). Estimate 15–55 CPU-s and
.85–2.0 GiB anon fit, 10–45 CPU-s and .75–2.4 GiB anon held. These steps use cpujob at zero
VRAM with four CPUs, 3.5 GiB and a five-minute limit. Scope is staging and scoring parent ranks.
The subsequent mixed-writer accuracy fit remains separately registered.

## 2026-11-25 · Reshape first fit for desktop admission

Job 25823 stayed unstarted. The queue observed 24.2 GiB device capacity after current workloads
drain, below the original 26.5 GiB reservation. Cancel that submission. Retain model width,
depth, the 9,000-step schedule, and the measured-to-formula target ratio. Use 75% of each
native conditional and formula-only bucket, reducing activation and static graph buffer memory
without changing the loss or owner distribution. The first 3,000 fixed updates still measure the
whole-lease and steady cost under the registered gates. Expect 15.6–18.6 GiB device and 4.5–6 GiB
host anon. Declare 23.5 GiB device and 8 GiB host at 1.25 times the upper device forecast.
Estimate 350–540 active GPU-s (floor 310) and 55–240 s startup and finalization. Use four CPUs,
priority 2, and the existing 20-minute attempt bound.

Replacement 25849 uses snapshot `984b4366ac0b` and a 23.5 GiB device reservation. The continuation
dispatcher follows that attempt and requires its measured profile and boundary before submitting the
next slice. Its continuation reservation stays within the replacement's admitted envelope. The rank
and clean PMI tape steps attach to the completed sealed final update.

The active `c3-parent-pmi-after-25849.service` follows the first accepted reservation and pins
score/pack snapshot `3d5c942916df`. CPU regression 25841 passed 62 tests with two GPU-marked
cases skipped. At handoff the first fit slice was queued for shared VRAM admission, with no
trained retriever or ranked outputs yet.

## 2026-11-25 · Rebuilt base-pack recipient and copy audit

The producer completed the full V3 copy embargo in 25923. Its writer cohort changes,
while the separately trained recipient-complement cohort remains distinct. Verify that
the rebuilt pack and measured carrier bind the same complete copy closure as the sealed
complement. Replay only the fit recipient projection and compare the exact qid, owner,
formula, role, and ordered acquired scans with the registered 19,004 bags. This determines
whether the old sealed recipient geometry and fit complement can serve the new carrier.
Predict identical recipients since the existing projection already applied the full
copy veto. Do not rebuild candidate pairs or touch held labels. Estimate 6–22 CPU-s
(floor 4), 0.7–1.7 GiB peak anon (floor .55), four CPUs, 3 GiB cap, 90 seconds via
cpujob with zero GPU.

CPU 25987 found 18,997 current recipients, seven fewer than the old signed tape.
One shared bag has different bound scan rows. No new recipient key appeared. The
full copy root proof matched the rebuilt writer, measured carrier, and old complement.
The projection used 3.65 scoped CPU-s and .98 GiB peak anon.
[Recipient comparison](../../data/tmp/c3_parent_pmi_20261125/base-rebuild-parity.json)

Before the first real update, 25849 failed during experimental Inductor event timing
with `Both events must be completed before calculating elapsed time`. Retire that attempt
and its old downstream tape. Freeze a fresh catalogue-control recipient view, complement,
and native score geometry under `data/tmp/c3_parent_pmi_20261125/full-copy/` using the
rebuilt pack. Keep the previous signed inputs for the historical read. Use one CPU lease
each for the three stages, reusing cached physical arrays and token spellings. Forecast
10–55, 8–35 and 30–70 CPU-s (floors 8, 6 and 30), with .8–2.4 GiB peak anon each
(floor .6). Use four CPUs, 4 GiB, three minutes per stage, and zero GPU.

After the three updated receipts seal, retry the same 3,000 update slice and native
graphs from scratch. Select the installed Triton timer using
`TORCHINDUCTOR_USE_EXPERIMENTAL_BENCHMARKER=0` for the same compiler and shapes. Use the
existing reservation, analytical floor, time budget, 9,000-update plan, and 80% duty gate.
Carry the timer selection to continuation slices. The alternative timer may select
different compiled kernels, so use fresh performance measurements.

Jobs 25988–25990 sealed 16,622 fit bags and 2,375 selection bags. The newly bound
complement still contains 218,669 measured owners and 1,324,581 measured acquisitions.
Score geometry includes 455,964 fit and 9,222 clean-z physical pairs, with all 738 held
queries retained. It uses 422 MiB for the staged arrays. Recipient preparation took
13.10 scoped CPU-s at 1.10 GiB peak anon. Complement staging took 8 s attempt wall
at 1.01 GiB peak anon. Score preparation took 43.65 CPU-s at 2.19 GiB peak anon.
[Updated fit guard](../../data/tmp/c3_parent_pmi_20261125/full-copy/fit/fit_guard.json) ·
[Native score geometry](../../data/tmp/c3_parent_pmi_20261125/full-copy/score-inputs/meta.json)

MLQ 25994 is the new first slice. A CPU import verified that the timer selection
resolves to `TritonBenchmarker`. The active `c3-parent-pmi-after-25994.service` passes
that selection to downstream submissions and waits for the existing production
profile gate. The obsolete 25849 received a cancellation request after its model
process exited. Its monitor remained in a blocked driver syscall at verification.
No GPU profile and no model release exist at this read.

## 2026-11-25 · First slice stops at the duty gate

MLQ 25994 completed the first 3,000 updates at 8.28–8.61 updates/s, with query token NLL .3911 at its fixed boundary. Whole-lease GPU busy was 71.3% over 546.6 s. Three prewarm phases account for 159.1 s. The attempt used 683.0 CPU-s, 4.91 GiB peak anonymous host memory and 14.6 GiB whole-process VRAM. Its stored state is a partial checkpoint. The continuation is stopped at the registered 80% whole-lease gate. The final retriever ranks and mixed writer dependencies have yet to release.
