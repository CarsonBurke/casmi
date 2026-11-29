---
date: 2026-11-28
line: np-denovo
arm: prior-dose
status: running
result: "Fixed z_np K16 clean shelf gives 6/204 vs 4.85 expected under formula-route-only order, +0.56 pp [−0.52,+1.76]. Of 131 correctly routed V5/MSG misses, only two exact keys exist at 128 attempts and zero at 512. Treatment fit in progress."
topics: writer, np-chemistry, generation, c3-absent-truth, analogs, training-recipe, eval-protocol
scratch: data/tmp/np_denovo_20261128
---

## 2026-11-28 · Prediction and locked comparison

Choose the native Writer V5 decoder on the basis of the archived matched-cost
[AR control](2026-11-27_specworld_gen-ar-v1.md). On W1 disjoint and z_np the
higher-budget AR and archived V5 recalls were 1.37% versus 64.92% and 0% versus
2.94%, respectively. The archive predates the [clean V4 Writer](2026-11-28_writer-analog_writer-v5-v4.md).
Obtain the clean control on the exact same query and timing tapes before
inferring transfer. The 391,095-row simdata pool is an input to requalification,
as specified in the [structure prior idea](../ideas/structure-prior-pretraining.md).

Use the clean V5 spectrum encoder and blind formula head in all arms. Start each
decoder from the same fresh initialization. Keep fixed the spectrum-only
8,192-bit V4 SpecWorld posterior, the supervised acquisition/owner stream,
and far-donor policy. The graph-only arms are measured-owner-only versus
exclusively admitted measured-free NPs at 12M and 36M non-padding target tokens.
Include zero preceding structure exposure. Pause at each dose on the same
continuing graph-prior trajectory and reset optimizer/EMA for the spectral
phase. Define dose by live target tokens, record both effective dose and
resampled visits, and compare a fixed shared spectral exposure in addition to
plateau-selected EMA. Use a shared clean internal V4 development role, exclude
unproven donor pairs and all distances at most six, and drop entire donor
contexts on 50% of supervised examples. Keep outer outputs unavailable to
checkpoint and arm selection. Keep H2 sealed.

Predict the higher NP dose improves z_np K48 exact-key reach by 5/204 over the
equal measured-owner dose, and 4/204 over clean Writer V5. Expect a smaller
effect at K16 (+2/204 over equal measured-owner dose). Predict +2 pp at K48 on
the W1 no-near-analog slice, and an attenuation under a paired spectrum shuffle.
The headline uses all 204 z_np bags, including unsupported or empty spectra.
For W1, certify no <=6 edit donor in the finite admitted library search prefix
of the frozen comparison before taking the slice; report its source and width,
and any unresolved cases separately. A capped fit while held loss is improving
does not enter the outer read. Read first K distinct exact metric keys at K16
and K48 and the largest tested budget within each clean V5 wall cost. Count
formula misses, incomplete and invalid draws in the denominators. Report paired
query-family bootstrap intervals when family labels exist.

### Resource prediction before profiling

A spectral pass visits at least 236k measured owners with roughly 11M live
target positions and one clean Writer encoder plus one small posterior trunk
per owner. The eight width-512 decoder blocks have roughly 29M projection
weights, implying roughly 1.9 PFLOP/pass for decoder-token projections alone
(forward and both backward matrix products). Add cross-memory projections and
attention, one forward each for the frozen encoders, loss and optimizer. With
256/160/88 measured contexts per length bucket, the upper bound on padding
under the previous measured roster is about 14M target positions. The prior
path has one memory token per structure and approximately 2.1/6.3 PFLOP in
decoder-token projections at 12M/36M live positions. Profile the full spectral
shape mix, including all acquisition and donor staging, before admitting a
full fit. The existing V5 signed profile took 228 ms/update at 87.4% attributed
GPU activity for the heavier mixed batch. Predict 150–310 ms/update for the
measured-only path or roughly 170–360 GPU-s for the 236k-owner pass. The gate
requires <=720 wall s per full V4 pass and >=70% GPU busy. A shape census and
resident scan bank need one streaming scan map plus the selected 48-peak
arrays. Predict 2–5 GiB anonymous host RAM before workers and 8–18 GiB device
reserve. Revise the scope caps and time limit against the first full-shape
warm profile rather than allocating the complete dose arms upfront.

### Donor exclusion preflight

The native clean Writer exposes up to 32 nominations per training owner and
16 per selection owner. Read about 239,925 admitted owner spellings, resolve
cached graph rows once, then traverse at most 7.62M ordered slots. Retain the
first four whose conservative graph-edit lower bound exceeds six. A missing
graph or an unresolved bound supplies no donor. The minimum is one lookup per
distinct spelling, one bounded comparison per nomination traversed, and about
13 MB of output. Predict 45–180 CPU-s, 30–140 wall-s and 0.5–1.2 GiB peak anon.
Use four CPUs, a 2.5 GiB cap and a 270 s limit through cpujob. Cold graph cache
gaps may add up to 120 wall-s.

### Warm full-shape profile admission

Measure 128 real spectral updates following capture of every occupied native
shape, plus the fixed held read. Extrapolate at the exact owner-epoch step
count and corroborate with the first full pass before accepting a fit. Set
the initial cap at 10.5 GiB host and 20 GiB VRAM with four CPUs. The cap covers
the resident bank, three data loaders and native compiler workers in
nonoverlapping phases. Allow up to 15 minutes for cold compilation. Initial
profile uses the zero graph-only dose, so it can proceed independently of
formula-only roster materialization.

### 2026-11-28 · Admission receipts and prior profile

The [formula-only admission](2026-11-28_np-denovo_formula-only-roles.md)
releases 320,401 measured-free NP targets, 203,592 measured-owner control
targets and 838 held formula-only selection owners. In CPU job 29315 the
far-donor filter masked 285,881 of 1,230,498 fit nominations before obtaining
four certified slots for 236,130 of 236,189 training owners. On the signed
S1 selection tape it masked 4,531 of 19,440, with four certified far donors
for 3,719 of 3,736 owners. All 239,925 graphs were supported. Job 29315 used
20.49 CPU-s and peaked at 0.788 GiB anon. Job 29314 restored file-identity
bindings after verifying 34 metadata-only changes against archived hashes.

Profile 128 updates from the admitted NP graph-only stream, warming each
shape. At approximately 16k live positions per update, the decoder-token
projection floor is about 0.36 PFLOP, plus one formula memory, self-attention,
loss and optimizer updates. Predict 65–185 warmed ms/update, 3–5 GiB peak
host and 7–13 GiB device. Declare 6.5 GiB host, 15 GiB VRAM, four CPUs and a
15-minute cap for cold compilation. All graph-only checkpoints remain absent
from this profile. Job 29343 is the replacement spectral profile after
compacting the dropout lanes and combining the two existing file-identity
proofs. Superseded job 29320 was cancelled before admission.

### Blind clean baseline budget

Reuse the signed formula-picker W1 (1,713) and z_np (204) score roles, the
physical clean V5 donor search, and the same FormulaHead before decoding
each arm. Read K16 from 128 attempts and K48 from 512. Full warm budgets
are 64, 128, 256 and 512 attempts, split 5:2:1 across the three common
formula routes. Compare the same K and number of attempts before the
separate time match. Match time using the largest tested budget that fits
the clean arm's mean per-query cost, including chemistry. A missing time
match stays missing. The W1 slice excludes any <=6-edit or unresolved
candidate in the 16 admitted measured-donor slots. These slots delimit
the analog search under test.

At full support the four baseline budgets make 1.84M attempts. The prior
grouped V5 decode reached 2,184 draws/s, projecting 842 GPU-s before
context, input and capture overhead. Predict 900–1,250 wall s and about
8 GiB host and 11 GiB VRAM. Admit four CPUs, 9 GiB host, 11 GiB VRAM and
a 25-minute cap. Issuance reuses the adaptive exact-key frontier, with
fresh in-process spelling state per timed budget and the shared metric-key
cache. Reuse the existing Writer V5 samples or graph cache where the exact
input bytes and policy match. Outer candidate labels remain closed during
profile, fit, decoding and issuance.

### Match cost on the certified W1 slice

Freeze the outcome-independent W1 C3 roster using the published clean
Writer's 16-donor prefix before generating new offers. Use the frozen
slice for both timed arms, so its latency is measured on the same queries
as its reach. The inputs are the signed physical W1 roles, clean donor
ordinals and query truth drawings for distance certification only. The
upper bound is 16 comparisons per C3 query. The existing distance
audit used 13.7 CPU-s for 4,957 pairs. Expect 30–120 CPU-s and under 1.5
GiB peak anon, with a 2.5 GiB cap, three CPUs and a 180 s limit. Only
selected qids and their blind donor ordinals are published to decoding.
Cancel the superseded full-W1 timed baseline before running this reduced
cohort.

CPU job 29348 froze 410 of 739 W1 C3 queries. It found an admitted donor
within six edits on 119 and could not decide at least one remaining donor
on 210. Two of the 410 have empty donor prefixes. The scoped read used
11.11 CPU-s and 0.594 GiB peak anon. Both decode arms will verify the
16-slot prefix against the signed census and time only these 410 W1
queries. The other panel is the complete 204-query z_np set.
[W1 cohort receipt](../../data/tmp/np_denovo_20261128/cohort/cohort.json)

The reduced clean baseline now calls at most 589,440 attempts. At the
archived 2,184 draws/s, the decoder floor is about 270 GPU-s. Predict
300–490 wall seconds including formula, retrieval, capture and I/O. Use
four CPUs, 9 GiB host, 11 GiB VRAM and an 11-minute limit.

The clean decode receipt reports 2.36 GiB anon and 9.25 GiB Torch reserve
at Q32/width64. This comparison uses width8. At that width the eight-layer
self-KV tensors cost about 0.63 GiB versus 5.06 GiB for width64. Keep a
margin for grouped cross-KV, capture and model state and use 4.5 GiB host
and 8 GiB VRAM. Cancel the superseded 9/11 GiB reservation 29358 before
admission. The sampling budget and 11-minute limit stay fixed.

### Plateau tranches and blind qualification

When the warm profiles pass, size each GPU reservation from their
measured peaks. Amortize a warm load over one or two complete V4 passes
per spectral tranche and resume the exact owner cursor. The estimated
floor of two passes is about 3.8 PFLOP for decoder-token projections,
with the previously registered encoder, attention and optimizer costs.
The 36M-token prior trajectory has a roughly 6.3 PFLOP projection floor.
The 12M checkpoint comes from the same trajectory in each population.
Use the profile wall and shape schedule to bound each attempt. Continue
supervised arms while held likelihood improves. At 32 complete passes
without plateau, leave the run unqualified and diagnose its curve.

Time strict decoding on the same admitted 410+204 queries. Use the
clean-baseline receipt for its fixed encoder, retrieval and projection
cost and measure strict grammar overhead in the generated comparison.
Allow additional headroom for its batched graph state. All five
plateau checkpoints are chosen before any truth-key join. Likewise
freeze the shared five-epoch endpoints and read them at matching budgets.

A run controller in this experiment's scratch directory waits for the
profile receipts, then submits priority-two tranches through the same
admission queue. The first four-budget issuance has at most 589,440
draws to sort and four adaptive frontiers per query. The previous
clean Writer projected 7,800 CPU-s for 1.21M draws and one frontier
per query. Scale by the fixed prefix and score-frontier work, allowing
2,200–4,700 CPU-s, up to 4 GiB anonymous memory and a 1,800 s cap
at four granted CPUs. Retain and reuse the shared metric-key cache.

### CPU regression and run state

Job 29351 passed 80 focused CPU tests on the rebased sources. Two
GPU-marked tests were excluded from its CPU scope. The role and cohort
releases are merged in `5c8d911f`. GPU jobs 29343 (spectral profile),
29345 (graph-only profile) and 29359 (clean baseline) are queued at
priority two as of this entry. The transient `casmi-np-denovo-suite`
controller follows those jobs and logs its subsequent submissions in
`data/tmp/np_denovo_20261128/run-suite.log`. No plateau, matched-budget
recall or serving gain has been measured yet.

### 2026-11-28 · Wall-clock gate and first profiles

Job 29343 waited 58m15s and stopped after 10.7s on an unused physics
peak-feature identity check. The posterior consumes the signed resident
acquisition pack, so reopen the identical custody with physics peak
features disabled. Job 29345 waited 35m06s, took 144s end to end after
admission and replayed 128 graph-only updates in 8.58s at 67.0 ms/update,
79.5% warm GPU busy, 2.39 GiB peak anon and 8.0 GiB device including CUDA
context. The cold capture and data setup are outside that warm interval.
Job 29359 waited 24m55s and spent 660s decoding before its cap, leaving
two absent z_np routes. The W1 budget decodes took 30.1/57.4/111.2/226.4s.
These are incomplete blind timing receipts with no truth join.

The two graph-only fits reuse the captured program and the existing
admitted row pointers. Live decoder projections at 36M targets require
about 6.3 PFLOP. At the measured 314k live target positions/s, predict
115 GPU-s plus 50–110s to reopen, warm, select and publish each arm.
Use four CPUs for warm compilation, 3.5 GiB host (above the 2.39 GiB
profile peak) and 9 GiB VRAM (above the 8.0 GiB process peak). Each fit
keeps the 12M and 36M endpoints from one continuous trajectory. Use a
5-minute attempt cap.

Run the CPU custody check separately before another spectral lease. It
opens the signed owner and copy roles and validates the resident scan
ordinal projection without executing a model forward. Floor is one
read of its six signed scan columns (about 630 MB), one raw scan/order
join, and compact 48-peak views. Predict 12–35 CPU-s and up to 1.8 GiB
anon. Use two CPUs, 2.5 GiB host and a 75s limit.

The spectral profile reuses the same 512-wide decoder at up to 256 rows
versus 512 in the 8 GiB prior profile. Additional peak costs are
approximately 0.8 GiB for eight layers of conditional cross projections,
0.6 GiB for the resident scan columns and up to 1.5 GiB for frozen
encoder/context temporaries. Predict 10–12 GiB process peak. Declare
12.5 GiB VRAM, 7 GiB host and four CPUs, with six minutes for custody,
capture and 128 timed updates including a held pass. Capture and held
wall times are separate from replay in the receipt. The CPU check
must pass before the GPU job starts.

CPU job 29434 passed. Its signed custody and resident projection took
3.86s inside the process, 11.6s launch-to-exit, with 1.00 GiB peak anon.
It checked 1,601,698 acquisitions and the empty sentinel. It read no
native physics feature sidecar. GPU prior jobs 29432 and 29433 and
replacement spectral profile 29435 carry measured or analytically
bounded caps. The suite watcher records admission, admitted execution
and end-to-end wall times separately.

### 2026-11-28 · Matched graph-only doses complete

Both graph-only arms published exact 12M and 36M live-target checkpoints
on the same fixed 838-owner measured selection tape.

| Graph-only roster | Job | Queue s | Admitted s | Fit-loop s | Launch-to-result s | Warm ms/update | Fit-window GPU busy | Peak process VRAM / host anon GiB | Held NLL at 12M / 36M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured-free NP | 29432 | 888.5 | 222.4 | 185.7 | 1110.9 | 99.6 | 51.9% | 8.1 / 1.99 | 1.0968 / 0.7900 |
| Measured-owner | 29433 | 1028.7 | 175.7 | 156.4 | 1204.4 | 75.1 | 61.3% | 8.1 / 2.11 | 0.6701 / 0.3726 |

The NLL measures a fixed measured-owner formula-only read. The matched
spectral comparison will measure transfer to z_np. The result admits
all four initializers for those fits. Queue time dominates both graph-only reads. The warm graph-only
profile had 79.5% GPU busy, while these contended job intervals fell
below 70%. The spectral gate is measured independently.
[NP receipt](../../data/tmp/np_denovo_20261128/prior-np/prior.json) ·
[Measured-owner receipt](../../data/tmp/np_denovo_20261128/prior-measured/prior.json)

### 2026-11-28 · Spectral speed gate instrumentation

Job 29435 waited 1148.7s and ran 262.0s, a launch-to-receipt time of
1410.7s. Measured in the trainer, custody took 6.38s, cold capture
216.18s, the 128 update interval 23.57s (184.1 ms/update), and held
scoring 4.03s. Peak anon was 5.66 GiB, Torch reserve 6.97 GiB and
process VRAM 7.7 GiB. The 960-step epoch projects to 176.8s. Sampled
process GPU activity was 33.5% on the interval that included the
first loader batch and held scoring, so this profile did not pass.

Keep the full replay and add a measured first-loader stage and a
warm activity window covering updates only. Count each buffered batch
once. Report host loader waits inside the update interval and retain
total launch-to-read timing. No changes to model, owner stream or
scoring. The warm capture reuses the cached updater and prefill
specializations. Use four CPUs, 7.25 GiB host for the actual 5.66 GiB
peak, and 8.75 GiB VRAM for the 7.7 GiB process peak. The floor is the
same 128 full-shape updates, same held read and one capture per shape.
Predict 20–40s of replay, 4–8s held, and 12–85s combined custody,
loader startup and warm capture, with a four-minute cap.

Job 29489 passed the warm spectral profile. Queue was 641.9s and admitted
execution 66.0s, 707.9s launch-to-receipt. Custody took 5.99s, warm cache
capture 28.35s, loader startup 7.56s, replay 11.42s and held scoring 2.37s.
Loader waits inside replay summed to 0.63s. The run reached 89.20 ms/update
at 87.0% warm GPU busy (34 samples), projecting 85.6s for the same 960-step
full pass. Launch-to-result includes setup and teardown. Peak anonymous
host memory was 4.81 GiB and process VRAM was 7.7 GiB. For the first
two-pass tranche, job 29522 declares four CPUs, 6.5 GiB host and 8 GiB
device. At the warm projection, the update floor is about 171 GPU-s.
The suite controller reattached to that queued job after correcting its
submission-log argument collision and kept the already submitted fit.
[Spectral profile](../../data/tmp/np_denovo_20261128/spectral-profile-loader/profile.json)

### 2026-11-28 · First full measured passes

Job 29522 finished two complete zero-dose spectral passes in 519.8s
launch-to-receipt. It waited 313.9s and ran 206.0s after admission. In
the trainer, custody took 6.48s, capture 24.44s, loader startup 5.92s,
updates 147.21s and held reads 7.69s. The two full 960-step passes took
70.83s and 76.38s, including 1.79s of total loader waits. Warm activity
was 95.8% and warm wall was 76.67 ms/update. Process peaks were 7.7 GiB
VRAM and 4.7 GiB anon. Held NLL improved from 0.2164 to 0.1421 across
the two reads. This qualifies the execution path and continues the
fit while held NLL improves.
[First fit tranche](../../data/tmp/np_denovo_20261128/fit-zero/fit.json)

### 2026-11-28 · Clean V5 exact-key control

Join the digest-bound clean offers from job 29494 to the fixed outer
truth keys, independently of loader profiling. At K16 (128 attempts)
and K48 (512 attempts), z_np reaches 6/204 and 11/204 respectively,
with family-bootstrap 95% intervals 0.92–5.59% and 2.51–8.96%. The
410 certified far-only W1 C3 queries reach 208 and 249, with intervals
45.87–55.72% and 55.97–65.38%. The join and 5,000 family bootstrap
draws took 0.27s. These aggregates do not enter checkpoint or arm
selection. Use signed treatment offers to count gains and losses at
each K. [Clean exact-key receipt](../../data/tmp/np_denovo_20261128/clean-baseline-read.json)

Admit the NP 36M treatment's first two full passes alongside the
zero-dose continuation to shorten the critical path to paired reach.
Its 1,920 updates use the same roster, shapes and schedule as job 29522.
Use its measured reservation (four CPUs, 6.5 GiB host, 8 GiB VRAM).
Job 29522 spent 147.2s on the updates, 6.48s on custody, 24.44s on
capture, 5.92s on worker startup and 7.69s on held scoring. Loading
the trained 129 MiB decoder is the only additional input. Predict
190–245s after admission with a six-minute cap. Continue the fixed
held-loss plateau rule.

### 2026-11-28 · Recovery and fixed-shelf localization prediction

Jobs 29541 and 29534 reached held reads at steps 960 and 2,880
before the 360 s attempt limits. Respectively, custody/capture took
7.48/36.43 and 7.39/36.38 s, the first full pass took 242.30 and
239.16 s, and the held reads took 5.42 and 8.80 s. The jobs waited
4,359.64 and 5,110.14 s before admission. Both left atomic restart
checkpoints. Resume with the same data and plateau rule in 29824
and 29825. Two observed passes plus custody, capture and held work
require about 550 s before variance. Set a 15-minute attempt limit
with the same host, CPU and VRAM declarations. This restores the
expected work per tranche without changing selection.

The [fragment localization red-team](2026-11-28_ideate-reach_fragment-localization-challenge.md)
measures core reach and formula changes, leaving fixed-offer
specificity open. Read the existing signed clean z_np offer tables
(128 draws at K16 and 512 at K48). Freeze the same candidates,
draw positions, donor rows and scheduled formula routes first.
Then measure exact reach and MRR against the route-order-only
control with uniform ties within formula. On the family-level
paired bootstrap, predict a nonnegative K16 difference with a
confidence interval that includes zero. At K48 the archived
offer cap is 48, so order alone leaves K48 reach fixed. On the
174 clean V5 K48 and MSG misses and the 131 correctly top-five
routed residuals this is an archive support bound. The shortlist
was proposed by the observed spectrum, which makes the rerank
conditional on that proposal mechanism. The route order still
contains the spectrum signal used upstream by the formula head.
The recipe uses one digest pass and small table joins over at
most 2 × 204 × 48 offers, plus 5,000 query-family resamples.
The floor is ~1 CPU-s, predict 3–10 CPU-s, <.6 GiB anon, zero GPU.
The full specificity contrast needs scores for those same keys
under an independently matched foreign acquisition and fragment
label control, plus a family-matched rival admission ledger.

### 2026-11-28 · Fixed-shelf localization read

CPU job 29828 bound and froze 9,061 and 9,743 signed z_np candidate
rows from the 128- and 512-attempt tapes before opening truth labels.
The blind freeze took 0.018 s and the truth join with paired family
resampling took 0.179 s. The attempt took 1.50 s and waited 0.04 s.
All 204 bags, including the empty acquisition bag, stayed in the
full read. The discarded launch 29827 failed at import in 1 s and
opened no tapes.

| Panel | K / attempts | Shelf exact support | Clean V5 exact reach | Formula-route-only expected reach |
|---|---:|---:|---:|---:|
| All z_np (204) | 16 / 128 | 9 | 6 | 4.848 |
| All z_np (204) | 48 / 512 | 11 | 11 | 11 |
| V5 K48 and MSG misses (174) | 16 / 128 | 2 | 0 | 0.992 |
| V5 K48 and MSG misses (174) | 48 / 512 | 0 | 0 | 0 |
| Above misses with a correct archived top-five formula (131) | 16 / 128 | 2 | 0 | 0.992 |
| Above misses with a correct archived top-five formula (131) | 48 / 512 | 0 | 0 | 0 |

On all 204, the signed V5 order beats the route-only expected
K16 reach by +0.56 pp [−0.52, +1.76]. MRR@16 is .01152 versus .00502
(paired delta +.00650 [−.00284, +.02081]). MRR@48 is .01358 versus
.00757 (+.00601 [−.00324, +.02007]). These family intervals include
zero. Among the 131 routed residuals, 122 carry the exact truth
formula in this Writer's three routes. The two truths in the
128-attempt shelf both rank below K16. Moving every shelf truth to
rank one would recover two from that prefix. The 512-attempt shelf
contains none of the 131 truth keys, so reordering its existing
offers cannot recover those misses.

The paired replay holds candidates, donors, formula routes,
attempts and K fixed. The control orders across formulas by native
route priority and uses uniform ties within each formula. The formula
prior still comes from the observed spectrum upstream. The archive supplies one observed-spectrum
score per key, with no family-matched rival assignment, foreign
score on the same key, or fragment-label reassignment score.
The registered whole-evidence permutation changes spectral and donor
context together and redraws offers. It tests generation sensitivity
to that joint perturbation and cannot identify fixed-offer graph
specificity. The requested contrast needs blind rescoring of the
same frozen keys under acquisition, precursor and adduct-matched
foreign spectra and a fragment-label control.

[Blind freeze](../../data/tmp/np_denovo_20261128/specificity-archive-freeze.json) ·
[Audit script](../../data/tmp/np_denovo_20261128/specificity_archive.py) ·
[Paired result](../../data/tmp/np_denovo_20261128/specificity-archive.json)

### 2026-11-28 · Matched-dose held prior curve

Read the held scalar from each released graph-only EMA checkpoint.
All four checkpoint hashes matched their prior receipts. Both
training populations use the same 838 held measured-owner formula-only
rows, bound by role digest `ec32fe8cbf8d4f8f1cdbb73499e3151b212366d29f3cdc7d8061b8a7d5c5b832`.

| Graph-only population | NLL at 12M tokens | NLL at 36M tokens | Updates at 12M / 36M | Completed visits at 12M / 36M |
|---|---:|---:|---:|---:|
| Measured-free NP | 1.096835 | .790044 | 570 / 1,707 | 191,969 / 573,763 |
| Measured-owner | .670075 | .372645 | 595 / 1,786 | 292,503 / 878,592 |

These are teacher-forced next-token nats divided by the total
nonpadding target positions. BOS supplies context and EOS counts
as a target. The forward pass conditions on formula and applies
no decode masks. This compares token prediction on the measured
selection distribution. Outer absent-NP generation is still a
separate read. The signed clean issuance archive contains rollout
scores and duplicate-collapsed offers. No signed per-key truth
or candidate teacher-forced tape is available for the NP arms.

NP36 spectral continuation 29824 took 305.0 s admitted, including
6.24 s custody, 33.48 s capture, 5.73 s loader startup, 226.12 s
updates and 11.15 s held reads. It waited 107.97 s in queue. The
two full passes took 152.67 and 73.44 s with 1.12 s total loader
wait. Warm process GPU activity averaged 62.4%, below the 70%
target for this attempt. Held NLL improved from .154801 at step
960 to .128290 and .117911 at steps 1,920 and 2,880. Plateau
remains false. Resume the durable state in 29974. The controller
records sub-target GPU activity and continues fitting under its
720 s per-pass ceiling. The original fast-layer qualification
remains the separately measured 95.8% zero-dose full-pass run.

[NP prior receipt](../../data/tmp/np_denovo_20261128/prior-np/prior.json) ·
[Measured-owner prior receipt](../../data/tmp/np_denovo_20261128/prior-measured/prior.json)

### 2026-11-28 · Sample versus issuance prediction on the frozen far residuals

The [independent formula-prior score read](2026-11-28_ideate-reach_far-prior-selectivity.md)
finds +1.80 [.05, 3.80] sequence nats for NP36 versus measured36
on 109 certified far z_np residuals, but −2.50 pp [−8.71, +3.54]
in same-formula pair wins. Register these 109 as a nested descriptive
slice using the digest-bound residual and whole-prior lower-bound
tables. Report exact raw support by nested 64/128/256/512 attempts
and compare it with issued K16/K48 at the original paired budgets.
Read the primary reach result first. Freeze all draw and offer tapes
before truth joins. Retain all 204 query rows in the full read and
use one exact-key definition throughout.

Predict the clean 512-attempt raw support adds at most two of the
109 beyond issued K48, and the NP36 treatment's raw increment over
clean is at least as large as its issued K48 increment on that slice.
A raw hit needs a completed finite-score drawing and the certified
route formula. Use the repository's exact `keys_sharing` prefilter
against each query's signed truth to avoid tautomer normalization of
known nonmatches. This diagnostic uses the late truth only to count
support. The floor is decoding the at most 103,936 completed token
strings per arm and one bulk cache/composition pass. Forecast 20–80
CPU-s and 0.8–1.6 GiB anon per arm, four CPUs and 2.5 GiB cap, zero
GPU. Preserve fixed-key real/foreign scoring as a separate experiment.

### 2026-11-28 · Raw support of the clean control

| z_np scope | Raw 64 / 128 / 256 / 512 | Issued K16 / K48 |
|---|---:|---:|
| All 204 bags | 7 / 9 / 14 / 15 | 6 / 11 |
| 109 certified far residuals | 1 / 2 / 3 / 3 | 0 / 0 |

The far raw ceiling on the clean 512-attempt tape is three additional
truths beyond issuance, above the prediction of at most two. Even
putting each at rank one yields only 3/204 on the full z_np roster.
The same formula, completion, finite-score and exact-key requirements
apply to raw and issued candidates. Every issued hit was independently
found by the raw scan at its matched attempts. This bounds the reach
available from reordering the existing clean draws.

CPU 29991 took 5.69 s after 0.04 s queue. An audited replay with the
script and raw/issued donor bytes bound (29997) reproduced every count.
It took 3.52 s after 0.03 s queue. The latter used 2.22 CPU-s and
.248 GiB peak anonymous memory. Binding and labels took .033 and
.041 s, decoding .505 s, and the cached exact screen and joins
1.372 s. The paired bootstrap takes under .01 s. The treatment read
is wired to run after primary matched-K reporting once the signed
plateau and issuance receipts exist.
[Exact screen script](../../data/tmp/np_denovo_20261128/sample_vs_issue.py) ·
[Control receipt](../../data/tmp/np_denovo_20261128/sample-vs-issue-clean.json)
