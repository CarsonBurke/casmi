---
date: 2026-11-28
line: np-denovo
arm: prior-dose
status: running
result: unknown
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
