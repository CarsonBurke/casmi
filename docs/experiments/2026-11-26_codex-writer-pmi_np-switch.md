---
date: 2026-11-26
line: codex-writer-pmi
arm: np-switch
status: completed
result: "V2 fails NP500 permutation (.17850 canonical, .14311 live, .16210 frozen), W1 disjoint remains flat (+.00004), and 256-draw recall@100 drops .354 to .280 NP500 and .23848 to .15718 clean_z. Fixed-pool PMI improves on W1 (+.10538) and C3 (+.02585 NP500, +.00898 clean_z)."
topics: writer, training-recipe, shortcut-leakage, c3-absent-truth, generation
scratch: data/tmp/codex_writer_pmi_20261126/v2
---

## 2026-11-26 · Rival admission prediction

The [first PMI-margin fit](2026-11-26_codex-writer-pmi_discriminative-margin.md)
raises frozen-PMI NP500 table permutation MRR from .1341 to .1755
and shifts W1 disjoint fusion by −.0020. Its 0.86% verified NP
decoy dose permits a membership shortcut. This comparison cannot
attribute the permutation change to any one part of the fit.
The [strict S3 ancestry audit](2026-11-24_iso-unified_lists-s3-ancestry.md)
provides exact same-formula one-switch drawings with an existing
geometric series screen. Bind its series inputs to the V4 rival
witness and filter product keys under the inherited writer guard.

Expect at least 64 fit queries and 16 development queries with both
an NP-member catalogue rival and an independently verified direct
switch from the measured owner. Both truth owners in every reciprocal
same-ion and same-formula pair must have verified catalogue membership
and disjoint native copy groups. Use COCONUT/LOTUS flags for that label.
Report separate measured peer, NP catalogue, and switch doses.
Use no unmatched catalogue backfill. Source token arrays from the
cached C2 drawings and directly tokenize certified switch spellings.
The prediction for the admitted CPU bundle is 45 CPU-s and 1.5 GiB
anonymous peak. The minimum is one projected join of signed owners,
rivals and switch keys plus one pass to gather the selected spectra,
token tapes and donor slots, about 25 CPU-s and 0.8 GiB resident by
the first arm's admission trace. Declare 2.5 GiB and four CPU threads.

## 2026-11-26 · Objective prediction

Start again at the sealed analog v4 24k parent. Keep the same
frozen encoders and frozen formula-only null. Train with listwise
PMI, twice the first arm's reciprocal spectrum contrast, a direct
Huber penalty on swapped-spectrum truth logp above the frozen
null, and six times the first arm's per-token truth CE anchor.
The direct penalty supplies a gradient even when the correct
spectrum's truth probability already beats the swapped probability.
Below the null the penalty is zero. Both paired acquisitions have
empty analog context so the contrast varies spectra alone.
The stronger anchor addresses the measured loss of generation
reach. Neither contrast guarantees transfer to held permutations.
Expect lower held permutation MRR than the first arm and a smaller
generation recall loss. The .100 gate may still fail under changed
formula families and sparse scans. The exact fit dose and readout
will be registered after measuring cohort capacity.

## 2026-11-26 · Admitted dose and warm profile prediction

CPU 27059 found 3,074 admitted measured NP owners with a usable
signed switch and 6,120 switch drawings. Among 768 formula groups
with at least two eligible owners, 129 groups had an exact cached
NP catalogue drawing. After copy-disjoint and same-ion pairing,
148 pairs survived. Seal 256 fit queries from 102 formulas and 16
development queries, with 782 scans total. Exactly two of three
rivals in each menu are verified NP members (measured peer and
catalogue NP). The third is the owner's exact same-formula switch.
The union contains 685 physical metric keys, zero under the
combined writer/outer embargo. Fit is 99.61% non-Enveda and
development is 100% non-Enveda. The pack used 13.27 CPU-s inside
the recorded scope, peaked at 0.88 GiB anonymous, and is 9.3 MiB.
See [admission](../../data/tmp/codex_writer_pmi_20261126/v2/admission.json).

Fit for four passes through the 16-batch training cohort, 64
updates at 1e-5. Use the first 28 updates as the profile prefix.
The small cohort and four-column roster test whether the changed
objective transfers under this measured dose. Right and wrong
truth logp, frozen null, and token CE are reported separately.
Predict at least a 5-nat reduction in the development wrong-score
excess with a right-score drop no larger than 10 nats. Predict warm
GPU activity at or above 75% and memory below 14 GiB. Per-update
work is one forward/backward reader pass for 64 rows plus a
four-term reduction, about .02–.04 CUDA-s instead of v1's .0471
for twice as many roles and nonempty context. The warm 18-update
window therefore needs .36–.72 CUDA-s. Allow 150 lease-s for
first compilation of this smaller shape, setup reads and explicit
checkpointing. Declare 3,050 MiB host and 10.5 GiB VRAM from the
previous 2.35 GiB and 8.87 GiB measurements at twice the roles.

### 2026-11-26 · Launch-limited warm profile and graph retry

GPU 27064 recorded .3761 CUDA-s in .6906 warm seconds (54.46%
GPU activity), 4.2 GiB peak process VRAM and 2.47 GiB peak
host anonymous. The smaller 64-role shape used .0209 CUDA-s
per update. The 18 updates launched 20,556 kernels, with
.0175 s/update outside device execution. The eager path misses
the 75% continuation gate. CPU 27065 independently verified all
685 metric keys and the delivered wire. Seven targeted tests
passed. A separate wire audit found zero fit/dev key or copy
roots in common, zero blocked scans and zero native ion/owner
mismatches.

At step 28 on the 16 internal queries, the paired wrong truth
changed −19.0004 → −24.0585 nats and right truth −2.4824 →
−2.2051. The frozen null was −7.6338 nats. The development
PMI MRR changed .7917 → .8438, canonical .9375 → .8750.
These are internal controls over one formula-disjoint batch.
See [eager profile](../../data/tmp/codex_writer_pmi_20261126/v2/run/profile.json).

Retry the same first 28 updates with a CUDA graph around the
forward, objective, backward and AdamW update. Keep the same
batch order and frozen inputs, and check the AdamW step
counter. Predict warm wall .39–.49 s for the same .376 CUDA-s
and at least 75% activity. Require both held-in logp means to
match the eager layout within .02 nats. Predict 5–6.5 GiB
VRAM while the warmed and graph pools coexist and 2.5 GiB
anonymous. Declare 7 GiB VRAM and 3,200 MiB host. Allow
125 lease-s including first graph instantiation and checkpoint.

### 2026-11-26 · Captured profile and continuation checks

GPU 27070 used .3772 CUDA-s in .3834 s, 98.38% warm activity
and 1.80× faster warm updates. Peak process VRAM was 5.1 GiB.
The whole profiled lease used 30 s including setup and checkpoint.
Wrong truth differs from the eager prefix by −.0110 nats and
right truth by −.0215 nats. The latter misses the .02-nat
point tolerance by .0015. Both development ranks are identical.
Check the complete parameter updates and optimizer counters
before continuation. Predict identical frozen and optimizer
step sets, relative update L2 distance below .05 and cosine
above .999. CPU budget 15 CPU-s and 0.8 GiB anonymous for three
memory-mapped parameter traversals and the trainable reductions.
See [captured profile](../../data/tmp/codex_writer_pmi_20261126/v2/run-graphed/profile.json).

If the update audit passes, continue the unchanged captured
prefix to step 64. The 36 steps require about .75 CUDA-s.
Before checkpoint and full-panel reads, expect a 10–35 s GPU
lease and no more than the profiled 2.2 GiB host anonymous
and 5.1 GiB VRAM. Declare 3,000 MiB and 6.4 GiB and allow
65 lease-s for checkpoint loading, capture and publishing.

CPU 27072 caught the audit treating the tied `output.weight`
alias as frozen. The reader's output matrix shares the token
embedding, which is trainable in both prefixes. Repeat the
same audit after requiring storage alias identity in all three
checkpoints and counting the shared matrix once.

CPU 27074 verified all 198 AdamW slots at step 28, 21,379,713
frozen parameters and buffers bitwise unchanged, update cosine
.9999784, and relative update L2 distance .00658. The weight
audit passed. The two prefixes differ at bf16 fitting precision;
the continuation uses the captured prefix exclusively.
See [update audit](../../data/tmp/codex_writer_pmi_20261126/v2/graph-update-audit.json).

### 2026-11-26 · Step 64 and matched transfer prediction

GPU 27076 completed the 64 updates. On the 16 internal development
queries the correct truth changed by −.0613 nats and the swapped
truth by −9.5449 nats. The margin rose 16.5180 → 26.0016 nats
and frozen-PMI MRR .7917 → .8438. Canonical MRR moved .9375 →
.9063. The continuation used 21 lease-s, 4.9 GiB process VRAM and
2.0 GiB anonymous. See
[fit report](../../data/tmp/codex_writer_pmi_20261126/v2/run-graphed/report.json).

Read NP500 right and the independent permutation K64 slate,
the native top30 and Tani < .30 controls, blind/placebo, H1,
clean_z by pool, and the disjoint W1 full-shelf replay. Use the
unchanged v4 reader and prior on identical candidate keys.
Predict a drop versus the v1 .1755 frozen permutation score
and a held score between .11 and .14 (strict gate .100).
Predict W1 fusion within ±.005, with positive transfer as the
promotion criterion. Expect frozen-PMI C3 MRR to rise on the
fixed v4 generated structures. On paired fresh 256-draw
portfolios, predict an absolute recall@100 change between
−.02 and +.01 on both panels. A material recall loss closes
this generator variant and motivates freezing the parent for
subsequent rank training.

The held scorer must execute one canonical teacher read per
eligible spelling and evidence mode, plus one formula-only
read for each PMI case. Use measured v1 lease costs for the
same shapes: 232 s NP500+H1 mixed, 450 s clean_z, 372 s W1,
146 s placebo, and 62 s for fixed C3. Bound each lease from
those readings and their observed contention. Expect 1.5–2.4
GiB anonymous and 2.6–3.0 GiB process VRAM. Both 256-draw
halves have a measured reference cost of ~288 s per lane
and process peaks 8.2 and 8.8 GiB. Bind the existing signed
parent seed rows, parent forward-simulation banks and all
four global RNG lanes. The necessary work is 256 sampled
sequences per query, without any new seed forward pass.
Budget 90 CPU-s, 2.5 GiB anonymous for the candidate query
joins and matched paired read. The generation read at this
dose decides whether full portfolios are worth measuring.

Held score jobs 27081–27086 and the two matched generation halves
27087–27088 use the sealed 64-step writer and the frozen v1 readers.

For a direct W1 PMI read, use the exact disjoint 1,713-query
IsoFormer window and score the parent's formula-only null once
per unique canonical drawing. Subtract that same tape from the
already queued canonical A/B scores. The canonical full-shelf
fusion replay remains the promotion read. Predict a positive
PMI change on the standalone window and a smaller canonical
change. With at most 219,264 window roles before consolidation,
expect 15–35 useful GPU-s, with a 240 s cap for first compile,
model load and tape writing. Declare 2,650 MiB host and 3.8 GiB
VRAM against the native scorer's measured bounds. The two W1
reducers scan the archived full shelf and the projected window.
Use .05 CPU-h combined against about .02 CPU-h for their joins
and family bootstrap, and allow 2.4 GiB anonymous.

### 2026-11-26 · Held NP500 permutation gate fails

CPU 27095 read all 500 NP500 queries under the frozen Kin2
permutation nominations, with the same 246 finite truth rows.
The independently matched K64 read misses .100 under every
score. CPU 27096 replayed the fixed v7 coefficients on 500
NP500 queries.

| NP500 read | Analog v4 24k | V2 | Change |
| --- | ---: | ---: | ---: |
| K64 permuted canonical | .17620 | .17850 | +.00231 |
| K64 permuted live PMI | .13409 | .14311 | +.00902 |
| K64 permuted frozen PMI | .13409 | .16210 | +.02801 |
| Full-DB right canonical | .49014 | .47259 | −.01756 |
| Full-DB right live PMI | .43280 | .45654 | +.02374 |
| Full-DB right frozen PMI | .43280 | .47712 | +.04432 |
| Locked E2E v7 + writer K128 | .67012 | .66207 | −.00805 |

The fusion interval is [−.01853,+.00312]. Relative to v1,
frozen permutation MRR improves .01336 but still worsens the
untouched parent by .02801. An absolute 9.54-nat suppression
on the internal swaps therefore fails to transfer to held
permutation order. The experiment changes cohort, objective and
fit dose together, so it does not isolate the contribution of
each. See [permutation](../../data/tmp/codex_writer_pmi_20261126/v2/held-perm.json)
and [NP500 replay](../../data/tmp/codex_writer_pmi_20261126/v2/held-np500-fusion.json).

For the held permutation miss, compare absolute wrong-score
drift between the truth and its rivals on the common K64
queries with scored truths. Predict wrong-spectrum conditional
scores fall on both groups, but the truth falls no more than
its typical rival. Read the matched live-prior and right-score
changes on the same roles. This query-level reduction reuses
the existing score archives, takes one projected join and
costs under 5 CPU-s and 0.6 GiB resident.

CPU 27105 retained 242 permutation queries with a common finite
truth and rival. Treatment minus parent wrong-spectrum logp
fell 20.53 nats for the truth and 32.85 for its average rival.
Thus the truth's relative wrong-spectrum score rose 12.32 nats
despite absolute rejection. The corresponding truth-relative
drift was +20.35 nats on correct spectra and +3.21 for the live
formula null. This accounts for the direction of the PMI gate
failure on this subset. See
[drift](../../data/tmp/codex_writer_pmi_20261126/v2/held-swap-drift.json).

### 2026-11-26 · Locked W1 and held native transfer

W1 disjoint_1713 full-shelf replay reproduces .598606 for the
parent and .598643 for v2, a +.000037 change with family 95%
CI [−.003681,+.003639]. The writer shelf alone moves .611035 →
.610842. This is effectively flat under the locked coefficients.
See [W1 fusion](../../data/tmp/codex_writer_pmi_20261126/v2/held-w1-fusion.json).

| Native canonical read | n | Analog v4 24k | V2 |
| --- | ---: | ---: | ---: |
| NP500 mixed | 500 | .48445 | .46748 |
| NP500 blind | 500 | .46960 | .44846 |
| NP500 analog placebo | 500 | .46891 | .45011 |
| NP500 top30 | 500 | .47949 | .45602 |
| NP500 Tani < .30 | 239 | .37519 | .36884 |
| clean_z | 738 | .54976 | .54488 |
| z_np | 204 | .31509 | .29202 |
| z_other | 534 | .63941 | .64148 |
| H1 same-formula | 105 | .14211 | .12764 |
| H1 fused | 105 | .21125 | .19823 |

These rows use the native tie/miss rule. The default NP500
permutation reducer above uses the distinct metric-key rule.
The Tani < .30 change is −.00634 [−.02506,+.01397].
See [native panels](../../data/tmp/codex_writer_pmi_20261126/v2/held-native.json).

On unchanged parent C3 identities, the treatment frozen-PMI
self-rank improves NP500 .04432 → .07017 (+.02585
[+.01763,+.03524]) and clean_z .04143 → .05041
(+.00898 [+.00369,+.01489]). Canonical self-rank falls
.17366 → .15850 on NP500 and .06294 → .05974 on clean_z.
The fixed C3+DB read gains +.02427 NP500 and +.00957 clean_z
under frozen PMI. All of these reads keep draw identities fixed.
See [fixed C3](../../data/tmp/codex_writer_pmi_20261126/v2/fixed-c3.json).

GPU 27092 evaluated 215,091 distinct canonical drawings once
for the frozen formula-only tape on 218,896 disjoint window
roles. It used 114 lease-s, 1.5 GiB process VRAM and 1.8 GiB
anonymous. Whole-lease GPU activity was 8%, with the first
compilation unamortized. CPU 27098 left every query in the
denominator and found finite prior for 218,267 roles.

On this fixed W1 window standalone frozen-PMI MRR increased
.25327 → .35865 (+.10538, family 95% CI [+.09445,+.11557]).
Canonical MRR on the window fell .46524 → .44811 (−.01713
[−.02386,−.01004]). V2 frozen PMI remains below the parent
canonical reader on this window. This standalone result uses
the disjoint window directly. The full-shelf locked canonical
fusion above remains flat. See
[W1 PMI](../../data/tmp/codex_writer_pmi_20261126/v2/held-w1-pmi.json).

Read each 256-draw lane as soon as its tape closes, so a queued
clean_z GPU lease does not delay the NP500 recall result. Keep
the same recorded seed and query contract. The two capped CPU
reducers replace the combined wait and perform exactly the
same decode work. Expect about 35 CPU-s for NP500 and 50 for
clean_z, peak below the prior combined 2.46 GiB. Declare
3,350 MiB, four CPUs and 110 s maximum per lane.

### 2026-11-26 · NP500 sampled recall falls

GPU 27087 decoded the 256 original draw slots with the matched
parent seed roster and forward bank. CPU 27117 found NP500
recall@25 .326 → .264, recall@100 .354 → .280 (−.074
[−.104,−.046]), and sample conditional MRR@25 .17314 → .14449.
Recall@256 was .354 → .282. This triggers the
[frozen-generator rank-only arm](2026-11-26_codex-writer-pmi_frozen-rank.md).
See [matched regeneration](../../data/tmp/codex_writer_pmi_20261126/v2/regenerated-256-np500.json).

### 2026-11-26 · clean_z sampled recall and decision

GPU 27088 completed the matched clean_z half. CPU 27118 found
recall@100 .23848 → .15718 (−.08130 [−.10298,−.06098]),
recall@25 .17480 → .13415 and sample conditional MRR@25
.06611 → .05449. Recall@100 falls on z_np (.10784 → .08824)
and z_other (.28839 → .18352). The common parent draw budget
is 256. There is no v2 512-draw treatment estimate. See
[clean_z regeneration](../../data/tmp/codex_writer_pmi_20261126/v2/regenerated-256-clean_z.json).

The treatment misses the .100 permutation gate, yields no
measurable locked W1 fusion lift, and weakens sampling on both
panels. The positive fixed-pool PMI reads do not offset those
failures. Keep the parent generator fixed and test relative
wrong-spectrum discrimination in the
[frozen rank arm](2026-11-26_codex-writer-pmi_frozen-rank.md).
