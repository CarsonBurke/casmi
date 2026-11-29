---
date: 2026-11-28
line: specworld
arm: specreader-frag-quarter
status: completed
result: "Quarter reader W1 MRR@25 .258 vs Forward-v4.0 .457 (paired -.200 [-.224, -.176]), SwapGuard perm .111 fails. Frozen-Forward anchor plus listwise residual: W1-200 +.00049 [-.0025, +.0042] at epoch 1 and -.00068 at epoch 2 as the anchor scale rose to 3.78; -.00025 [-.0104, +.0100] over the five-checkpoint Forward ensemble. Stopped."
topics: architecture, forward-model, neural-ranker, shortcut-leakage, eval-protocol, speed
code: scripts/specworld/train_fragment_reader.py, scripts/specworld/score_fragment_reader.py, scripts/specworld/diagnose_fragment_reader.py, scripts/specworld/gap_fragment_reader.py, scripts/specworld/anchor_fragment_reader.py, scripts/specworld/train_residual_fragment_reader.py, scripts/specworld/stack_residual_ensemble.py
scratch: data/tmp/specreader_frag_quarter_20261128
---

## 2026-11-28: Quarter-data fragment reader

Predict conditional W1-disjoint MRR@25 of .500, a paired +.043
over Forward-v4.0 and +.088 over Physics v5 on their 1,181 locked
competitive bags. Predict strict SwapGuard perm at most .090 and
rho at most .12. The [full-data registration](2026-11-28_specworld_specreader-frag.md)
preserves the .5574 project bar. This checkpoint trains on the
quarter-data fold 0 roster only. Select the endpoint from an internal
validation panel of complete family/copy components from that roster.
The remaining folds and final panels have no role in selection.

Use the sealed 60,941 owners with all signed acquisitions. Audition
two rotating candidates per source when available, retaining the
current reader's top rival per source with a deduplicated denominator.
The bounded challenger bank takes up to four catalogue, three Writer
and three edit proposals per owner, with both catalogue head and tail
entries. Source rank determines that bank and never enters the score.
Use signed reciprocal training swaps to penalize confident and
correlated scores under wrong spectra. Score the fixed right and
permuted NP500 table after checkpoint selection. Keep H2 sealed.

The preparation floor is one lookup for each distinct admitted
drawing, exact three-cut geometry for uncached drawings, one full
peak feature and formula annotation pass per distinct acquisition
and recipient condition, and one owner-range audit. Drawing prep
forecasts 300–1,800 CPU-s, 2–4 GiB peak anon and a 6G cap.
Acquisition prep forecasts 700–3,500 CPU-s and 2–5 GiB peak anon
with a 7G cap. Both producers use four CPU slots under host admission.
Mapped columns keep per-batch memory
below the resident input floor even though successive owner visits
share the same physical peak and fragment tapes.

The [sealed fold 0 check](2026-11-28_specworld_specreader-frag.md#shared-fold-0-three-source-debug)
used 16 owners per captured step at 16.13 ms wall, implying about
61 GPU-s per 60,941-owner epoch on that geometry. The live target
is at most 182.5 s per quarter epoch and at least 70% active
training GPU samples. The floor is one reader forward per selected
candidate/acquisition instance, one graph encoding per distinct
drawing in a tile, one sparse native window pass, and one backward
per owner visit. Forecast 65–140 useful GPU-s per quarter epoch.
Log online CPU collation, CUDA intervals, GPU activity and epoch
coverage separately from compilation and validation. The fit must
reach a validation plateau before issuing a checkpoint for the
external read.

### Locked quarter replay preparation

Replay only the 1,181 W1-disjoint competitive truth-formula bags and
both complete signed 500-bag NP500 table views. Use the same drawing
and acquisition identities as Physics v5 and Forward-v4.0. Preserve
every stored peak and every acquisition. Recover three-cut overflow
records from signed atom and bond arrays, with total hydrogen parity
before enumeration. Bind per-acquisition scores to signed stage
ordinals before reducing ranks or reading SwapGuard.

The CPU floor is one scan/formula annotation per distinct slot, one
exact repair per selected capped drawing, and one pass over the
three instance maps. Forecast 30–180 CPU-s and 1–3 GiB anon, with
four CPUs, 5G cap and 180 s admitted wall. The GPU floor is one
graph/fragment encoding per distinct drawing in a tile, one peak
encoding per distinct acquisition view, and one native sparse window
pass per candidate acquisition. Forecast 10–60 useful GPU-s plus
compilation and reads. Budget three CPUs, 5G scope/6G mlq memory,
5 GiB VRAM and 240 s admitted wall. Read only a plateau-qualified
quarter endpoint.

### Live fit-path qualification

Use two common static native capacity tiers with parallel pinned
collation. Keep owner bags whole. If a single owner exceeds the
heavy tier, accumulate every acquisition's score and take the exact
two-pass derivative of the full bag loss. Use 384 real scheduled
updates at zero learning rate to qualify staging, graph replay, and
rotating mining without an endpoint. Forecast 6–16 useful GPU-s,
up to 250 s for both shape captures and tail specialization, 3–4.5
GiB host anon and up to 7 GiB device. Declare 4 CPUs, 5G GPU scope,
6G mlq memory, 8 GiB VRAM and 330 s admitted wall.

The fit and plateau split is 59,741/1,200 owners, holding intact
signed family/copy components. Remove selection truth keys from
gradient proposal lists and discard training swaps that cross the
split. The checkpoint retains the best EMA by fixed validation
listwise loss. Stop after three consecutive checks without at least
.001 improvement. The validation panel never uses W1 or SwapGuard.

Job 29375 builds the drawing bank, 29380 the acquisition bank and
29381 the held geometry. Profile job 29382 waits for both training
banks under mlq priority 2.

### Quarter plateau admission

The training lease depends on the identical-input live profile.
Require at least 70% warm process GPU activity and a projected
quarter epoch of at most 182.52 s. Reserve four CPUs, 5G host scope,
6G mlq and 8 GiB device for the warmed run. The lease budget uses
20 quarter epochs at the 140 s useful-work forecast, roughly 15 s
per fixed-loss read, and 250 s for capture and startup variance.
A transport interruption resumes the sealed epoch state. Only a
plateau publishes the selected weights and admits held scoring.

Fit job 29393 depends on live qualification and held scoring job
29394 depends on the plateau and locked geometry. The final CPU
read projects comparator rows and resamples paired formula clusters.
The floor is one exact key rank per registered competitive bag and
the signed right/wrong comparison for every NP500 guard query.
Forecast 3–15 CPU-s and under 1.5 GiB anon. Reserve two CPUs, a
2.5G cap and 40 s admitted wall.

### Drawing bank receipt

Two available CPU slots admitted job 29375 with its existing 6G cap.
It staged 615,876 distinct exact three-cut drawings for all 60,941
owners and 570,755 owner/negative cells. It reused 50,234 proposal
drawings from the native V4 store and recovered exact three-cut
geometry for 5,014 proposals that exceeded cached support. The
17.63 GiB pack contains 432,556,218 fragment records and cost 545.90
CPU-s and 3.02 GiB peak anon.
[Drawing bank manifest](../../data/tmp/specreader_frag_quarter_20261128/drawings/manifest.json).

An epoch descriptor census from these drawing offsets and signed
peak counts packed 4,827 owner steps. It assigned 4,335 common
tiles with a median 16 owners and 492 heavy tiles including 112
split tails. The 182.52 s scaled budget implies 37.81 ms per step
including host staging on that schedule. GPU qualification is pending.

The focused engineering suite passed all 20 cases. The fit-specific
suite then passed five cases including the live admission check.
The final CPU read is job 29395 and depends on held scoring.

### Acquisition and held-plan receipts

CPU job 29380 staged all 400,425 right acquisitions and 167,034
signed wrong slots. It retained 91,180,795 peaks including every
peak of the longest 512-peak scans. Four CPU slots used 340.74
CPU-s and 1.19 GiB peak anon.
[Acquisition manifest](../../data/tmp/specreader_frag_quarter_20261128/acquisitions/manifest.json).

CPU job 29381 used one available CPU slot, 32.31 CPU-s and .89 GiB
peak anon. The W1 replay binds 327,674 candidate/acquisition terms
on the 1,181 competitive bags. The right and permuted NP500 views
bind 171,915 and 167,285 terms. All three lanes now have exact
three-cut geometry and every measured peak.
[Held-plan manifest](../../data/tmp/specreader_frag_quarter_20261128/held-plan/manifest.json).

### Live profile failure and host collation repair

Live profile 29382 completed 384 zero-rate updates but missed admission.
Warm steps took 115.2 ms wall with 12.8% warm GPU activity, projecting
a 556 s quarter epoch against the 182.5 s limit. Fit 29393 therefore
refused to start, and held scoring (29394) and the read (29395) were
skipped. The GPU carried about 15 ms of work per step and spent the rest
waiting on host collation.

A serial CPU profile (29443) found 260 ms of wall per tile against
95 ms of CPU, with 560–1,250 major faults per tile that persisted when
the same 60 tiles were re-read. Both banks sit on btrfs with zstd, and
every extent of the drawing and annotation columns was compressed. The
trainer advises these maps as random-access, so each 4 KiB fault
decompresses a whole 128 KiB extent and caches only one page. The
per-owner Python expansion and memmap slicing cost about 15 ms more per tile.

The repair has three parts:
- `disk.mkdir_uncompressed` marks bank directories no-compress (`chattr +m`),
  and all three producers now use it.
- `relocate_fragment_reader_bank.py` rewrote both quarter banks byte for byte.
  It verified every file's SHA-256 and resealed the identities. The run took
  98 s of wall and 59 CPU-s for 37.2 GB.
- A compiled `expand_instances` replaces the per-owner loop. Roster columns
  are loaded into memory, and `prefetch` issues `MADV_WILLNEED` for the
  records and annotations of tiles 16 positions ahead of collation.

| Bank | Serial cold | Serial warm | 3-worker prefetch | 4-worker prefetch |
|---|---|---|---|---|
| zstd (29462) | 190.2 | 49.5 | 74.2 | 62.5 |
| uncompressed (29461) | 17.7 | 2.1 | 6.1 | 7.5 |

Values are milliseconds of wall per tile. The uncompressed bank had no
major faults in the serial passes. Its pages may still have been cached
from the rewrite, so the live profile measures the steady state. The
live profile (29466) uses the relocated banks. It chains to fit 29467,
held scoring 29468 and the paired read 29469.

### Plateau fit receipt

Profile 29484 on the relocated banks measured 15.75 ms per warm step and
88.9% GPU activity over 2,000 zero-rate updates. That projects a 76 s
quarter epoch. The earlier 384-step window ended inside warmup once
steps were six times shorter. Fit 29519 reached the plateau at epoch 26
after 125,267 AdamW and EMA updates. Best validation listwise loss was
1.0463 at epoch 23; uniform over seven cells is 1.95. The fit used
5,131 s of wall, 5,151 CPU-s and 3.49 GiB peak anon.

Throughput depended on GPU co-tenants. An uncontended epoch (25) took
77.2 s at 15.79 ms per step and 92.2% busy. Epochs that shared the GPU
with up to four processes took 98–473 s. Over the whole run, warm
process activity averaged 37.4%, below the 70% target. Pressure
harness 29582 kept collation at 9–12 ms per tile under that load, so
the shortfall was GPU time-slicing, not host staging.

### Held score and paired read

Held score 29520 failed before scoring. The scorer passed numpy int64
capacities into `RaggedShape`, and dynamo traced them as symbolic sizes.
The guard `Eq(u4//(8*s31), 0)` then failed inside the fragment encoder's
RMS norm. The trainer already passed Python ints. The fix (31a7e277)
does the same. Rerun 29682 scored all three lanes with 2.5 GiB peak anon
and 1.3 GiB device. Read 29683 used .83 GiB anon.

| W1 disjoint, 1,181 bags | MRR@25 | Paired vs Forward-v4.0 |
|---|---|---|
| Forward-v4.0 | .457 | |
| Physics v5 | .412 | -.045 [-.062, -.029] |
| Reader | .258 | -.200 [-.224, -.176] |

On the 470 NP500 table bags the reader scored .461, against .625 for
Forward-v4.0 (paired -.163 [-.201, -.126]). SwapGuard fails on perm
MRR, .111 against the .090 limit. Median rho is .114, which passes the
.12 limit. The prediction of .500 was off by .24.

### Roster/W1 gap diagnosis

SpecReader B reached validation MRR .59 and W1 .24 on the same shared
roster. That pattern suggests the reader learned the roster rather than
the spectrum. The fit's validation bag holds the truth and two rivals
per source, so its loss cannot be compared with W1 MRR.
`diagnose_fragment_reader.py` (job 29686) instead scored the whole bank
of every validation owner. The bank has at most four catalogue, three
Writer and three edit rivals. It also scored 1,200 sampled training
owners, under both their own spectra and a signed donor's spectra. A
candidate's score never depends on its bag mates, so two audition
visits cover the bank. Revisited drawings agree within .14 on scores of
median magnitude 14. The job took 15 CPU-s and 2.0 GiB anon.
`gap_fragment_reader.py` then ran the CPU 2x2 in 7 s.

| Panel | Rivals | MRR | Chance | Rivals beating truth |
|---|---|---|---|---|
| Training owners | whole bank | .725 | .290 | 8.8% |
| Validation owners | whole bank | .681 | .290 | 10.4% |
| Validation owners | catalogue | .881 | .455 | 7.2% |
| Validation owners | Writer | .720 | .556 | 27.7% |
| Validation owners | edits | .960 | .521 | 3.1% |

Under donor spectra the training-owner bank falls to chance: .273
against .290 for the whole bank, and .456 against .454 for catalogue.
Only 22 validation owners have a held donor, and they agree (.249
against .290). The red-team correction below shows this
is the null loss's target, not evidence of spectrum reading. Its training and validation figures differ by
.044, so it does not overfit the training queries.

W1 bags average 111 distinct rival keys of the truth formula. Cutting
each bag to uniformly drawn rival keys separates pool size from the
query set. Values are means over 20 draws.

| W1 rivals per bag | Chance | Forward-v4.0 | Physics v5 | Reader | Reader minus Forward |
|---|---|---|---|---|---|
| 4 | .457 | .844 | .827 | .778 | -.066 |
| 10 | .276 | .746 | .720 | .639 | -.107 |
| 32 | .120 | .602 | .568 | .443 | -.160 |
| all (111) | .042 | .457 | .412 | .258 | -.200 |

With ten rivals the reader reaches .639 on W1 queries. That is close to
its .681 on validation banks of the same size, so most of the
val-minus-W1 gap comes from pool size rather than a query shift. The
deficit to Forward still grows with the pool. The size-free rate shows
why: W1 rivals beat the reader's truth 16.1% of the time, against 11.7%
for Forward-v4.0 and 12.8% for Physics v5. Roster catalogue rivals beat
it only 7.2% of the time, and graph edits 3.1%.

The bank therefore under-samples the rivals W1 asks about. It keeps four
of the roster's forty same-formula catalogue isomers per owner. Half of
its rivals are edits, and the reader already separates nearly all of
them. Writer rivals are the only hard ones, and they are not
catalogue-like. The listwise loss over seven cells never sees the
breadth of a 111-rival same-formula pool.
The proposed next fit is a fix to the negatives, not more compute:
- Bank the roster's full catalogue depth (V7 head 32 plus tail 8 per
  owner).
- Widen each owner's training bag so that most rivals are same-formula
  catalogue isomers.
- Keep Writer rivals and drop most edits.

Do not run the full-V4 fit on the current bank. It would reproduce this
failure at four times the cost.

### Shared paired sample and Arm B's cause

Arm B found the same cause with a near-truth cut. W1 slates sit near
their truth, with median WL similarity .38. The training rosters sit
at .16–.22. On a validation owner's own 63 nearest same-formula rivals,
Arm B's reader falls from .82 to .39. On Arm B's deterministic 200-bag W1
sample (`66099cb7…`), this quarter reader scores .333 against .583 for
Forward-v4.0, a paired -.251 [-.308, -.196] over 196 formula clusters.
Of the 200 nearest-63 validation owners, 57 belong to fold 0 and 54 of
those were training owners in this quarter fit. Only the other 143 are
held queries for this checkpoint.

### Red-team correction to the gap diagnosis

An independent review found three overclaims in the diagnosis above.

- **The donor test does not show that the reader reads the spectrum.**
  The null loss trains donor-spectrum scores toward uniform. Under donor
  spectra the reader's per-owner score spread is .04, against 2.0 under
  right spectra. "At chance" is therefore the training objective being
  met. A reader that detects a mismatched spectrum and then outputs a
  constant could still use a pool prior under right spectra. Only 22
  validation owners have a held donor, which is too few to read. The held
  test is SwapGuard. There the reader's permuted-spectrum MRR (.111) is
  above Forward-v4.0 (.096) and Physics v5 (.090), although its
  right-spectrum MRR is far lower.
- **The cut does not separate queries from rivals.** It varies only pool
  size. Validation banks are half graph edits, while W1 cuts are
  same-formula catalogue keys, and Forward-v4.0 was never scored on the
  banks. Arm B's full 2x2 is the better evidence on query shift: about
  .04 for its reader.
- **The failure is not confined to hard near rivals.** Forward-v4.0 ranks
  114,765 W1 rival keys below the truth. The reader loses to 13.2% of
  them, which is 15,202 of its 21,086 losses. Median per-bag loss is .074
  for the reader and .024 for Forward-v4.0. The truth falls in the bottom
  half of 8.0% of W1 bags, against 1.1% of validation banks.

The reader is broadly weaker than Forward-v4.0 on W1, not only on
near-truth isomers. Near-first negatives are still the next data change,
because both arms trained on rivals far from their truths. They are not
expected to close the gap on their own.
- The next fit must report the reader's per-source right- and
  wrong-spectrum MRR. Generated rivals are always negatives, so a reader
  that separates generated from catalogue drawings has a shortcut.
- It must also report the same-precursor donor guard on held owners.

### Where the W1 deficit sits, and the contingency

The lead held the near-first bank until Arm B's near-first refit (29577)
reports. If near rivals do not close most of the W1-200 gap, this reader
family needs a different idea. These CPU reads of the quarter W1 scores
locate the remaining deficit.

**Fragment count is not the cause.** The reader's score sums
fragment-peak explanations, so drawings with more fragments could win
on that alone. They do not. The median per-bag Spearman between score
and log fragment count is -.057 for the reader, against .047 for
Forward-v4.0. The reader loses to 16.0% of rivals with more fragments
than the truth and 18.3% of rivals with fewer. Forward-v4.0 loses to
9.5% and 9.2%.

**The deficit grows with the number of acquisitions.**

| Truth acquisitions (median) | Bags | Forward-v4.0 | Reader | Delta |
|---|---|---|---|---|
| 1 | 308 | .277 | .154 | -.123 |
| 2 | 324 | .444 | .269 | -.175 |
| 3 | 297 | .553 | .318 | -.236 |
| 4 | 252 | .582 | .301 | -.281 |

Forward-v4.0 gains .31 from one acquisition to four, and the reader
gains .15. By atom quartile (medians 19/23/27/44.5) the delta is
-.237/-.251/-.218/-.075, so large molecules are not the problem. The
reader sums uncalibrated per-acquisition logits, and its bag-level
listwise loss never asks those logits to be comparable across
collision energies. That reading is confounded with whatever else
differs between bags with many and few acquisitions.

A fixed fusion, the within-bag z-score of Forward-v4.0 plus .25 times
the reader's, scores .476 against .457. The weight was chosen from three
values on W1 itself, so this is an optimistic diagnostic and not a
result. The complementary signal is about .02, far below the +.10 bar.

**Contingency: a normalized fragment-assignment likelihood.**
- **Score.** Replace the discriminative per-acquisition logit with a
  per-peak mixture. Each observed peak's intensity is explained by the
  candidate's enumerated fragment ions. Their weights come from a
  softmax conditioned on collision energy and the encoder, plus one
  learned rearrangement or background slot. Each weight is multiplied
  by the native mass kernel. A candidate's acquisition score is the
  intensity-weighted log-likelihood of its peaks.
- **Why it should help.** The weights sum to one per candidate, so
  extra fragments dilute mass instead of explaining peaks for free.
  Per-acquisition log-likelihoods then add correctly across collision
  energies, which targets the acquisition-count deficit directly.
- **Training.** The same likelihood gives dense peak-level supervision:
  91M signed peaks in the quarter bank, against one bag label per owner.
  Pretrain on the truth's peak likelihood, then fine-tune with the
  listwise loss on summed log-likelihoods.
- **Prediction.** W1 MRR within .05 of Forward-v4.0, with the
  acquisition-count trend in the delta gone. It would gain over
  Forward-v4.0 only where enumerated cuts separate isomers that
  Forward-v4.0's spectrum prediction blurs.
- **Kill criterion.** If the gain cannot reach the +.10 bar, the
  fragment signal belongs in ranker-union as a residual on
  Forward-v4.0, not in a standalone reader.

### Frozen-Forward residual arm: anchor parity and near-first bank

The lead approved a second arm to run whatever Arm B's refit shows. It
scores a candidate as frozen Forward-v4.0's per-acquisition
log-likelihood plus a fragment-reader residual. The residual starts at
zero and is trained listwise against near-first rivals. The arm keeps
Forward-v4.0's additive composition across collision energies, the
quarter reader's weakest point. It also avoids the three defects that
made the warm-started v4.1-disc lose standalone:
- the listwise loss sharpened Forward's own emission logits,
- its training stream was mostly E180 with truncated peaks,
- its rivals were far from the truth.

Parity job 29709 scored the locked W1 lane through this arm's
`RaggedCollator` path with the served checkpoint (`f6bc1985…`). Exact
repairs were scored as their native records. All 132,312 cells were
covered with identical acquisition counts. The job used 2.6 GiB peak anon.

| W1 rows | Rows | Median absolute difference | Rows differing by more than 1 |
|---|---|---|---|
| Every acquisition at most 128 peaks | 63,366 | .003 | 0% |
| An acquisition above 128 peaks | 68,946 | .94 | 47.8% |

The served spectra keep each acquisition's 128 strongest peaks, while
this bank keeps up to 512. With every peak, W1 MRR@25 is .446 against
the served .457. Below the cap, the two paths agree to bf16 noise. The
anchor therefore uses the served input law (128 strongest peaks and
their native14 features). The residual still reads every peak.

The near-first drawing bank (job 29716) takes Arm C's import of Arm B's
pool `4caada7f…`:
- The 32 nearest rivals for each training owner and 63 for each
  validation owner. Validation owners are 1,124 in fold 0, from
  6,154 overall under copy closure.
- 1,941,310 cells over 1,412,731 distinct drawings for all 60,941 fold 0
  owners.
- It reuses the quarter bank's exact repairs. The quarter acquisition
  bank is reused unchanged, since it depends only on owners and
  formulas.
- Forecast 1,000–3,000 CPU-s, 5–8 GiB peak anon and about 40 GB packed.

The validation owners' banks carry the nearest-63 proxy cell, and
Forward-v4.0 is scored on that same cell.

Gates every epoch:
- the paired W1-200 delta against Forward-v4.0's .583,
- anchor-only and anchor-plus-residual MRR,
- per-source MRR under right and wrong spectra,
- the same-precursor donor guard.

Stop if the epoch-one paired delta is at or below zero. The target is
+.10.

## 2026-11-29: Frozen-Forward anchor and listwise residual, stopped at epoch 2

Job 29803 scored the frozen Forward-v4.0 anchor once for every banked
(owner, candidate, acquisition) instance under the served input law. The
pass covered 18,611,743 instances in 23,348 tiles with no splits,
including 75,468 native-record instances for exact repairs. The anchor
pass took 678 s, served spectra 15 s and native repairs 11 s. Peak memory
was 5.7 GiB (2.3 GiB anon). Every value was finite.

Fit 29804 added a zero-initialized gated reader score, a learned log
scale on the anchor and a domain embedding. It trained on Forward's
anchored right-spectrum listwise loss and used the donor null on the
residual. Each training visit sampled 15 of up to 32 near-first rivals.
Validation used 63 rivals for each of 1,124 owners. The lead raised the
job from priority 2 to 3 after it had been queued for about five hours.

| Epoch | Val loss | Val anchored / anchor MRR | W1-200 | Paired vs Forward .58329 | Gate | Anchor scale |
|---|---|---|---|---|---|---|
| 1 | 1.4265 | .8155 / .8136 | .58378 | +.00049 [−.00251, +.00418] | −.035 | 3.12 |
| 2 | 1.4906 | .8150 / .8136 | .58262 | −.00068 [−.00190, +.00035] | −.052 | 3.78 |

The wrong-spectrum lane barely moved: anchored .0618 against .0620 for
the anchor alone at epoch 1. Epoch 1 trained 10,736 steps in 366 s,
including compilation, and its read took 44 s. Warm steps averaged
25.0 ms with 71% GPU busy, or 55% over the whole epoch. Epoch 2 took
237 s at 22.1 ms/step and 76% busy. Epoch 1 passed the kill rule by
+.0005. The lead stopped the fit during epoch 3 to release its 12 GiB
for the fwd_ens v8 tapes. `selected.pt` is the epoch-1 EMA and
`last.pt` is epoch 2. `epoch-ledger.jsonl` is the fit's stdout ledger.

The residual was then added unchanged, with its fitted anchor scale, to
ideate-system's fixed five-checkpoint Forward ensemble on the same 200
bags ([ensemble record](2026-11-28_ideate-system_forward-checkpoint-ensemble.md)).
CPU job 30359 and `stack_residual_ensemble.py` verified each score tape
against the ensemble receipt's digests. Stock reproduces .58329 there,
and the ensemble alone scores .61863, +.0353 [+.0044, +.0676] over
stock. Ensemble plus the epoch-1 residual scores .61838, a paired
−.00025 [−.0104, +.0100] against the ensemble. The residual does not
reproduce the ensemble's correction either. Its per-row score
correlates −.018 with the ensemble minus stock, and per-bag gains
correlate .16. CPU job 30368 ran the same read on epoch 2's residual.
Ensemble plus residual scores .62324 there, a paired +.0046
[−.0010, +.0126] over the ensemble, while the same residual scores
−.00068 on stock. Its correlation with the ensemble's correction is
.017. The sign flips between epochs and between anchors, and every
interval spans zero, so I read both stacks as noise rather than
complementary signal.

The anchor's scale tripled while the gate stayed near zero. The
listwise loss therefore fell mainly by sharpening Forward's own ranking,
and the reader's term added little beyond noise. Two epochs on one
anchor cannot rule out a residual that needs longer training or other
inputs. They do show that this objective has a temperature shortcut,
and that it fit none of the checkpoint variance the ensemble removes.

Failure locus: objective. The frozen-Forward listwise residual learns
only a temperature, and the variance the ensemble removes is not
learnable by a residual head on one Forward.

[Anchor](../../data/tmp/specreader_frag_nearfirst_20261128/anchor/manifest.json) ·
[Fit ledger](../../data/tmp/specreader_frag_nearfirst_20261128/residual-fit/epoch-ledger.jsonl) ·
[Ensemble stack](../../data/tmp/specreader_frag_nearfirst_20261128/stack/epoch1.json) ·
[Epoch 2 stack](../../data/tmp/specreader_frag_nearfirst_20261128/stack/epoch2.json)
