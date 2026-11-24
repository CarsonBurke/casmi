---
date: 2026-11-23
line: inverse2
arm: wsd-loss-curve-parity-pre-registration
status: stopped
result: cancelled before any arm ran (lead, 2026-11-23 night: no scaling work; WSD parity serves longer or continued training, which no current experiment needs). Measured on the way: at S1-P's shape the device placement needs ~24.5 GiB nvidia-smi (does not fit beside the desktop); the host placement needs 16.4 GiB, with a 177 ms replay and a 262 ms cold-cache step (jobs 24341, 24354)
topics: training-recipe, inverse, checkpoints-ema
brief: archaudit for inverse5; lead's rule (2026-11-23): known-good modded-nanogpt items turn on after a loss-curve parity check, read paired per query
code: branch arch-flags (InverseTrainConfig.schedule / decay_epochs; casmi.training.lr_at "wsd"); main once merged
scratch: data/tmp/inverse2_20261121/arch/ (AUDIT.md section 7: why WSD counts as known-good)
---

## 2026-11-23: WSD against cosine on S1-P's recipe, loss-curve parity (pre-registration)

**Question.** Can the inverse trainer's default decay change from cosine to WSD without a quality loss? WSD is
counted as known-good by mechanism (AUDIT.md section 7): the length of the decay, not the shape before it, sets the
final loss (Hägele et al. 2024). That makes a constant phase reusable: any of its checkpoints can start a decay.
The aim here is parity, not a gain.

**Arms** (S1-P's config, runs/inverse/inverse2-s1-p/config.json, at full length: 7 epochs, warmup 2, min_lr_frac
.05; molecules_on_host true; main's code once mol-on-host and arch-flags are merged; serialised, about 24 GPU-min
each):
- cos: the config as is (schedule "cosine"), rerun at this code, so the pair differs only in the schedule.
- wsd: schedule "wsd", decay_epochs 2.0 (40 % of the 5 post-warmup epochs), lr held at its peak from epoch 2 to 5.
Warmup is left at 2 epochs: shortening it is a separate, quality-level change.
The first arm is declared at S1-P's measured peak plus a margin (molhost reports about 15 GiB reserved with
molecules on the host), and the second at the first's measured peak. Neither is declared above --vram 23.

**Read** (final checkpoints: each arm's final EMA, ema-step{total}.pt, the same rule for both; not epoch selection):
1. np500 fusion: gate 1's primary as in scripts/inverse2/s1b/gate1.py. Fused softmax nats of z(kin2) + z(NP_Score)
   + z(arm joint_mean), wsd minus cos paired per query, compare(): median with a 95 % bootstrap, mean +- se.
2. Paired validation per spectrum: proxy's implementation, one for the line. The trainer saves
   run/val_ranks/ema-step{total}.npz (val-ranks, on main since 38837bb7; both arms train on main's code), and `proxy.py valpair wsd.npz cos.npz OUT_JSON`
   (scripts/inverse2/proxy/proxy.py `paired_validation`)
   computes val_sum_rr and val_mixed_sum_rr (about 13.4k
   spectra, 3.4k structures), wsd minus cos on the same spectra, with a 95 % interval resampling structures.
   The np500 and np113 guards come from the same driver's reads. A loss outside a guard's 95 % interval is a
   flag, not a fail, because validation is about 2/3 Enveda-180 and blind to domain shortcuts.
3. Loss curves: training loss and the per-epoch validation means of both arms, overlaid. These are descriptive, not
   the test.

**Pass rule** (written before either arm runs). WSD passes if, on both read 1 and read 2, the lower bound of its
paired 95 % interval is above -.01: -.01 softmax nats for read 1, -.01 RR for read 2. If either lower bound is at or
below -.01, WSD stays off as the default. A pass turns it on in the default recipe; a gain is not required.

**Prediction.** Read 2: +.001 [-.010, +.010] (80 % interval of my belief). Read 1: the same sign, no magnitude
claim. Loss curves: WSD's training loss is above cosine's through the constant phase, falls below or level during
the decay, and ends level.

**Not claimed.** Parity at 7 epochs on S1-P's recipe does not cover the other inverse recipes (lists objective,
other lengths). Those inherit the default only if they use the same trainer path. It also says nothing about a
shorter warmup.

## 2026-11-23 (evening): amendment before either arm runs: read 4, placement, pricing, the reads' exact statistics

Written by wsd3 (a sub-agent of inverse2) before any job of this test was queued. Nothing below changes the arms, the
checkpoint rule or the pass rule's threshold; it fixes what the pre-registration left open.

**Arms as queued.** data/tmp/inverse2_20261121/wsd/{cos,wsd}.json: S1-P's config.json with its recorded `shape`
dropped, `run_dir` runs/inverse/inverse2-wsd-{cos,wsd}, and `molecules_on_host` false. The two files differ in
`run_dir`, `schedule` and `decay_epochs` alone. Code: branch inverse-wsd, main 797be139 plus this record and
scripts/inverse2/wsd/arms.py; both arms and the scoring run from one snapshot of it. The lr scale at the epoch
boundaries 2..7: cos .909 .672 .378 .141 .05; wsd 1 1 1 .328 .05 (`casmi.training.lr_at`, checked on these configs).

**Placement: the molecule store on the device, for both arms** (a change from the registration's molecules_on_host
true). The measurements:
- On the device, S1-P's training (job 23088, an earlier snapshot) peaked at 24.05 GiB as nvidia-smi counts it; the
  molhost probe's device leg (23481, S1-B ctrl's shape = S1-P's) at 23.34 GiB reserved, 21.4 allocated. Neither had
  the cross head's last-block cut (972a9107, on main since 84d59e9b), which measured 8.8 -> 7.1 GiB of cross-head
  memory at 4,096 pairs, the shape of this step. So I expect the device placement to fit at about 22.4 GiB.
- On the host, the probe measured 15.1 GiB reserved and the same step rate, but only while the parts' 8.3 GiB stayed
  in the page cache. gpuscope's `--mem` is the scope's MemoryMax, and its MemoryHigh sits 5% below it. At a
  6.5 GiB cap, the parts cannot stay cached, which is the probe's job B: each batch's gather becomes random 4 KiB
  reads, measured at 2-10 s a batch. For them to stay cached, the declaration would have to be about 15 GiB
  (5 anon + 8.3 parts + margin) of the 18 GiB that all GPU jobs share. Host RAM is the binding resource today, and
  even then a host-wide reclaim can stall it.
- So the host placement saves VRAM that no second job could use: at 15 GiB beside a 24 GiB device-placed twin,
  the two arms still could not share the 30 GiB card budget. It costs most of the GPU jobs' host budget and carries
  a stall risk. The device placement holds no page cache and has no stall mode, and S1-P ran with it.
- The test needs both arms on the same placement, and the batches are byte for byte the same either way. If the
  first arm measures above 23 GiB, the second still runs on the device.

**Pricing** (per training arm, then the scoring and the read):
- Analytic minimum (the steps' compute, this code on this card): the captured step's replay was 183.9 ms on
  resident batches for this shape (bagfast's base, job 23581, before the cross-last cut). The cross-last cut takes
  about 13 ms off it (cross head 53.1 -> 39.7 ms), so about 171 ms a step. Times 6,685 steps, that is 19.1 GPU-min.
  The 14 validation passes (raw and EMA at each of the 7 epochs, about 13.4k spectra each) add about 1.5 min. The
  minimum is about 20.5 GPU-min an arm. Not counted in it: bagfast's molecule-run attention (164.6 ms replay) is on
  inverse-fast, not on main, so it is not this test's code.
- Predicted wall per arm: 22.5 min [20, 26], against S1-P's 24.3 min (1,460 s at ~185 ms a step). The gap to the
  minimum is the cached compile, the store load (8 s), checkpoints and the collation (host plan and collate, about
  25 ms a step, mostly overlapped). The --time-limit is 28 min, the prediction plus S1-P's own window-to-window swing
  under card contention (8.7 -> 5.4 steps/s, about 15%). The wait for admission does not count against it.
- Peak VRAM (nvidia-smi): 22.4 GiB [21.6, 23.6], declared --vram 23.5. Host anon peak: S1-P's 5.05 GiB, predicted
  5.0 [4.5, 5.5], declared --mem 6.5G (1.25x).
- The arms run serially, since two 22+ GiB jobs cannot share the card. Both are queued at once from one snapshot,
  in the order cos, then wsd. The second is declared at the first's prediction, not at its measurement: both arms
  have the same code and shape, and waiting for the first to measure would leave the card idle between them.
- Scoring (one GPU job after both arms, `arms.py score` = proxy.score with e517 off, per arm): np113 (271,600 rows)
  and np500's db pool plus truths, right and permuted (2 x 303,162 rows). Predicted 3 min an arm, 6 min total
  [4, 10]. VRAM is predicted at 9 GiB, under S1-P's np500.sh at 11.2 (job 23350, an older scorer), and declared at 12.
  Anon is 5.05 GiB on 23350, declared 6.5G. Limit 14 min.
- Read (CPU, cpujob 2 threads, 3G): proxy.read and the curves, about 1 min, 1.6 GiB (23648 read proxy's np500 in
  6 s at 1.6 GiB).

**The statistics, exactly** (fixed now, before any number exists):
- Read 1: `arms.py read OUT wsd-wsd:wsd-cos`, i.e. proxy.read's `np500:fused_soft` (gate1.fusion's z(kin2) +
  z(NP_Score) + z(joint_mean), soft_information with T fitted on the other half of the stratified 2-fold split,
  compare()). compare() gives a median with a 95% bootstrap and the mean +- se. Medians of per-query differences
  are often exactly 0, which can leave a degenerate interval. So read 1 passes only if both lower bounds are above
  -.01: the median's bootstrap lo, and mean - 1.96 se.
- Read 2: proxy's `paired_validation` (95% intervals resampling structures) on run/val_ranks/ema-step6685.npz. It
  passes only if both `val_sum_rr` and `val_mixed_sum_rr` have ci95 lower bounds above -.01.
- Guards (flags, not the rule): np113 RR of joint/inv/xe (arm_read.delta, npchem clusters resampled), and np500's
  raw spectrum information, joint_mean RR and rank 1, from the same read.

**Read 4 (lead's rule, 2026-11-23; reported, not part of the pass rule).** Every inverse encoder candidate also
reports recall@1% on the inner rounds of genrank's stage-0 yardstick (data/tmp/gen_20261122/far/adraw/stage0/:
rounds.parquet + score.py; PREDICTION.md), at depth >= 2 (274 rounds). It is read on both arms' final EMA checkpoints
(ema-step6685.pt) by the reusable harness that yardstick3 is building on branch inverse-yardstick. It is pending
until that harness exists.
- Anchor, S1-P's own: inv .109, joint .135, and the spectral part of the edit score (b_edit_pmi) .058.
- Prediction: cos is S1-P's recipe, rerun, so it reads the same within noise: inv .11 [.08, .14], joint .135
  [.10, .17], b_edit_pmi .058 [.035, .08]. For wsd minus cos on each, 0 [-.03, +.03]. One arm's recall@1% at
  p ~ .12 over 274 rounds has a se of about .02, and the pair is correlated. I expect no sign.

**Two more predictions** (descriptive): cos's final EMA val_mix_mrr is .771 (S1-P's) +- .005, since a rerun with the
cross-last cut is exact in math and differs only in bf16 rounding and kernel order. WSD's final EMA val_cross_ce
is below cos's: S1-P's cross CE rose from 1.050 at epoch 5 to 1.159 at epoch 7 while the lr decayed, and WSD
spends 3 epochs at the peak lr then decays fast. My confidence is .55.

## 2026-11-23 (night): second amendment, still before either arm: the device placement does not fit; host placement with a warmed page cache

The first amendment's placement rested on a prediction, that the cross-last cut would bring the device placement to
about 22.4 GiB. I queued both arms on it (24236, 24237, scoring 24239). mlq then reported that they could never run:
the desktop held about 7 GiB of the card (a game), so the card left 21.3 GiB for jobs. I cancelled all three before
they started. Two probes followed, each `casmi.inverse.bench pipeline` on cos.json at main's code (snapshot
93ad865f25ea). The bench holds 16 extra batches on the device, 1.0 GiB.

| probe (job) | placement, activation budget | peak alloc / reserved GiB | nvidia-smi peak | replay ms | pipeline ms/step | anon |
|---|---|---|---|---|---|---|
| 24341 | device, 0.6 | 22.3 / 22.5, then OOM on a full card | 25.6 GiB (over its 21 declared: my error) | - | - | 4.3 GiB |
| 24341 | device, 0.4 | 21.9 / 23.9 | (same job) | 251.8 | 238.0 | |
| 24354 | host, 0.9 | 14.2 / 15.7 | 16.4 GiB | 177.2 | 261.8 (344 major faults a step) | 3.7 GiB; memory.peak 7.6 |

(24244, the first try at the device probe, died in 9 s: this worktree had no data/ or runs/ links. They were added
then. The cancelled arms would have died the same way.)

Read:
- The device placement does not fit. Main's code still peaks at about 22.9 GiB reserved in training (23.9 minus the
  bench's 1.0), about 24.5 GiB on nvidia-smi, the same as S1-P's 24.05. The cross-last cut did not move the peak, and
  a lower activation budget does not move it either (0.4 gives 21.9 allocated against 0.6's 22.3) while it costs 42%
  of step time. Declared at the lead's new rule, 1.25 x the measured peak, it would need more than the card: it could
  run only alone, after the desktop frees VRAM. While it waits it would also hold the protected drain against
  everyone's backfill.
- The host placement fits: 16.4 x 1.25 = 20.5 GiB. Its replay is 177 ms a step, like the device placement. Over the
  bench's 300 batches, though, the gather read a cold page cache (344 major faults a step) and the loop ran at
  262 ms a step. That pace would be about 29 min for the steps alone, past the 30-min rule.
- So both arms run on the host placement (the registration's own choice). Each job first reads the two molecule
  parts (mols0 0.8 GiB and mols1 7.5 GiB, data/cache/rdkit-2026.03.3/inverse_store/) sequentially into the page
  cache, about 15-30 s, and then trains. Its --mem holds that cache: anon 5.05 (S1-P) + 8.3 parts, declared 14.5G.
  That is under 1.25x of the total, but the cache part is reclaimable at MemoryHigh, and the declaration keeps the
  GPU jobs' host budget open. Both arms use the same placement, and their batches are byte for byte the same as the
  device placement's.

Revised pricing per arm (both arms and scoring from one snapshot of this branch after merging main 2026-11-23 night):
- Analytic minimum: 6,685 x 177 ms (measured replay, main, host placement) = 19.7 GPU-min, plus about 1.5 min of
  validation, so about 21 GPU-min.
- Predicted wall: 24 min [21, 28], once the warm cache holds the gather under the step (host CPU was 67 ms a step
  with faults included, below the 177 ms step). If the cache does not hold, the loop is gather-bound at about
  260 ms a step, about 31 min, and the job would hit its limit. The --time-limit is 29m.
- VRAM 16.4 GiB measured (24354), declared 20.5 (1.25x). Anon is predicted at 4-5 GiB.
- GPU busy share (rss.py) predicted at 75% [60, 90].
- The arms run serially (20.5 x 2 exceeds the card's 30 GiB budget), and each starts once admitted. Scoring follows
  both (after-success). It uses np500 and np113 (proxy.score, e517 off), predicted 6 min [4, 10], VRAM 9-11, 1.25x
  of S1-P's np500.sh at 11.2 = 14 declared, 6.5G host, limit 14m. The read and the curves run under cpujob.

## 2026-11-23 (night): cancelled before the read

inverse2 cancelled the arms 24411 (cos) and 24412 (wsd) on the lead's new direction, before either started. The
scoring job 24413 was skipped with them. The user wants no scaling work. This test mainly serves longer or continued
training (a constant phase that any checkpoint can decay from), and no current experiment needs that. No arm
trained, so there is no read: reads 1-4 and the pass rule remain unmeasured, and WSD stays off as the default. The
pre-registration, both amendments and scripts/inverse2/wsd/arms.py stand as written, should the test be wanted
again.

What was measured on the way. Every probe ran at main's code at S1-P's shape, `casmi.inverse.bench pipeline` on
data/tmp/inverse2_20261121/wsd/cos.json; the logs are probe-b0.4.log, probe-b0.6.log and probe-host.log there.
- Device placement (job 24341). The peak is about 22.9 GiB reserved in training and about 24.5 GiB as nvidia-smi
  counts it (25.6 GiB in the bench, which holds 1.0 GiB of extra batches). That matches S1-P's 24.05 GiB (job
  23088). The cross-last cut did not lower the peak. A lower activation budget does not lower it either (0.4: 21.9
  GiB allocated; 0.6: 22.3, and an OOM on the full card) and costs 42% of the step (251.8 ms replay at 0.4). At 1.25x
  the peak, the declaration is over the card, so the job can only run alone, after the desktop frees VRAM. The
  probe exceeded its own 21 GiB declaration, because I declared at a fit I hoped for and not at a measurement. That
  was a declaration error.
- Host placement (job 24354). Peak 14.2 GiB allocated, 15.7 reserved, 16.4 nvidia-smi; anon 3.7 GiB, memory.peak
  7.6 GiB. The replay is 177.2 ms a step. With a cold page cache the pipeline ran at 261.8 ms a step (344 major
  faults a step, main thread: collator.plan 108.6 ms), against 67 ms of host CPU. Read: on this card the inverse at
  S1-P's shape is placeable only with molecules on the host. A full-length run then fits the 30-min rule only if
  the molecule parts (8.3 GiB) stay in the job's page cache: with a cold cache the 6,685 steps alone take about
  29 min. The cancelled arms read the parts in first, under a 14.5G cap, untested.
- Startup failure (job 24244). A snapshot of a worktree without data/ and runs/ links dies at once. This worktree had
  none until the links were added.
