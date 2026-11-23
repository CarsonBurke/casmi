---
date: 2026-11-23
line: inverse2
arm: wsd-loss-curve-parity-pre-registration
status: planned
result: pre-registration only: WSD (constant after warmup, 1 - sqrt decay over the last 2 of 7 epochs) against S1-P's cosine at full length; pass if WSD's paired 95 % interval excludes a loss beyond -.01 on np500 fusion and on paired validation RR; predicted +.001 [-.010, +.010]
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
   run/val_ranks/ema-step{total}.npz (branch val-ranks b9dc697e, trainer only, which must be in both arms'
   code: via its merge to main or a merge into the run branch), and `proxy.py valpair wsd.npz cos.npz OUT_JSON`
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
