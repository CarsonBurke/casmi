---
date: 2026-11-22
line: inverse2
arm: s1-b-bag-model-pre-registration
status: running
result: pending (registered before any GPU step of the arms)
topics: inverse, architecture, spectrum-density, training-recipe
parent: 2026-11-22: inverse2, S1-P through stage 2 (docs/experiments/2026-11-22_inverse2_s1-p-through-stage-2-pre-registration.md)
---
### S1-B, the token-free bag inverse: a short falsifier, a spectrum-information gate, then stage 2 · registered before any GPU step

**Question** (the lead). Does an inverse that reads all of a molecule's spectra together read more spectrum than one
that scores each spectrum alone and averages? The test set's bags are mostly multi-scan: 86% have at least 2 scans
and 24% are mixed polarity (400 test bags, mean 3.03 scans). Today no spectrum sees another spectrum of its bag.

S1-RoPE (s1-architecture-pair record) is not this. It is mass-RoPE plus cross-CE packing, registered and never
built. S1-B is a new design on S1-P's recipe: physics conditioning, no domain or library token.

**What S1-P taught first.** S1-P's standalone np gain (+.083 RR@25 on np113) did not survive stage 2: it was
redundant with stage 2's spectral evidence, even with provenance removed. So a standalone gain is not evidence that
a model helps. And f844f216 reads only 1.30 nats of spectrum on omnirow's np500 db pools (right minus permuted
spectra; omni kin2 reads 2.92). It ranks mostly through its own chemistry prior, which stage 2 and generation
already have (omnirow verifier-information record). S1-B's claim is that it reads more spectrum, so that is gated
first, cheaply, before any stage-2 work.

**Design** (branch inverse-bag, commits d0c65b9b..55b6d074; CPU suite 301 passed, 0 failed):
- Two bag arms, each acting on the last 2 of 6 encoder layers:
  - **cond:** the condition tokens of one bag attend to each other. The output projection is zero-initialised, so
    at init the arm is S1-P exactly.
  - **peaks:** a bag is packed in one row, and from layer 5 every token attends to its whole bag.
- **Training bags:** a training bag is one molecule's spectra from one source, keyed (mol_id, lib_id, domain_id).
  The sampler draws a scan subset per step with bag_scan_probs [.14, .24, .25, .37] (1, 2, 3, 4+ scans; test mix).
- **Loss:** on bag means of the per-scan retrieval and cross logits, which are what serving reduces to inv_mean and
  xe_mean. Singleton bags give exactly S1-P's loss.
- **Density invariance** (the lead, from intervention (b): S1-P's peak-density route):
  - with probability .5 per training scan, keep the top-k peaks with k log-uniform in [8, 128], and drop peaks
    below f times the base peak with f log-uniform in [1e-4, 2e-2];
  - no count or density feature anywhere; the 128-peak cap kept.
- **Serving:** a query's spectra are one bag (bag = qid).

**Arms of the falsifier.** All four run at 1/4 of S1-P's steps (1.75 epochs, ~1,671 steps) with the same seed,
splits and LR shape, and all select on val_bag_mix_mrr. Configs are in data/tmp/inverse2_20261121/s1b/.
- ctrl: S1-P's recipe.
- dens: ctrl plus density augmentation (it separates density from bag effects).
- cond and peaks: the two bag arms, each with density augmentation.

The bag arms run at activation_memory_budget 0.4, set by the VRAM probes 23345/23346 (it changes recomputation only).
GPU time, estimated: ctrl and dens ~6 min each; cond ~15 min; peaks ~17 min (±30%). The full cond run is about 60
min against S1-P's 24.

**Gate 1, spectrum information** (the lead; omnirow's metric, its np500 pools, its read `verifier_info.py read`).
Scoring is scripts/inverse2/s1b/np500.sh, run as score_inv.sh scored f844f216. All 439 in-corpus np500 truths are
in s1-novel-z's train_excluded_mols. The statistic is db spectrum information (right minus permuted, per query),
paired between arms on the same queries: the mean with a 90% query bootstrap, plus the median.
- A bag arm passes gate 1 if its paired spectrum information over ctrl (matched steps) is above 0, interval
  included.
- The lead's absolute bar, beating f844f216's 1.30 with the paired interval above 0, applies to the full run's
  checkpoint. At 1/4 schedule it is reported but does not kill: a short arm is under-trained against a full-length f844.
- S1-P full (best.pt) is scored too (job 23350) as the reference for what S1-P's recipe reads at full length.

**Gate 2, stage 2** (only for an arm that passes gate 1, after its full run). The arm's columns go through
`lab.py variant mk-<arm> --replace`, fitted as e-m1:mk-<arm>. Read @300 against e-m1:mk and against e-m1:mk-s1p.
It ships under the lead's bar: boardw at or above +.010, e180/C2 at or above -.010, no unit below -.015. It is
also read under e-m1-noprov, as S1-P was. Standalone np113/e517 RR is a diagnostic only.

**Predictions, gate 1** (db spectrum information, median and paired mean against ctrl):
- S1-P full: median 1.4 [1.1, 1.8]; paired against f844f216 +.1 [-.2, +.4].
- ctrl: median 1.15 [0.8, 1.5].
- dens - ctrl: .00 [-.15, +.15].
- cond - ctrl: +.15 [-.10, +.40]; P(passes gate 1) = .45.
- peaks - ctrl: +.30 [.00, +.60]; P(passes gate 1) = .55.
- P(at least one bag arm passes gate 1) = .65.
- The bag effect, if any, should sit on multi-scan queries: on single-scan np500 queries (a placebo), bag minus
  dens is .00 ± .15.

**Prediction, the density-swap test** (the lead). Intervention (b): on e517, cut every query spectrum to its 30 most
intense peaks after dropping those under 1% of the base peak (s1read/intervene.py, top30). Under it, the shift of
NP-member rivals relative to the truth, z(intervened) - z(original):
- S1-P: +.19 against bulk (+.145 raw);
- ctrl: as S1-P, +.10 to +.25;
- dens, cond and peaks: about 0, |shift| at or below .05.
It runs on the short arms' best.pt (GPU, ~10 min for the set), beside gate 1.

**Predictions, gate 2** (if reached). Bag arm - e-m1:mk @300 boardw +.000 [-.015, +.015] (S1-P's lesson);
P(meets the lead's bar) = .15.

**Order.** VRAM probes, then the four short arms, then gate 1 and the density swap, then the full run of the arm that
passes, then gate 2. If neither bag arm passes gate 1, S1-B stops there: both arms are killed, and the record says
whether density invariance (dens) alone changed what the inverse reads.

## Amendment (before any arm is read): the read's protocol

- **The read.** Gate 1 is read with casmi.eval.spectrum_info (main, omnirow's function) through
  scripts/inverse2/s1b/gate1.py. That read keeps np500 rows with pool "db" plus the truths and left-joins each
  read's joint_mean. On f844f216's own scores it reproduces omnirow's 1.30 (median 1.3046, mean 1.97 ± .09,
  n=500). Every arm is scored on omnirow's rows, queries and queries_perm, so all arms share f844's permutation
  partners and candidates.
- **The interval.** compare() reports a 95% bootstrap, so the gate uses 95% rather than the registered 90%.
- **Bag size at serving.** np500 queries carry up to 106 spectra (median 3, mean 7.1): 151 have 1 scan, 189 have
  2-4, and 160 have more than 4. Training bags hold at most 4 scans. A bag model therefore splits each query with
  n > 4 scans into ceil(n/4) interleaved sub-bags (scan i to sub-bag i mod k), and still reduces every column over
  all of the query's scans. The same rule applies to test queries (10.75% have more than 4 scans). It is implemented
  on inverse-bag before the GPU runs.
- **Breakdown.** The read is reported per scan band (1, 2-4, >4). The 1-scan band is the placebo, where a bag arm
  minus dens is predicted .00 ± .15.

## Amendment (the lead, before any arm is read): what the split makes the arm test

- **Scope.** The sub-bag split is part of the arm definition. It is not only a memory fix. Training bags hold at most
  4 scans (bag_max_scans 4), so a bag of more than 4 scans at serving would be outside training. Peaks mode also
  rejects bags of more than 16 scans. The falsifier therefore tests **fusion within at most 4 scans**. Each query with
  more than 4 scans is served as interleaved sub-bags whose scores are averaged again, which is the dilution omnirow
  measured.
- **How much the split touches.**
  - np500: 160 of 500 queries have more than 4 scans (32%).
  - The test set: 10.75% of the 400 bags.
  - The >4 band of gate 1 is the read of the split.
- **A full-bag variant.** A full-bag arm would have to train on bags of more than 4 scans, which would add an arm. It
  is not run in the falsifier. Instead, the same short checkpoints are read a second time at serving with
  bag_split 0 (whole query).
  - cond: on all queries.
  - peaks: on queries of up to 16 scans.
  - This is a diagnostic only, on the >4 band. Gate 1 stays as registered.
- **Prediction, whole minus split** on the >4 band (cond): -.05 [-.30, +.20]. An untrained bag size should not help.
- **If a bag arm passes gate 1 and its >4 band is the weak one**, the full run trains with bag_max_scans 8
  (memory permitting at 16G), and that choice is registered before the full run.

## Result: the reference read, S1-P full (best.pt)

This is S1-P scored on np500 (job 23350) and read by gate1.py (data/tmp/inverse2_20261121/s1b/gate1-s1p.json). Db
spectrum information, in nats, n = 500, with 95% intervals:
- f844f216: median 1.305 [1.10, 1.59], mean 1.97 (se .09).
- S1-P: median 1.10 [0.92, 1.35], mean 1.75 (se .09).
- S1-P - f844f216, paired: median -.08 [-.15, .00], mean -.22 (se .04).
- By scan band: 1 scan -.20 (n 151), 2-4 scans -.25 (n 189), >4 scans -.20 (n 160).

The prediction was +.1 [-.2, +.4], so this is a miss in sign. At full length, S1-P's recipe (physics conditioning, no
domain or library token) reads about .2 nats less spectrum per query than f844f216, and the deficit is the same in
every scan band.

What this changes for gate 1:
- ctrl is S1-P's recipe at 1/4 schedule, so it should read at or below S1-P full. The registered ctrl median of 1.15
  stays as written.
- The bag arms are read against ctrl (matched steps). f844's 1.30 bar at the full run is now harder: a bag arm must
  make up S1-P's -.2 before it can clear it.

## Amendment (the lead, after the reference read, before the probes or any arm): the full-length bar, re-registered

The registered .65 was for gate 1, a bag arm against ctrl at matched steps. That probability stays. The bar that
ships an arm to gate 2 is the lead's absolute bar at full length: the arm's full run minus f844f216 on np500, with a
paired 95% interval above 0.

S1-P full sits at -.22 (se .04) against f844f216. A bag arm's full run must therefore gain about +.30 over S1-P's
recipe before its paired interval clears 0, if the arm's se is like S1-P's.

Predictions:
- P(peaks full clears 1.30) = .22. This is the chance its bag gain, measured short against ctrl, holds at least +.30
  at full length.
- P(cond full clears 1.30) = .08.
- P(at least one clears 1.30) = .25. The two arms are correlated, so this is less than their sum.
- If an arm passes gate 1 short, its full-run minus S1-P full is about 1.0x its short gain over ctrl [0.5x, 1.5x].

Decision, set by the lead:
- If no arm clears 1.30 at full length, or none passes gate 1 short, no further inverse arms are opened.
- In that case the line answers one question in a single page: why omni reads ~2.9 nats of spectrum and every inverse
  ~1.1-1.3. Is it the architecture (scoring a spectrum against each candidate, or embedding to a fingerprint), the
  objective, or the data?
- That answer decides whether the inverse keeps a spectral role, or becomes the chemistry prior and proposal source
  while spectral effort moves to omni.

## Amendment (the lead, after the omni-vs-inverse one-pager, before any arm is read): gate 1's primary is the fusion gain

**Why.** The one-pager (data/tmp/inverse2_20261121/onepager/draft.md) found that raw spectrum information subtracts the
inverse's spectrum-invariant term f(c) as prior.
- S1-P's -.22 against f844f216 is entirely f(c): right -.03, permuted +.19, contrast read -.003 ± .043.
- Over omni kin2 plus NP_Score, the inverse's cross head still adds query-specific spectral evidence: +.31 ± .03
  softmax nats and +3.4 points of rank 1.
- So raw spectrum information does not measure what S1-B tests.

**Gate 1, as amended** (scripts/inverse2/s1b/gate1.py, `primary_fusion`):
- **Primary.** Per arm, the fixed, unfitted per-query z-sum z(kin2) + z(NP_Score) + z(arm joint_mean) on np500's db
  pool, read as softmax nats. T is fitted on the other half of a stratified 2-fold split. A bag arm passes if its fused
  softmax nats minus ctrl's, paired per query, has its 95% interval above 0. Rank 1 is reported beside it.
- **Secondary.** The contrast read (each candidate ranked by right minus permuted score) of xe_mean and joint_mean, in
  rank nats, paired against ctrl.
- **Reported.** Raw spectrum information as before, the scan bands, and the single-scan placebo.
- **Validation of the read on S1-P full, before any arm.** The base kin2 + NP_Score reads soft 2.941, rank 1 .484.
  f844 adds +.302 ± .031 and S1-P +.314 ± .033. S1-P - f844, paired: +.013 ± .014. The paired se on an arm
  difference is about .014.
- **The bar.** A gate-1 pass is necessary, not sufficient. S1-P's +.31 matched f844's and still washed out in stage 2,
  so gate 2 (the stage-2 swap at the lead's bar) stays the final one. The full-length 1.30 bar on raw spectrum
  information is withdrawn; it measured f(c).

**Predictions** (fused softmax nats, paired against ctrl, 95% intervals):
- ctrl's gain over the base: +.27 [+.20, +.33]. It is short-schedule, so a little below S1-P's +.31.
- dens - ctrl: .00 ± .03.
- cond - ctrl: +.02 [-.03, +.07]; P(passes) = .25.
- peaks - ctrl: +.04 [-.02, +.10]; P(passes) = .35.
- P(at least one passes) = .45.
- Secondary, the xe contrast read against ctrl: cond +.03, peaks +.06 rank nats. Predicted to sit on the >4 and 2-4
  scan bands.
- P(an arm that passes gate 1 then meets the stage-2 bar) = .15. P(S1-B ships) = .07.

**VRAM** (the allocator snapshot, before the arms):
- Every arm holds the GPU-resident molecule store, 8.24 GiB.
- The bag arms batch 730 spectra per step against ctrl's 256 (256 bags of up to 4 scans), and the cross head runs per
  spectrum. cond does not fit at 22.5 GiB at activation budget 1.0 or 0.2.
- The bag arms are being sized from a 22.5 GiB snapshot. ctrl and dens run at --vram 23.
- A molecules_on_host placement (bit-identical batches) is being built, to return the 8 GiB.
