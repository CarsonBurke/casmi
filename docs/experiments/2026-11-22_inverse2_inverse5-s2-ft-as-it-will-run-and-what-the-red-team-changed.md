---
date: 2026-11-22
line: inverse2
arm: inverse5-s2-ft-as-it-will-run-and-what-the-red-team-changed
status: stopped
result: S2-ft as run: 11 arms, leak check PASS; recipe probe 23002: no continuation keeps internal val (step-1,000 EMA x1 .7758, x4 .7748 vs .7854), ema-x4 chosen; explained_share < .6 filter removes 51.2% NP-member spectra vs 16.9% kept; 18 GiB cap OOMed, resubmitted as 23120; no fold read yet
topics: inverse, training-recipe, np-chemistry, checkpoints-ema
parent: 2026-11-21: inverse2, fix the inverse model and build its release fit (agent inverse2; brief `docs/briefs/2026-11-21/new-lines.md` "inverse2"; code `scripts/inverse2/`; scratch `data/tmp/inverse2_20261121/`)
---
### 2026-11-22 · inverse5: S2-ft as it will run, and what the red-team changed in S2-full · amendment, before any GPU

This amends the S2-ft entry above (lead's review of c4fcb57a..f683e106, npchem's points, an independent red-team).
Code: inverse-s2 at f683e106; scripts `scripts/inverse2/s2ft/` on inverse2.

#### S2-ft as it will run

- Arms: 11. The control (nothing released), f0-f4 (fold k held, the other 200 released, 8 per 256-molecule batch,
  outside the ordinary order), and r1-f0..r1-f4, the same releases unboosted (`release_per_batch` 0: the released
  structures join the ordinary order, about one visit each in 1,000 steps). r1-fk differs from fk only in the boost,
  run directory and step count; the leak check asserts that. r8 minus r1 is the boost's share of the gain.
- Recipe: f844f216's contrastive config at 4x its final rates (lr 1e-4, muon 1e-3), the rate npchem's npft found
  works; x1 is withdrawn. Fresh optimiser, warmup .03 epoch, flat after (min_lr_frac 1), no EMA (ema_epochs 0: the read
  weights are the step-1,000 weights, none of f844f216's EMA carried), one evaluation at the end, no selection.
  Exactly 1,000 steps: epochs = 1000.5 / steps-per-epoch, with steps-per-epoch from the leak check's count of training
  structures per arm, and `arm_check.py` fails an arm whose checkpoint is not at step 1,000. Each released structure
  gets about 40 visits at r8, one spectrum each. The earlier "4 spectra per visit" was wrong.
- Comparator: f844f216 is primary (lead). The control is attribution: control minus f844f216 is what the 125k-key
  mask and 1,000 more steps cost.
- The 28 C1 np-examples: f844f216's split trains their structures (only their query spectra and mirrors are held), so
  f844f216 has already seen 4,126 of their public spectra. Every arm holds what f844f216 held of them, and fold arms
  release them like the rest, so no arm is strict on them against f844f216. C1 is reported separately, never pooled
  into a primary. np113 (C2) is the primary scope.
- Library conditioning: released spectra train as the unknown library (`trained_libraries`: the np-examples row of
  the library embedding stays unseen), which is exactly how the read conditions every spectrum. So none of the
  fine-tune's gain hides in a library row the read never uses (October's split: +.161 read as unknown, +.271 as its
  own library). `arm_check.py` reads `lib_seen` from each finished checkpoint.
- "In-regime" overstated it. Releasing a structure releases all of its spectra: 51,376 for the 250, of which 1,184
  (2.3%) are Enveda timsTOF (per structure: median 141 spectra, 4 of them Enveda's; mean Enveda share .145). So
  about 15% of released visits are timsTOF, about 1.2 per batch at r8. The fine-tune is in-chemistry, mostly on
  public instruments. The Enveda-only arm set stays held (lead).
- What the model can learn from these inputs, other than the spectrum: (i) origin: truths are corpus structures and
  decoys mostly database rows (the probe entry above, `origin_probe.json`); (ii) NP-likeness: released truths are NP
  against general in-batch rivals (`provenance.json`). Both are read beside the arms. If released spectra teach "NP
  wins", that should show as a rival-membership z-shift on held queries (`rival_np.py`), which is the diagnostic for
  own greatly exceeding qtof, not the own-qtof gap alone. Under the timstof token the fine-tune also never sees NP
  spectra under qtof, so the qtof column is out of its training distribution.
- Leak and binding controls, run before GPU (`leak_check.py`, committed with its output):
  - A-E as listed in its docstring. A covers every held spectrum of the 250, C1 query spectra and mirrors included.
    C pairs spectra within 10 ppm by buckets 10 ppm of the largest held precursor wide (the 0.01 Da bucket missed
    pairs above about 1,000 m/z). D recomputes the shortlist keys from the roster rather than re-reading the mask's
    own list.
  - F: the trainer's startup binding from f844f216, as `main` computes it, passes for each arm.
  - Each arm's config is recorded, and ft_configs asserts the submitted configs equal the checked ones.
  - After each arm trains, `arm_check.py` checks lib_seen, the released keys in the binding, f844f216's negatives
    (262119f6) recorded from the manifest the checkpoint names, and the step count.
- Out-of-fold reads bind through `negatives_manifest` (`initialised_binding(selection=False)`), and the read script
  asserts that no read query's key is among the arm's released keys.
- Known residual leaks, read as sensitivity checks rather than fixed:
  - The mask covers the 250's shortlist rows, but np113's primary read ranks the formula catalogue (about 1.17M rows
    for 113 queries). Three formulas span folds (8 molecules), so a few np113 queries share a formula with a
    released structure, whose same-formula decoys then train as negatives. np113 is also read with those queries
    dropped.
  - Released structures that are a held query's shortlist rival train as boosted positives. The r8 read is reported
    with those queries split out (lead).
  - Conservative the other way: the mask strips a median 22% (IQR 11-43%) of the released structures' own
    same-formula decoys, which an "all" fine-tune without the mask would keep.
- Reads, added to the entry above:
  - each np scope against f844f216 and the control, C1 apart, and r8 against r1;
  - the gain binned by the held query's nearest released Morgan Tanimoto (<.4, .4-.6, >=.6; the cross-fold maximum
    is .683). October's `v3_frag_npv` release gained mostly by analog transfer (+.013 below .4, +.126 at .8 or more),
    and the hidden test's analog density is unknown.
  - Stage 2 (lab.py, inc, np C2) gates beside np113. October's release took held np standalone from .09 to .36 but
    moved stage 2 by +.017, and its submission scored lower on the board (.442 against .466).
  - non-np qids for the stitched contract file come from one arm (the control), not arm qid mod 5, so between-arm
    scale differences do not enter stage 2's raw columns.
- Predictions added (paired, as above; the earlier table stands for fold arms minus control, now at x4):

  | read | prediction |
  |---|---|
  | fold arms (r8) - f844f216, np113 own | +.09 [+.03, +.16] |
  | r1 arms - f844f216, np113 own | +.02 [-.01, +.05] |
  | r8 - r1, np113 own | +.07 [+.02, +.13] |
  | fold arms - control, np113, nearest released Tanimoto >= .6 vs < .4 | +.15 vs +.04 |
  | C1 (28 + 12), fold arms - f844f216, own | +.03 +- .06 (wide; not a primary) |

- Decision, amended:
  - A lever: r8 minus f844f216 on np113 own at +.05 or more, with its interval above 0; e180 at -.02 or better; and
    stage 2 at +.01 or more.
  - A null on np113 only counts as "in-chemistry data is not the lever" if the in-sample read (each arm on its own
    200) is at +.10 or more. Below that, the fine-tune was too weak to say anything, and one fold at 2x the steps is
    the next arm.
  - If r8 is null: read per-query RR split by the query structure's Enveda spectrum count, and by the Enveda counts
    of its nearest released structures, before closing (lead).
- Budget: about 110 GPU-min for the 11 arms (lead, approved), run as one mlq job in sequence (one store load, one
  compile cache), pri 2, `--memory-max 8G --vram 23 --max-parallel-runs 8` (lead: gpuscope packs by memory and VRAM). A3 on the S1/S2 winner is the follow-up,
  not part of this budget.

#### S2-full: what changes before it queues (not queued)

- The `explained_share` < .6 filter is not chemistry-neutral. On f844f216's training spectra, 51.2% of the 190,739
  spectra it removes are COCONUT or LOTUS members, against 16.9% of those it keeps. 6,676 training molecules lose
  every spectrum, and 23.9% of those are NP members, against 6.4% overall: 1,593 of 15,865 NP-member molecules
  leave the positives. Within a library the removed spectra are more NP too (gnps .735 vs .424, mona .908 vs .775).
  The score never reads the graph, but it depends on the truth formula and each library's calibration, both of which
  correlate with NP chemistry. S2-full splits into cap-only (K512) and filter-only arms, and np113 and pub NP members
  are read separately with this census beside them.
- The recipe described a superseded S1-PF. The revised S1-PF (the S1 red-team revision, invfast's code) uses a
  frozen, cross-fitted b(lib, domain, m) with no acquisition inputs and no n CE. Nothing there reads log peak count,
  so K512's density cue is handled only insofar as density predicts the library. The recipe and the predictions are
  rewritten against the revised PF (it predicted S1-PF at +.08, not the +.10 the table implied). Either b is refit on
  the filtered data, or `min_explained` and `max_peaks` join the prior's binding, which today checks only splits,
  held-out set and negatives.
- Fixed steps: removing molecules shortens the epoch, so steps are pinned and warmup, EMA and the selection epochs
  are converted explicitly. Wall time and FLOPs are reported beside the read.
- K512 needs a respooled spectrum part, since the part manifest must match max_peaks; its CPU and disk cost goes in
  the budget. Attention is block-diagonal per spectrum but computed densely (an SDPA boolean mask), so the profile
  also prices varlen attention or length-bucketed rows.
- Before arguing the density cue's direction, run the physics-probe AUC at K128 against K512 on CPU: e180 against
  the rest, and np-examples classified as e180.


#### 2026-11-22 · amendment (lead, from the user): no checkpoint-selection windows, before any GPU

The best is selected over every evaluated checkpoint. S2-ft already does this: there is no EMA and
`ema_selection_epochs` is empty, so every evaluation is a candidate. Each arm evaluates f844f216 at step 0 and the
fine-tune at step 1,000, its one epoch (`eval_every_epochs` = `epochs`). best.pt is the better of the two on val_mrr.
`arm_check.py` had required best.pt at step 1,000, which would have stopped the job whenever the initialiser won. It
now accepts best.pt at either evaluation (step 0 with weights "init", or step 1,000) and still requires last.pt at
exactly 1,000. An arm whose best is "init" reads as f844f216 itself: a null result, reported as such.

#### 2026-11-22 · leak check PASS; submitted (mlq 22981)

The recheck ran in one CPU job: ft_masks with the truths' own keys, leak_check, ft_configs (297 s, 4.5 GB anon).
`data/tmp/inverse2_20261121/s2ft/leak_check.json` passes on all 11 configs. A, B, E, F pass, np-examples is unseen,
and r1 differs from fk only in its step fields.
- C: no held copy of a read query spectrum (the 1,556 same-measurement pairs are other held spectra, mostly
  same-formula rivals, which every arm and f844f216 share).
- D: the decoys' selection mask gained exactly the two rows it missed, 41,292 -> 41,294. Every other mask count is
  unchanged: decoys training 44,224; foreign 2,889 / 2,681; hard 31,367 / 28,155.
The configs were regenerated from the checked set and asserted equal to it. S2-ft was submitted by the gate
(`s2ft/submit_gate.sh`, only on the recheck's exit 0) from inverse-s2 at 09c8a875, clean snapshot 737e0896f790:
mlq 22981, 11 arms in sequence, each checked by arm_check before the next.

#### 2026-11-22 · split for iteration speed (lead: an answer within 15 min)

22981 ran the 11 arms in one job. Control finished and passed arm_check at 12:35: 1,000 steps at 5.2 steps/s, about
5 min an arm with setup and both evaluations, so about 55 min for the job. The answer came only at the end, so I
cancelled it during f0, which resumes from its own last.pt. It is resubmitted as one job per fold, fk then r1-fk,
predicted 11 min each, limit 25 min: mlq 22994-22998 (f0..f4), same snapshot 737e0896f790. Each fold's r8 and r1
arms land within 15 min of the fold job starting.
Control's best.pt is the initialiser. val_mrr was .7854 at step 0 against .7654 at step 1,000 (val_mix .7948
against .7834). One epoch at 4x rates lowered the internal validation, which says nothing yet about the np reads.

#### 2026-11-22 · decision rule amended (casmi-ce, for the lead): decide on the downstream read of last.pt

- Each arm is decided on its downstream read (boardw, and np C2 / C3) of **last.pt**. The registered best.pt
  selection picks on internal val, which is not the objective. Only two checkpoints are evaluated per arm (the
  initialiser and step 1,000), so the best checkpoint by the target read is last.pt or f844f216 itself, and the
  decision does not default to the init. best.pt is read beside it.
- The arms' paired baseline is **control's last.pt**: the same 1,000 steps from f844f216's EMA weights at 4x rates,
  no EMA, nothing released. f844f216 is the secondary comparison. fk - control isolates the release. control -
  f844f216 is the recipe's own cost.
- Why internal val falls in control (.7854 -> .7654 val_mrr; isomer CE 1.293 -> 1.442). It is not the pool mix:
  every library falls. enveda-180 .907 -> .898, pluskal .747 -> .688, riken .520 -> .500, gnps .757 -> .744,
  massbank .726 -> .699, mona .571 -> .556, spectraverse .731 -> .721, msdial .604 -> .514. Control releases nothing
  and trains on f844f216's own data, so the fall is the recipe: it starts from f844f216's EMA weights (best.pt,
  weights "ema", step 4805) and reads raw weights after 1,000 steps at 4x rates without EMA. The val split has no
  np-examples spectra (unseen library), so it is not target-like either. For S2-ft, though, the uniform fall says the
  selector is blind to the release, not misled by a pool shift. S2-full and bet 1 select on a target-like val split
  (held np-like families) beside internal val, under the every-epoch rule.

#### 2026-11-22 · recipe fix before the folds (casmi-ce, for the lead), registered before the run

The fold jobs 22994-22998 are cancelled, unrun. Control's -.02 on every library is a defect of the recipe, not a
baseline to subtract. f844f216 trained 7 epochs at lr 5e-4 / muon 5e-3, cosine to 0.05x (final 2.5e-5 / 2.5e-4),
ema_epochs 0.5, and its best.pt is the EMA at step 4805. S2-ft started from that EMA at 4x the final rates, without
EMA, and read raw weights. One job, two controls of 1,000 steps each from f844f216's best.pt, everything else as
control.json, the EMA and raw weights both evaluated at step 1,000:
- ctl-ema-x1: ema_epochs 0.5, the final rates (2.5e-5 / 2.5e-4), warmup .03 epoch.
- ctl-ema-x4: ema_epochs 0.5, the 4x rates (1e-4 / 1e-3).
Target: control within noise of f844f216 on internal val at step 1,000 (val_mrr .7854; noise taken as +-.003).
Predicted run time: 11 min (5.5 per arm), limit 25 min.

| read, val_mrr at step 1,000 | prediction |
|---|---|
| ctl-ema-x1, EMA / raw | .786 [.782, .790] / .783 [.775, .788] |
| ctl-ema-x4, EMA / raw | .779 [.770, .786] / .766 [.758, .772] (raw repeats control's .7654) |

Decision: the folds run on the first recipe whose EMA is within .003 of .7854, x4 if both are (more movement per
step), otherwise x1. If neither is, the damage is in the restart itself (fresh optimiser state), and the next probe is
a longer warmup. If the release's gain later shows only at 4x without EMA, that is reported as a finding.

#### 2026-11-22 · one job again, each arm read as it finishes, with an autocull (casmi-ce, for the lead), registered before the run

casmi-ce corrected the iteration target: what matters is no wasted compute and the earliest decision, not a 15-min
wall per job. The per-fold split paid setup (stores, compile, the step-0 evaluation) once per fold. So S2-ft runs
again as one sequential job, on whichever recipe the probe (23002) picks, and each arm is read downstream inside the
job as soon as it finishes. Code: `scripts/inverse2/s2ft/{read_scopes,arm_read,run_arms}.py` (run_arms.py replaces
run_arms.sh).
- Order: control, f0-f4, then r1-f0..r1-f4. The r8 arms answer the decision; r1 only prices the boost.
- Read weights: the step-1,000 EMA when the recipe has one (the raw step-1,000 weights read beside it on np113),
  else the raw weights. These are last.pt's, by the decision rule above.
- Scopes, built once on CPU (`read/scopes.parquet`, 7 s):
  - np113: bench's matched catalogue rows plus truths (271,600), the registered primary;
  - np250: the shortlist rows of the 248 np queries whose truth is listed;
  - e180: the shortlist rows of 628 of 1,000 queries;
  - pub C2: 769 of 778 queries.
  A shortlist query without a listed truth scores 0 under every arm, so dropping it changes no paired delta.
  The registered "e180 517" read is the matched catalogue roster, 2.9M rows (about 4 GPU-min an arm). In the job,
  forgetting is read on the e180 shortlist instead; the 517 read is for the final arm only.
- np scopes are scored under own and qtof in one pass, e180 and pub under own. RR is `grouped_rr` as issued (one
  slot per metric key). Intervals are 90%, resampling npchem's clusters (np) or queries.
- One scorer for the whole job: one model object, weights loaded in place, conditioning reapplied, and checked equal
  to a fresh `load_inverse` (parameters and buffers) before each read. f844f216 is scored first, and its np113 read
  must reproduce bench's own read of the same rows (mean RR within .005), or the job stops.
- Autocull (`arm_read.cull`), checked after every read:
  1. After control: control - f844f216 below -.03 on np113 own or on e180 stops the job. The recipe still damages.
  2. Once two r8 arms are read: stitched r8 - control on e180 below -.05 stops it (forgetting fails the decision).
  3. After f0-f2 (about 72 held np113 queries): if the stitched r8 - control upper 90% bound on np113 own is under
     +.02, the rest is culled, because the lever (+.05) is out of reach.
  4. After f0-f4: if r8 - f844f216 on np113 own is under +.02, the r1 arms are skipped (no dose question).
  A file `OUT/STOP` stops the job before its next arm.
- Predictions:
  - f844f216 parity: equal to bench's np113 read within .002 (bf16 scoring with another batch composition). At most 5 of
    113 queries change RR.
  - With the x1 EMA recipe, control - f844f216: np113 own .00 [-.02, +.02], e180 .00 [-.01, +.01]. With x4, the
    same within -.01. No cull at step 1.
  - The fold-arm reads as registered above, now against the fixed recipe's control.
- Cost: 4.8 min an arm to train (both evaluations included, as 22981's control). The read is about 1.1M rows, the
  np rows under two domains, so about 2 GPU-min an arm, plus 0.5 for the raw np113 read. f844f216 and the first
  compile take about 3. Without a cull: 11 x 7.3 + 3 = about 83 GPU-min. Time limit 170 min (2x), and I look at
  it if it passes 2x. Analytic minimum: 11 x 3.2 min of steps plus about 1 min of scoring an arm. What is left over
  is the step-0 evaluation (24 s an arm, the same model and val set every time) and about 25 s of setup an arm.

#### 2026-11-22 · recipe probe read (23002): no continuation keeps internal val; ema-x4 chosen, against the registered rule

| val_mrr at step 1,000 (step 0: .7854) | raw | EMA | predicted EMA / raw |
|---|---|---|---|
| ctl-ema-x1 | .7773 | .7758 | .786 / .783 (wrong) |
| ctl-ema-x4 | .7651 | .7748 | .779 / .766 (raw right, EMA in its interval) |

- Neither EMA is within .003 of .7854. The registered rule sends that to a longer-warmup probe, on the theory that
  the restart itself does the damage. f844f216's own run says otherwise. Its EMA val_mrr peaks at epoch 5
  (.7779 at step 4805, under its own masks) and falls to .7689 by epoch 7 (step 6727) at its decaying final rates,
  with no restart. So training further on this data lowers internal val, and our 1,000 steps at x1 (-.008) are the
  same trajectory. A warmup cannot fix that. The "control within noise of .7854" target was set without
  checking f844f216's own end of run, and no continuation can meet it.
- Library pattern: every library falls except e180 (x1 EMA .9117 against .9073). That is continued-training
  drift towards the largest training library, the same direction as f844f216's epochs 5-7.
- The EMA earns its keep at x4 (+.010 over raw), not at x1 (-.002). The warm-start EMA averages about the last 100
  steps of 1,000, as noted earlier.
- Choice: ema-x4. Its EMA is equal to x1's within .001, and the release gets 4x the movement per step. The arms are
  decided on the downstream read of the step-1,000 EMA against control's (same recipe), as registered. Internal val
  is not the objective, and the held fold is not in it.
- Leak check on configs-ema-x4 (run dirs inverse2-s2ft-ema-x4-ARM): PASS (`leak_check-ema-x4.json`).
- Make-fast, measured on 23002's training, one minute:
  - GPU at 100% utilisation for the whole minute.
  - Data workers at 1.4% CPU; the main process at 95% of a core.
  - Page-cache refault about 13 MB/s (workingset_refault_file +197k pages/min, pgmajfault +13.5k/min). That is
    reclaim of mmapped stores at a small, harmless rate, so the memory_high events cost no time.
  - So the run is GPU-bound at 5.2 steps/s (1,333 spectra/s), which is f844f216's own training rate.
  - Peaks: VRAM 24.1 GiB (23 was declared), anon 4.87 GB.
  - The job runs the training subprocesses under `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, to measure
    whether 24 GiB is allocator caching. The molecule store alone is 8.24 GiB on the GPU.
  - Left over, not fixed: the step-0 evaluation repeats in every arm (same weights, same val, 24 s, 4 min in all).
    Skipping it would take a trainer change on invfast's branch.
- Declarations: host 9G (training anon 4.9 plus the job's scorer held between arms, about 2.5), VRAM 26 (24.1
  measured plus the scorer's CUDA context). Predicted 83 min without a cull, limit 170 min.

## Amendment (c), 2026-11-22 15:45: the 18 GiB allocator cap failed; resubmitted uncapped as 23120

- 23030 and 23054 never started: 26 GiB VRAM needs a near-empty card.
- 23055 capped the trainer's CUDA allocator at 18 GiB (`S2FT_VRAM_CAP_GIB`) and declared 20 GiB.
  - Host memory: it thrashed at its 9G cap (anon 3.5G plus the 8.24 GiB molecule store's mmapped page cache;
    about 680 MB/s refault, GPU near 2%). It kept thrashing after the lead raised it to 15G. Raised again to
    MemoryHigh 20G / MemoryMax 21G, after which refault fell to 13 MB/s.
  - Measured: anon peak 6.6 GiB, memory.peak 15.1 GiB with page cache.
  - Outcome: CUDA OOM at the cap in control's first train_step, 345 s in. It tried to allocate a 520 MiB bf16
    graph buffer of 4096×65×1024.
  - So 18 GiB is below the allocator's real working set, and expandable_segments did not close the gap. The
    probe's 24.1 GiB is mostly live, not cache.
- Halving the train micro-batch to fit the cap was rejected: it halves the contrastive negatives and so changes
  the recipe the probe validated.
- Resubmitted as job 23120: VRAM 26, no cap, host 18G (anon 6.6 plus the 8.24 GiB hot store plus margin),
  snapshot 8d49f1231d17 (clean, 49b897c2).
  - The predictions in (a) and (b) are unchanged.
  - The failed control run dir was moved aside unread.

#### Stopped (inverse5, 2026-11-22)

S2-ft fine-tunes f844f216, a tokened model, and its ema-x4 arm never fit the card. 23120 was charged 25.8 G of
VRAM against the card's 24.7 G, so mlq could never run it. The lead's read is that S1-P supersedes it: the
token-free retrain gains np113 +.118 over its tokened twin with no e180 cost
(x:2026-11-22_inverse2_s1-domain-decoupling-pre-registration). So 23120 and its VRAM probe 23187 are cancelled
before start, and no S2-ft arm is read. If NP fine-tuning comes back, it starts from S1-P.
