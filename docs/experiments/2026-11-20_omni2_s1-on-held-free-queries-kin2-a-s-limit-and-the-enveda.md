---
date: 2026-11-20
line: omni2
arm: s1-on-held-free-queries-kin2-a-s-limit-and-the-enveda
status: legacy
result: S1 sel all 882: omni-e1 .7352 (+.0393 vs kin .6959), held-free 780 .7431; kin2 S1 .6898 (NLL .446 vs .413), W1 kin2-kin -.008 [-.018,+.002]; Enveda block kin2 .782 vs leaky stage2 .967; qid join defect found
topics: omni, dev-panels, eval-protocol
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 21314 at b2b89c7b
---
### 2026-11-20 · omni2: S1 on held-free queries, kin2-a's limit, and the Enveda series panel · CPU reads, queued GPU

**S1 without the guard's truths.** The series guard holds 102 of S1's 882
truths: 95 by list key, the rest by corpus mol_id. A read on all 882 is
partly a read on structures the guarded runs never trained on. So reads now
report `held_free` (780 queries) beside `all`. The code is
`casmi.e2s.kread.s1_held`/`subset_sel`, `kread --held-free` for archived
reads, and `held_free` in omni's own full reads. The archived omni runs
trained before the guard, so for them the split is descriptive.

| read (sel) | all 882 | vs kin 16400 | held-free 780 | vs kin 16400 |
|---|---|---|---|---|
| kin 16400 | .6959 | | .6989 | |
| omni-e1 (final, 2922) | .7352 | +.0393 +- .0082 | .7431 | +.0442 +- .0087 |
| omni-full2 (final, 4000) | .7331 | +.0372 | .7393 | +.0404 |

Fast reads count only the queries whose truth they scored. A review caught
the CLI labelling a fast read as full, and that is fixed.

**kin2-a (22289) hit its 15-min limit** during the final 16400 read, after
step 16400. ema_13940, ema_15000 and ckpt (15000) were kept. kin2 S1 sel is
.6910 at 13940 and .6898 at 15000; kin had .6932 at 13940. That is within
noise and slightly under, as predicted. mlq marks a limit kill FAILED, which
skipped its dependents. kin2-b (22310) resumes from 15000, and the chain
was resubmitted as 22311-22315. Spent: 15.0 GPU-min, for 30.0 so far.

**Enveda series panel, block 00000-00128.** Bench issued a 64,000-row
shortlist: 128 queries x 500 rows, all formulas. `evaluate build --shortlist
--panel` packs every row, read through the panel's own spectrum store (its
peak cap and adduct table are the corpus's). It has 128 truths, 63,961
scored rows (39 SMILES without a record), 550 spectra and 274,795
instances. The build is `data/e2s/omni/enveda-s1`. `casmi.omni.panelread`
reads omni beside stage 1, stage 2, F and q on these rows. It uses the
grouped RR@25 over the list as issued, with one slot per metric key from
the row's SMILES (the shortlist's ik14 differs on 5,345 rows). There are
two scopes:
- truth formula, as bench reads F and q;
- the whole shortlist.

The incumbents, n = 128, paired against F with a 90% bootstrap:

| scope | stage1 | stage2 | F |
|---|---|---|---|
| truth formula | .882 (-.038) | .967 (+.047 [.019, .079]) | .921 |
| shortlist | .865 | .956 | .916 |

**Query numbering.** `answers.parquet`'s qid, and `catalogue-v1/rosters`'
qid, number queries otherwise than the input row (`read_queries`) that the
pipeline keys its score files by. The two differ on 1,478 of 2,000 Enveda
queries. My first build joined on answers' qid and found 10 truths. Joining
through molecule_id maps all 2,000 one to one (`evaluate.panel_answers`).
Bench's `scripts/bench/incumbent_compare.py` joins answers' qid to the
shortlist the same way, so its conditional reads take the wrong truths. Only
10 of block 0-128's queries match. This was reported to bench and the lead.

**Queued panel scores** (snapshot 5986581a0004): kin2 (22328, after kin2-b),
omni-kin2 (22329) and omni-inv-kin2 with --without-inverse (22330), each
after its training job.
- Price: 1-2 GPU-min each, 4.5 for the three.
- Analytic minimum: 275k instances is a seventh of W1's 1.92M, whose graphs
  and read take about 110 s, so 15-20 s each.

The panel's q is read once bench writes `writer/rows.parquet`. NP follows
when bench publishes it.

**Budget.** 30.0 GPU-min spent, about 40 queued: kin2-b 5.6, W1 kin2 2.5,
the pair 21, their W1 scores 6.5, panel 4.5. That is about 10 over the
60-min allowance, so the lead was asked to extend it.

**Revision: the lead's GPU job hygiene, checked against the queue.**
- **Persist before post-processing.** omni's trainer saved each
  ema_<step>.pt after that step's read, so a slice killed mid-read lost the
  model, which is how kin2-a lost ema_16400. It now saves before the read
  (c115a4a). Reads already write their raw npz before summarising. Scores
  write their parquet as the job's last step, and panelread and reports
  run on CPU.
- **Checkpoints.** omni checkpoints at every read, a quarter epoch: about
  705 steps, or 76 s plus the read. kin2-b's resume is 1,400 steps.
- **Host staging.** W1 and the panel are packed on CPU. The panel's edge
  count, the one input built inside a score job, is GPU matching: W1's
  took 60 s, so the panel's is about 9 s.
- **CPU rehearsal.** omni's trainer and scorer run only on CUDA, through
  graphs and compiled kernels, and GPU tests stay off the host. So the
  rehearsal is the CPU suite (32 pass) plus every host step on real
  inputs: the panel build, the incumbents' panelread, and the held-free
  reads.
- The omni pair and its scores were requeued on snapshot e27b6fb54d46:
  omni-kin2 22331 and omni-inv-kin2 22332, held for the kin2 W1 check;
  W1 scores 22333 and 22334; panel scores 22335 and 22336. Panel kin2 is
  still 22328.
- A review of panelread found that `fit_weight` kept queries whose true row
  one score leaves unscored, which pulls w toward a flat fusion (2.03 to
  1.39 on synthetic data). Fixed in 4cab0e2. A row one score leaves
  unscored now fuses at that score's query mean. The incumbents' reads are
  unchanged.

**Revision: the panel's references (lead).** The incumbents trained on the
panel's own spectra, which is why stage 2 reads .967. Until guard-clean
incumbents exist, omni on the panels is paired against guard-clean
references only: kin2, and a one-weight fusion with a clean c2 if one
appears. panelread now pairs against the first `--name` by default and
labels every read that uses an incumbent, alone or fused, "leaky ceiling".

**Result: kin2 (22310 resume, 22311 W1, 22328 panel).**
- **S1 at 16400.** sel .6898 against kin's .6959: -.006 +- .008 on all
  882 queries, +.004 +- .008 on the 780 held-free ones. Truth NLL is .446
  against kin's .413. That misses my .02 prediction; the extra NLL falls on
  the guard's unseen truths, and selection is within noise.
- **W1 same-formula RR, kin2 - kin.** -.008 [-.018, +.002] over n = 2,215,
  no cell beyond noise. For scale, omni-full2 - kin is +.046
  [+.036, +.058]. So the warm start is reproduced within noise, and the
  pair (22331, 22332) was released.
- **Guard-clean.** kin2 trains from a fresh initialisation; only fwd-v2's
  training hyperparameters are read. It is the panel's clean reference.
- **Enveda panel, block 0-128.** kin2 reads .782 on the truth formula and
  .779 on the whole shortlist. Leaky ceiling, truth formula: stage2 .967,
  F .921, q .897, stage1 .882. One-weight fusions with a leaky score fit
  w of about 5-17 on it and land at that score's own read.
- **Report memory.** `evaluate report` rebuilt W1's served view from the
  3 GB of pool, stage 1 and served tables, about 9 GB resident. With swap
  at 60 of 60 GB, it stalled holding 8.8 GB of swap and was killed. The
  view is now cached on disk, bound by sha256 to its inputs (1a5679a). The
  same-formula reads above were run without it, under a 6 GB cap.
- **GPU spent.** About 6 for kin2-b, 1.9 for the W1 score and 2.7 for the panel score.
  Running total about 40 of 70 (the lead approved 70).

**Revision: omni-kin2 slice a (22331) hit its 15-min limit, at step 900.**
- **Cause: a cold compile.** Prewarm took 612 s. Every graph missed
  inductor's cache (35 fxgraph misses, 453 s compiling), because the
  guard's plan has other shapes than omni-e1's.
- **Steps were faster:** 82 ms/step against omni-e1's 108.
- **Kept:** ema_706, ckpt and the 0 and 706 fast reads; its graphs are
  now cached.
- **Resubmitted:**
  - omni-kin2-b 22365 resumes: about 6 GPU-min, warm cache, 2,116 steps.
  - omni-inv-kin2 22332 will compile cold too (J's graphs are new), so
    it gets a guarded resume slice, 22366.
  - Scores were moved behind the slices: omni-kin2 22367 (W1) and 22369
    (panel); omni-inv-kin2 22368 (W1) and 22370 (panel).
  - omni-p512 also compiles cold, so it gets a third guarded slice
    (22371); its scores are now 22372 (W1) and 22373 (panel).
- A guarded slice exits at once when result.json says done.
- **Spent:** 15 GPU-min, about 56 in all. If every queued slice runs to
  its limit, the total stays under 150.

