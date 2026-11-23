---
date: 2026-10-07
line: legacy
arm: operational-run-and-submission-audit
status: completed
result: v3frag_npv_s2 public .454 after Kaggle's rescore (.442 when read on 10-07; best submitted v3frag_s2 .465, was .466); V7 check OOM, no checkpoint; v6n offline 0.5209 vs matched 0.5052 (+.0158, CI +.0065..+.0265) but +.005 vs submitted boosters (unconfirmed)
topics: kaggle-serving, omni, compute-infra
moved_from: ABLATIONS.md line 1601 at b2b89c7b
---
### Operational run and submission audit (2026-10-07)

Kaggle's authenticated submission history confirms `v3frag_npv_s2` (56897735) completed with
public MRR 0.442; the best submitted reference remains `v3frag_s2` (56816780), 0.466.

- V7: mlq 11993 (`casmi-v7-check`) passed two captured-step CUDA tests, completed evaluation at
  step 0, then failed with CUDA OOM during the training call. The requested check was 300 steps;
  no trained checkpoint or completed scoring artifact exists. Its initial metrics are initialization
  diagnostics, not training evidence. Read-only review identifies delayed statistics warmup as the
  strongest explanation: the main step captures after three ordinary calls, while statistics calls
  at steps 0, 50 and 100 remain eager. The eager statistics working set then coexists with the main
  graph's retained pool (17.22 GiB private allocation in the traceback). Exact failing step is not
  logged, so confirm with instrumentation before changing capture coordination. Initial evaluation
  is eager and the configured compiler disables internal CUDA graphs; it is not evidence for the OOM cause. Do not retry the unchanged command or call this a completed V7 run.
- V8: no CASMI implementation, run directory or queued job found in this audit.
- Prepared `v3frag_v6n_s2`: V6 critic score on novel candidates only, with stage-2 boosters trained
  on the 1,602 evaluation queries the critic did not train on. Weighted headline 0.520949 against
  matched no-critic fit 0.505160, paired +0.015789 (90% +0.006465..+0.026528). Against the submitted
  reference's boosters, +0.005222 (90% -0.009653..+0.019637): superiority is unconfirmed. An alternative
  forward scoring table gives +0.017923 against its matched no-critic fit. These are single fits,
  not the protocol's full jittered-fit comparison, and NP checkpoint/recipe development used some
  of these queries. This is an exploratory leaderboard probe, not adoption evidence.
- Packaged fp16 parity succeeded (11989). The full fresh-tree rehearsal succeeded (11990):
  400 answer rows, 33.2 minutes, 13.3 GiB peak RSS under four CPUs, 29 GiB host memory and
  15 GiB GPU caps. The matched no-critic rehearsal succeeded (11991). Local timing does not predict
  Kaggle T4 timing. Artifacts: `data/tmp/v6n/val.log`, `rehearsal_*.csv`, prepared kernel metadata.
- This audit uploaded the private `marvintmb/casmi-overlay-v3frag-v6n-s2` dataset and launched
  `marvintmb/casmi-full-v3frag-v6n-s2` version 1 with `CASMI_FULL=1`, attaching the correct overlay.
  The initial shortcut kernel version 1 omitted the not-yet-ready overlay and MUST NOT be submitted.
  Corrected shortcut version 2 has both expected dataset inputs (verified by pulling remote metadata).
  Submission is not yet accepted: an early version-2 submission attempt returned HTTP 400 while
  the notebook was running. Persistent user service `casmi-v6n-submit-20261007` now waits for COMPLETE,
  rechecks remote inputs, avoids duplicate submissions, and submits version 2. It fails explicitly on
  notebook error, submission rejection or a six-hour wait limit. Status and authoritative submission
  response: `data/tmp/v6n/submission_watch.json` and `submission_watch.log`; latest submission history
  is saved as `submissions_latest.json`. The service was verified active and waiting for Kaggle at
  22:35 UTC. Full companion version 1 also remains running. No new leaderboard score yet.
  Do not rerun the old `submit_v6n.sh`, which targets version 1; use the watcher for this published run.


### 2026-11-22 · correction: v3frag_npv_s2's public score is now .454; Kaggle rescored it after 10-07

- On 10-07, Kaggle's own listing gave 56897735 a public score of 0.442 (`data/tmp/v6n/submissions_latest.json`,
  written 10-07 16:41), and this record took its number from there.
- By 11-09, Kaggle's listing (`data/tmp/lb_history_20261109.csv`) showed **0.454** for it, and still does
  (`kaggle competitions submissions`, 2026-11-22). In the same window v3frag_s2 (56816780) moved from 0.466 to 0.465.
- So the board was rescored between 10-07 and 11-09. Both numbers are genuine Kaggle readings, from before and
  after the rescore. **Use .454.**
- The rescore moved npv_s2 by +.012 and v3frag_s2 by −.001, so it was not uniform across submissions. The cause is
  not recorded here.
- Corrected against the current board: npv_s2 .454 against v3frag_s2 .465, so the np release still lost on the
  board, by .011 rather than .024.
