---
date: 2026-11-21
line: kaggle
arm: the-floor-probe-registered-before-submission-one
status: legacy
result: pre-registration only: floor probe (.5% min-intensity mask) on the board; predicts .097 [.028,.189] at phi_floor 0, .197 at .25, .494 at 1; point .10 means no added floor
topics: kaggle-serving, board-probes, prior-shift
parent: 2026-11-20 — Write gate: one distribution over catalogue rows, writes and neither (proposed, predictions)
moved_from: ABLATIONS.md line 24603 at b2b89c7b
---
### 2026-11-21 · kaggle: the floor probe, registered before submission · one Kaggle submission (lead-approved)

**Built.** A new version of `casmi-writer-c2-insert-probes`, staged from `.worktrees/kaggle-floor` at 8dae0ac with
`build_assets --writer ... --frozen-writer data/kaggle/casmi-writer-c2-insert --commit-queries 40`. Only `w1.py`
(with `floored`) and the receipt differ from the version the earlier probes used. The probe dataset is
`casmi-probe-floored`. The kernel, `data/tmp/kaggle_20261121/kernel-probe-floored` (marvintmb/casmi-w1-writer-probe-floored),
has the same code as the rows_not_pubchem probe kernel. Probe tests pass (12).
- Locally, on the converted visible test, the mask keeps 14 of 400 queries (.1%: 19; 1%: 9) and 1 of the commit run's
  40 molecules. Expected commit log: "probe floored: 1 of 40 queries answered".

**Registered prediction** (the posterior from the two reads, table above): .097 [.028, .189] at phi_floor 0, .197
[.124, .282] at .25, .494 at 1. Point prediction .10, i.e. no added floor. Below .12 means phi_floor ≲ .1; above .30
means phi_floor ≳ .4.

**Map to omni-scale's m1-aug mixture.** Assume a board of W1-pub and W1-np in proportion w : 1−w, with no added
floor. Then score ≈ d × (.0497 + .2121w), with d ≈ .77 for board difficulty, so w ≈ (score − .038)/.163. omni-scale's
phi is .417w + .073(1−w). For example, a score of .10 gives w .38 and phi .20; .15 gives .68 and .31; .20 gives 1.0
and .41. With an e180 share e, scale the score by 1/(1−e) first. A score above about .21 needs a floor beyond W1-pub's.
- Uploaded 2026-11-21 ~21:10 UTC: a new version of casmi-writer-c2-insert-probes and a new dataset,
  casmi-probe-floored. The first version also carried a stray `__pycache__/w1.cpython-312.pyc`, written by my local
  import of the staged `w1.py`, and would have failed the kernel's `verify`. It was replaced at once by a clean version
  (247 files on Kaggle, equal to the staged set). Kernel marvintmb/casmi-w1-writer-probe-floored v1 pushed; commit run
  queued.

**Result (submission 58690149, scored 2026-11-22 03:41 UTC, after about 4.9 h pending): .003.** This is below the
registered interval even at no added floor (.097 [.028, .189]).
- The score is the share of queries the mask keeps times their RR. At an RR of about .5 on the kept queries, the
  board's natural pass rate at .5% is about .5-1%. That is below W1 e180's .024, and far below W1 pub's .417 and
  np's .073 (phi_ref above).
  - Reading: no added floor (phi_floor ≈ 0). The board's scans keep peaks below .5% of the base peak in nearly every
    query, as Enveda-like (e180) spectra do and pub's do not.
  - The kept queries' RR can't be separated from their count in one number. A kept set that is both small and hard
    would read the same. Either way, the floored share is at most about e180's.
- The map to omni-scale's mixture is out of range: w = (.003 − .038)/.163 < 0. This board is not a W1-pub/W1-np
  mixture in its peak floors. It is not a mixture at w = 0 either, because np alone predicts about .038.
- For the m1-aug floor prior: the board gives no support for drawing added floors. Its spectra keep their weak peaks,
  so a model that serves them should see weak peaks in training, not have them pruned.

