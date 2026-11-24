---
date: 2026-11-24
line: kaggle
arm: d1-rows-lowlit-np-board-probe
status: running
result: registered before the build's checks; board read pending
topics: kaggle-serving, board-probes, prior-shift
parent: 2026-11-23: ideate, selection and ionisation falsifiers, D1 plan (docs/experiments/2026-11-23_ideate_selection-and-ionisation-falsifiers.md)
---
### 2026-11-24 · D1: the `rows_lowlit_np` board probe on .510 · registered before its checks and push

The question comes from ideate's D1: are the hidden set's present NP truths obscure, unlike np-ex's famous ones? The
lead's slot order is v7-fix (armed), then this probe, then fsi-fix.

- **Mask (`kaggle/writer/w1.py` PROBES):** `rows_lowlit_np` keeps an answer whose frozen ranking row is in PubChem,
  has `pc_literature` of at most 10 (`LOWLIT`), and is a COCONUT or LOTUS member (`LOWLIT_NP`). Every other answer
  gets the placeholder for its list position. `rows_not_lowlit_np` is its complement, so the pair sums to .510
  exactly. Written and generated rows have no PubChem provenance and fall outside the mask, as for `rows_pubchem`.
- **`pc_literature` is read from the frozen ranking, not joined.** .510's ranking already carries it on every row.
  - `casmi.eval.candidates.build_candidates` takes it from the database rows each candidate is retrieved by, and
    fills it with 0 on library-only rows.
  - The guided pool's new rows are structures outside the database, with `in_pubchem` False. So every row the mask
    can keep has the database's own count.
  - A join by ik14 inside the kernel would read the same 91M-row table a second time for the same values.
  - The check below tests the equivalence against `data/db/structures.parquet` by ik14.
- **Bundle:** .510's path as the earlier probes ran it, with one difference: w1.py has the two new PROBES entries.
  - Kernel: the same code as the rows_not_pubchem, rows_library and floored kernels (ecadd4d0), as
    marvintmb/casmi-w1-writer-probe-rows-lowlit-np.
  - Datasets:
    - `casmi-assets`;
    - `casmi-overlay-v10-guided`, in a new version that adds a `casmi-release.json` over its unchanged files. Its
      111 files are byte-equal to Kaggle's earlier version; the local copy's `__pycache__` and cache files from
      old local runs were dropped. The manifest lets push receipts pin it.
    - `casmi-writer-c2-insert-probes-d1`, derived from `-probes` (725f382a, equal to Kaggle's) with w1.py replaced;
    - `casmi-probe-rows-lowlit-np`.
  - The commit run answers the first 40 visible molecules (the release's `commit_queries`).
- **Checks (`scripts/kaggle/lowlit_np_check.py`, on the shipped w1.py).** Predictions:
  - Eval (.510's exact lists, 2,749 queries):
    - the base reproduces rr510 with 0 mismatches (p .95);
    - the pair sums to the base with 0 mismatches (p .97);
    - against rr510 × [the truth's row has the property], at most 10 mismatches worth at most .003 (p .8). The 7 of
      `rows_not_pubchem` were tautomer aliases.
  - Database: the mask by the eval's flags against the same mask by the database's, by ik14, with 0 mismatches
    (p .7). The eval rows may come from a different database snapshot.
  - Dev credit under the mask: np .005–.012, pub .17–.25, e180 0 (ideate's .008, .228, 0 are on the weight-2 lists,
    not .510's).
- **Board prediction (ideate D1, registered there):**
  - famous world .02 [.005, .035], p .45;
  - obscure world .07 or more, p .35;
  - middle .20; decision line .045, board SD .02–.03.
  - Decisions:
    - .07 or more: an obscure-NP transfer panel and a capped-popularity refit, then the second probe,
      `rows_lowlit_np & np_vendor`.
    - .03 or less: close the vendor prior and refit popularity × membership on np-ex.
    - In between: hold.
- **Gates before the push:**
  - the local e2e receipt of this exact bundle;
  - stress on the probe path only: the ood set, as a commit run. `big` is waived, since the mask does not change the
    path's sizes;
  - host and VRAM declared at the T4's cap, since no local peak of the .510 path is measured. The measured peaks set
    the next declaration (× 1.25).
  - The old kernel runs every stage in one process, so its CPU stages can't leave the lease. This is noted as a
    known exception to the lease rule.

#### Checks (24545; `data/tmp/kaggle_d1/check/result.json`), against the predictions

- **Eval, .510's lists (2,749 queries):**
  - base against rr510: 0 mismatches (held);
  - pair sum: 0 mismatches (held);
  - against rr510 × [the truth's row has the property]: 18 mismatches, worth −.0046 of mean credit. Predicted at
    most 10 and at most .003: missed.
    - All 18 lean one way: the truth's row is flagged, but the answer that scored is another row of the same key
      that is not flagged. Tautomer aliases, as the 7 of `rows_not_pubchem` were.
    - So the probe reads about .005 below the flagged truths' credit on dev. On the board this is small beside the
      .02–.03 SD.
  - Credit under the mask: np .008, pub .227, e180 0. That is ideate's .008, .228 and 0 to the third decimal, inside
    the predicted bands.
    - Truth share with the property: np .028, pub .314, e180 0.
    - RR of the flagged truths: np .88, pub .74.
  - 7,337 of 68,725 issued answers are kept.
- **Database (no-join claim):** `pc_literature` agrees on every one of the listed rows that both the ranking and the
  database have in PubChem (0 mismatches).
  - The mask differs on 215 of about 122k rows. In each of them the eval row has every flag False and the database
    has a PubChem row: the eval's catalogue deletes the C3 truths' database rows, which is what makes them absent
    there. On the board the database is whole, so these rows carry their own flags.
  - Predicted 0 at p .7. Read as held for the kernel's path: the gap comes from the eval catalogue's deletion, not a
    snapshot difference.
  - The red team traced `cands` from `build_candidates` through `merge_generated` and `merge_guided` (full joins on
    qid and ik14, so a DB structure keeps its DB row), `aligned` and `rerank` to the intercepted `top_answers`.
    Nothing selects, drops or renames the flags. A missing column would raise, and the old kernel has no fallback,
    so it would not silently mask everything.
- **Visible (insert release's dry run, 400 queries):** pair sum 0, truth flag 0; the mask carries 0 credit there.
  - 229 of 10,000 answers kept.
  - The commit run's first 40 molecules: 35 of 1,000 answers kept, in 14 queries. The commit log should read
    "probe rows_lowlit_np: 35 of 1000 answers kept, in 14 of 40 queries".
- Board read: the probe is submitted alone. Its score is the hidden credit under the mask, with the run-to-run term
  of at most .002 that the earlier probes carried.

#### State at the night's suspend (2026-11-24); next steps after wake

- **Kaggle GPU quota:** spent, 31:00 of 30 h. The page shows no reset time; the docs say only "weekly". Saturday
  00:00 UTC is my unverified recollection. The rate the counter grew while fsi-fix's commit run ran fits one
  session, so scoring reruns probably don't count.
- **This week's commit-run T4 hours, from Kaggle logs:**

  | Push | T4 hours |
  |---|---|
  | v7-fix | 3.55 |
  | casmi-w1-writer (11-23) | 3.68 |
  | nopop-safe | 3.62 |
  | rows_library | 0.58 |
  | floored | 0.58 |
  | torch-probe | 0.07 |
  | gpu-env-probe | 0 |
  | io-probe | 0 (CPU only) |
  | tok-qtof-full | unknown |
  | fsi-fix | still running at suspend |

- **Submissions:**
  - v7-fix 58811858 (04:54Z) and nopop-safe 58801268 are pending.
  - The registered v7-fix prediction is .515 [.500, .532].
- **Pushed or submitted tonight:** nothing (lead's order). The D1 probe is staged and its datasets are uploaded:
  `data/tmp/kaggle_d1/kernel`, marvintmb/casmi-w1-writer-probe-rows-lowlit-np.
- **Local jobs:**
  - 24518 (D1 e2e receipt) and 24519 (ood stress) are queued at priority 1 (lead). Raise them to 2 on Thursday if
    they still haven't run.
  - npex-510 is the rerun after the writer copy's stale caches were cleaned; it was started from a plain shell
    with the new local_e2e. If it hit 30 min, run the stratified halves `data/tmp/zero_20261123/npex_e2e_h0`/`_h1`.
    Tell genrank either way.
- **Storage (user-approved):**
  - Once 58811858 and 58801268 have scored, delete casmi-torch, casmi-e2s-pack and casmi-poe-assets-20261107.
  - Then re-read Settings > Quotas (115.29 of 214.75 GB before).
  - Re-send the catalogue version only if the projected total is at least 5 GB under 214.75. Confirm the version in
    the browser's version history afterwards. The 02:23Z version was never created.
- **After wake, restart:**
  - the v7-fix and nopop score watcher;
  - the fsi-fix commit-run status, and its T4 hours;
  - a quota read every 12 h.
- **After the quota reset, the push order is D1, then fsi-fix.**
  - D1 needs 24518 and 24519 to pass first: `bundle_receipt check`, then `kaggle kernels push`, then the commit run
    (about 0.6 T4-h). The expected log is "35 of 1000 answers kept, in 14 of 40 queries". Submit it into a free slot.
  - Probe-sized commit runs are the default. A full v7-path push needs a predicted gain that justifies about 3.6 h.

#### After wake (2026-11-24 16:40Z)

- **Scores:** v7-fix .518 (58811858) and nopop-safe .502 (58801268), recorded in the e-m1:mk@300 release record.
- **fsi-fix commit run:** complete, 4.27 T4-h. 400/400 answered with no fallback; submission written at 15,317 s.
  - It waits behind D1 for a slot. The quota still reads 31:00 of 30 h, so no new push is possible.
- **Storage:** casmi-torch, casmi-e2s-pack and casmi-poe-assets-20261107 deleted (user-approved). Neither pending
  submission still needed them.
  - Private datasets: 115.29 → 82.69 GB of 214.75, so 32.6 GB was freed. Kaggle counts unpacked sizes: the three
    listed at 12.3 GB compressed.
  - Projected with the catalogue: 82.69 + 105.8 = 188.5 GB, 26 GB under the limit, so it is re-sent (mlq 24630,
    detached).
  - Prediction: sent in 4,000–6,500 s, as before. This time the version appears in the version history within 2 h
    of sending, p = .75. It serves manifest d52f708b, p = .9 given that it appears.

### 2026-11-24 · lead: release pushes get a reduced commit run (16 visible molecules)

- **Why.** A push pays its commit run against the 30 T4-h weekly quota: 3.55-4.27 T4-h for the v7 line, which
  answers all 400 placeholder molecules. That output is never scored.
  - Scoring reruns very likely don't count. This week's commit runs total about 20 T4-h of the 31:00 the quota
    shows. Five or more reruns at about 3.5 h each would put it far past that. The counter's growth during
    fsi-fix's commit fit one session.
  - The full commit didn't catch the failure that mattered: v7 passed it and failed on the scoring rerun. That
    rehearsal is the local e2e and the stress suite's job.
- **Change.** `derive_bundle.py --commit-queries N` (tested) sets the writer header's `commit_queries`, which the
  kernel's `commit_subset` already honours. It applies only on the pinned visible placeholder, never on a scoring
  rerun or another test set. `casmi-writer-c2-slotfill-safe-cq16` is v7-fix's writer with N = 16.
  - The commit still rehearses the runtime install, compile, mounts and a whole pipeline pass on Kaggle's hardware.
  - Same pin digest (2fa29c4a) as the 40-molecule probes, which ran on Kaggle at 0.58 T4-h.
- **Prediction.** The commit run is 0.4-0.6 T4-h, against 3.6, so a release push costs about a seventh of what it
  did.
- **Check at the first push.** Read the quota before the push, after its commit, and after its scoring rerun. The
  rerun moving it would refute "reruns don't count", and the push budget would be recomputed.
- **Before its first push.** Upload the dataset, then the local e2e receipt on the exact bundle (push_arm.sh
  requires it). Pushes stay in the order D1, then fsi-fix.
