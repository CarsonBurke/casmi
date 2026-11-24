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
