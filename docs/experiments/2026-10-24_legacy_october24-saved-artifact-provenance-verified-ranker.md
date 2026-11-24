---
date: 2026-10-24
line: legacy
arm: october24-saved-artifact-provenance-verified-ranker
status: legacy
result: A3-vs-C artifacts verified (judge rerun A3-C +.013428, P .991); ranker complement gate inconclusive (AUC .657, hard switch -.0181 [-.041,+.006]); DiffMS weights qualified on cost, blocked on fidelity
topics: eval-protocol, neural-ranker, generation
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6206 at b2b89c7b
---
### October24 (c): saved-artifact provenance verified, ranker complement gate inconclusive, identity folds and receipts (cached, short CPU only)

Status: two cheap measurements and prospective engineering. The only queue use was two short MLQ CPU jobs for the gate's
inner OOF (14774, 64 s; 14775, 104 s). No submission, no held or cancelled job revived. Packets:
`data/tmp/provenance_20261024/REPORT.md`, `data/tmp/complement_gate_20261024/REPORT.md` (pre-registration `prereg.json`,
sha256 `58b9278a…`).

**Provenance of the A3-vs-C artifacts: verified.**
- The judge manifest's 47 inputs and 73 outputs match their sha256. The W1 source tree and the judge's source match their digests. No dependency of any bag or stage-1 table is newer than it.
- C's eight per-fit headlines and bag recompute exactly (bag headline .54061), and so does A3's bag (.56493).
- The judge rerun reproduces A3 − C +.013428 [.00308, .02727], P .991, with per-query RR frames identical.
- C and A3 share one qid → fold map at both stages (2,749 qids, 0 differing; qid 910 has no pool rows). So positional folds did not alter this result.
- Gaps: Cenv's per-fit caches were never saved and its worktree (`.worktrees/omni`) is gone. The audit reports it ran at 8 threads against C's 24, so Cenv-vs-C differences carry a thread confound. C's October 7 stage-1 tree is gone (consistent with the R2 parity refit, inferred). No stored result is invalidated.

**Ranker complement discriminator (plan item 5; forward_ranker_gap plan 1): inconclusive under the pre-registered rules.**
- Setup:
  - A logistic gate on nine observable disagreement, margin and acquisition features.
  - Trained on 260 fold-4 queries, with an inner-OOF refit of the baseline ranker, because the saved one had seen fold 4.
  - Read out once on reserved fold 1 (n = 243). Both references reproduce exactly first (.475262, .480885).
- Separability: AUC .657 for "blend better where they disagree" (184 queries, 42 blend-better), one-sided 90 % lower bound .574. Not killed.
- Value:
  - Hard switch −.0181 [−.041, +.006] (np −.021, pub −.017).
  - Soft mix −.034 [−.065, −.004].
  - Pool-feature variant −.003. Constant λ .05 mix without a gate +.003 [−.009, +.016].
  - The flexible addition (control_added) is +.0056 [−.021, +.020].
- Why: where they disagree the blend wins 42 times (mean +.36 RR) and loses 142 times (mean −.50). Even in the gate's top decile it wins 16 and loses 20. The disagreement is predictable but not exploitable.
- The pre-registered env-confidence gate (descriptive) has fold-1 AUC .524, lower bound .42, e180 .39, and is thread-confounded. It would be killed.
- Consequence: "better combination" of existing forward evidence is closed as the lever, and gating stops. The forward lead now needs new evidence: features that separate hard same-formula rivals (gap plan 2). The other open lever is candidate support (.161 of reserved headline weight is missing from the shortlist). Plan item 6, the inverse ensemble at stage 2, was conditional on items 3 or 5 being positive and stays parked unless item 3 is.

**Identity folds and receipts (prospective; plan item 7, first two contracts).**
- `casmi.rank`:
  - Folds are a split of query identities: `fold_table`, `folds_of`, `ranked_folds`.
  - Every ranked `--out` carries its `fold` column and a receipt beside it (`<out>.receipt.json`, written atomically).
  - Stage 2 takes its split from the stage-1 table (all queries) rather than re-splitting its shortlist. `--fold-map` fixes it explicitly.
  - Without a map, the default is exactly the old positional split of a table that holds every query, so current results reproduce. The provenance check above shows they did.
- The same split is now used by `transductive`, `studies.combiner` (from the stage-1 table) and `studies.rescore_non_np` (from the ranked table).
- `casmi.receipt` records:
  - the sha256 of every input file;
  - in-memory tables such as the fold map;
  - every setting that changes a result (path spellings excluded, score names kept);
  - the sha256 of each loaded `casmi` module and of the running script;
  - library versions.
- Uses of the receipt:
  - `s2_sensitivity --fits-dir` resumes only if its receipt matches, naming each difference, and refuses old receipt-less caches. Its `--out` carries fold and receipt like `rank`'s.
  - `lb_calibration --json` embeds its receipt.
- The v13 adapter is unchanged. It runs `rank` and `s2` on the archived W1 source, which has no fold map, so its frozen-universe `fit_oof` patch stays correct there. A first attempt to route it through `--fold-map` would have failed on that source; the second independent review caught this before any run.
- Receipts are claimed atomically (`os.link` of a per-process temp file), so the jobs of a split bag that start together race safely: one claims and the rest compare.
- Not done (still on item 7): initialiser split binding, physical-step schedules, canonical expected-tie RR.

**DiffMS isolated, data-advantaged comparator (plan item 4): qualified on cost, blocked on fidelity.**
- Packet: `data/tmp/diffms_compare_20261024/QUALIFICATION.md`. The released weights were trained with HMDB. They and their outputs stay in the packet and never enter competition models, features, pools or submissions.
- Archive: Zenodo 23542112, size and MD5 as published. The files are dated 2025-04-01 with the legacy MIST encoder; that this is the paper-era weights repackaged is inferred, not verified.
- Strict load passes for all three checkpoints, with zero missing or unexpected keys.
- Environment: an isolated Python 3.9 environment on the official pins, except torch 2.8 for the RTX 5090.
- Certification, MLQ 14777 (169 s, 4 queries, 100 draws, 500 steps): 15–18 s per query at 19–25 heavy atoms and 87.5 s at 60, about 9 GB VRAM. The GPU was shared, so these are upper bounds.
- Predicted sampling cost: block_16 about 5 GPU-min, block_32 about 12, block_64 about 20, as three short jobs. The paper-based estimate of about 256 GPU-min was about 13× too high.
- Leak test, after its red-team, MLQ 14778 (49 s): the test can now fail, and it passes. Same-seed outputs are unchanged by target bonds, fingerprint or InChI. They do change when the conditioning is replaced by a decoy fingerprint or another query's spectrum, so the measured spectrum and formula are the only live input. Training-set overlap with our spectra is unknown per query.
- Blocker: the release lacks the training-set edge-type marginals and `max_n_nodes`, which set the sampler's prior, transitions and one decoder input. The stand-ins computed from our corpus are cost-only. The runtime and evaluator now refuse them for scoring, so no output so far is faithful DiffMS.
- Next, needs a user decision: compute the constants inside the packet from the MassSpecGym preprocessed archive (778.7 MB; not on the disallowed list, but not authorised here), or get them from upstream (issue #29). Then rerun the same 4-query certification (about 3 min) before block_16.

