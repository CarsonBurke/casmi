---
date: 2026-11-22
line: ranker
arm: label-blind-np-panel
status: running
result: pending: guard mask confirmed label-dependent (12.7% of same-formula rivals removed vs 6.4% base); blind reference built, shard 0 replay and probe queued
topics: ranker-gbdt, dev-panels, shortcut-leakage, analogs
---

## 2026-11-22: label-blind-np-panel (ranker)

**Question.** Lead beb0a6b6, then 1b8f307c. Are the np-panel training lists' features label-blind, and what does a
label-blind build cost in coverage and list count? With that answered: the np-panel's point on the curve, and the
capacity x list-count grid that sets the learner for it.

**Finding (measured).** The bench replay's series guard is built from the panel truths: their Tanimoto >= .7
neighbours and specific-core members are withheld. On the 1,488 np dev-role lists, it removes 12.7% of
same-formula library rivals (base rate 6.4%), and 29% of lists lose at least one. The lead confirmed this is a
leak.

**Treatment.** Scratch is in `data/tmp/ranker_20261121/panel_lists/blind/`, with NOTES.md holding the full
account.
- `provenance.py` attributes each guard key to owners by the guard's own rule. 5,185 keys are attributed only to
  np dev truths; 1,487 of those are the truths themselves.
- `reference.py` builds a serving reference that releases the 3,698 non-truth keys and keeps every other hold,
  including the mirror-copy closure.
- The red-team found that the first build freed 177 copy scans of sealed spectra. It was fixed before any use, and
  the flawed manifest is moved aside.
- Code: `scripts/ranker/lists.py` `np_panel_blind` (2c1b8d40). `drive.sh` replays shard 0-128.
- The control is the same shard under the guard mask (`np_panel`).

**Predictions (before any blind read).**
- Same-formula library rivals per blind list rise from 3.87 to about 4.2-4.4.
- No list is lost: panel truths come from the catalogue.
- Shortcut probe (`blind/probe.py`): the provenance-only GBM's within-list RR is .02-.06 higher on guard-masked panel
  lists than on blind ones. Blind panel provenance RR is within ±.05 of dev np/C2's.
- Within-list AUC of `lib_sim_max` and `anb_max` falls on blind lists, because near-truth rivals now have
  references.
- +np-panel curve point (`panel_lists/curve_panel.py`, one shard, 128 lists): +.000 to +.015 on dev np at the board
  mix. With CI width about ±.03 it is not decisive alone; the 12-shard build is.

**State at 2026-11-22 01:20 (overnight; all CPU via cpujob, GPU only inside the approved stack).**

| job (cpujob name, pid) | what | decides |
|---|---|---|
| ranker-np-stack 1362619 (13G; the 16G waiter could never be admitted to the 14 GB pool and blocked the queue, killed) | `W/resume-stack.sh`: guide (OOM again at 12G with 2 workers, in guard.assess over every seed at once; now chunked over unique drawings, `refit_rank.assess_chunked`, bench tests pass; predicted peak 4-8 GB), guided evidence (GPU, mlq), fit-guided, fit-no-f, forward (GPU), then shard 0 guard-masked drive | The rankers every panel shard reads. The guard-masked shard 0 is the probe's control. |
| blind analogue hits | done: 37,175 hits over 1,487 queries, as under the guard mask; mean analogue similarity .670 to .683. The reference is built (680 scans held as copies, 103,082 freed, 3,431 owners released, all asserts pass) | Inputs to the blind shard 0 drive. |
| capacity grid | done: docs/experiments/2026-11-22_ranker_capacity-list-count-grid.md | |
| C1 read | done: docs/experiments/2026-11-22_ranker_c1-provenance-masks.md | |

**State at 2026-11-22 12:40: iteration speed (casmi-ce).** The 13G stack failed in the guide after 133 s. The cause was a latent import-order bug: `refit_rank_data` imports `refit_rank_graph` lazily inside `shared_guided_paths`, which binds `graph_cache` to a partial over `cache`. The fix is a keyword call at `refit_rank_graph.py:356`, in bench's tree, and the bench tests pass. The stack is now separate jobs, and each carries a predicted wall. A run past 2x its prediction gets looked at before it ends.

| job | predicted wall | how its decision comes within 15 min |
|---|---|---|
| ranker-np-rank: `rank-only.sh` (guide, guided evidence on GPU, fit-guided, fit-no-f) | 40 min (guide 5, evidence 15 GPU, the two fits about 10 each) | A release fit that every shard reads, so it is not cut. Each phase writes a manifest that is read as it lands. |
| forward (`refit_forward_run`) | 15-30 GPU min (unmeasured) | Off the probe's path; it runs beside the shortlist drives. |
| shard 0 under the guard and blind masks, `--mode shortlist` | 10-15 min each, in parallel | The probe's provenance read needs only shortlists. with-f reuses their phases and adds forward. |
| shards 1-11, blind | 20 min each | Independent; run in parallel under pool admission, with `curve_panel.py` read after the first 4. |
| 2q decomposition | under 5 min | A read over stored scores. |

**State at 2026-11-22 12:50: the floor of np-rank (casmi-ce).**
- The 12:40 relaunch failed again, at `casmi/molgraph.py:92`, with the same TypeError. The root cause is `shared_guided_paths`' partial over `cache`: every module first imported inside it binds that partial, and callers pass the cache positionally. The fix is in the patch itself, which now supplies the shared cache only as the default. Branch `fix/graph-cache-partial` 050ab106 (off bench 092700a8) carries it, with two tests that fail without it.
- `rank/phase-walls.json` records per-phase walls. fit-base:fit-samples dominated: 3,208 s wall at 0.82 cores. Its signed params are 1 thread a fold, and the sampled path trained the 5 folds one at a time, so it was CPU-bound and serial. `rank.fit_sampled` now trains them concurrently; a test checks the result is bit-identical to sequential fits. Predicted fit-guided:fit-samples about 12 min (was 53).
- np-rank relaunched 12:48, predicted 65 min, checked at 130.
- casmi-ce's correction: no splitting that adds setup or contention. This supersedes the 12:40 table's shard plan. Shard 0 runs blind, then guard, in one job, with the guard reusing blind's inverse scores where the pools overlap (to be measured). Shards 1-11 run in one job, in sequence, with `curve_panel.py` read as they land.
- Code ref: np-rank (launched 12:48) runs on `a0186235` (branch `fix/graph-cache-partial`). Its tree is byte-identical to bench's working tree at launch. It holds bench's uncommitted tree (`100fc9ae`, branch `bench-tree`, mostly bench's work, with the ranker's edits listed in its message) plus the graph-cache fix.

**Constraint (omnirow, for casmi-ce's verifier read, 2026-11-22).** casmi-ce's novel-NP verifier read uses a stratified subset of about 500 np-series-v1 queries; omnirow will send the qid list. These are the same panel as np-panel's development lists. A combiner trained on np-panel lists must never be read on those queries in-sample: either hold them out of the training lists, or score them out of fold by family. When the list arrives, `lists.py` takes it as an explicit hold. omnirow's fusion (a fixed z-sum, fit on nothing) is unaffected.

**2026-11-22 13:50: the guide's overrun, its cause and the fix (casmi-ce's 2x rule).**
- The guide took 2,573 s against a predicted 5 min. That is 16 `guard.assess` calls: 2 over seeds and 14 over about 2.8M product drawings in 200k chunks.
  - It ran at 24% of a core in disk wait and read about 10 GB per call.
  - The cause was my `assess_chunked`. Every call re-read the graph and molgraph indexes (keys 2.3 GB, 328 index parts 1.4 GB, and the molgraph equivalents), and a 12G scope's page cache can't hold them.
- `guard_fix/profile.py` measured the running tree on generated base-pool drawings.
  - A whole-frame call reads about 9.5 GB at both 50k and 200k, so the cost is fixed per call. At 200k it takes 18.7 s.
  - Anonymous memory over the whole profile peaked at 2.49 GB. The RSS peaks (4.5-5.6 GB, in `legacy_filters`) are mapped index pages.
- The fix (branch `fix/guard-single-pass`) runs `prepare` once over the roster and `resolve` in chunks. On the 200k sample, the old chunking (4 chunks), the fix and the whole-frame call give identical verdict tables. The fix took 32 s and read 11 GB; the old chunking took 108 s and read 32 GB.
- `guard_fix/scale.py` measures anonymous memory at 1M and 2M drawings before the fix lands.
- The guide finished before a fixed relaunch could have beaten it, so the old job continued.
- Predicted fixed guide on this roster: about 8 min (one index pass, plus 14 resolve chunks of cache-filling, much of it now cached).

**Next.**
1. When the stack lands, run `blind/drive.sh` (its GPU phases are the same approved stack's).
2. Build omni for both shard-0 shortlists (`np-clean-00000`, `np-blind-00000`). Then `lists.py assemble/prep`,
   `checks.py`, `blind/probe.py np-panel np-panel-blind`, and `curve_panel.py`.
3. Report coverage, list count and the probe to the lead. Then the remaining 11 shards, blind.
4. Read the grid and C1 against their predictions and report them.
5. Queued (casmi-ce): which 2q term absorbs the raw +.015 of L4/L31 (capacity record's follow-up). It is a read over stored grid scores.
6. Then the registry partition and seals (supply/NOTES.md: decisions A and B taken).

Bench-worktree edits (uncommitted, in bench's tree):
- the gpuscope/mlq parallelism for refit GPU reads;
- `refit_rank_run.py`'s guide scoped at 12G with 2 workers; `refit_rank.assess_chunked`; `refit_rank_graph.py:356` keyword call.
They are for bench to adopt.
