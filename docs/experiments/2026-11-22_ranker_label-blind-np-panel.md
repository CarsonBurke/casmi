---
date: 2026-11-22
line: ranker
arm: label-blind-np-panel
status: running
result: pending: guard mask confirmed label-dependent (12.7% of same-formula rivals removed vs 6.4% base); blind reference built, shard 0 replay and probe queued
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
| ranker-np-stack 4158611 (13G; the 16G waiter could never be admitted to the 14 GB pool and blocked the queue, killed) | `W/resume-stack.sh`: guide (2 workers in 12G after an OOM at 6G with 4; predicted peak 7-9 GB), guided evidence (GPU, mlq), fit-guided, fit-no-f, forward (GPU), then shard 0 guard-masked drive | The rankers every panel shard reads. The guard-masked shard 0 is the probe's control. |
| ranker-blind-reference 2547334, then ranker-blind-analogs (chain buco8swf5: waits on that pid and the grid's) | the fixed blind reference, then analogue hits for the np dev queries | Inputs to the blind shard 0 drive. |
| ranker-capacity-grid 2664996 | `diag/grid/grid.py` 100% arms (L31/L8/L4/lin, ref-1 rerun under shared bins); 25 and 50% done | Lead 55897a00: is the combiner over-parameterised? Predictions in `diag/grid/PREDICTIONS.md` (L8 within ±.01 at 100%; P(lower capacity beats ref by >.01) ≈ .25). |
| ranker-c1-read (requeued 01:45, background bqeq4hiaa) | `c1_loco/read.py`; the first run stopped at its control assert: c1-served's re-render flips a `lib_sim_mean_pct` tie on a few rows (2 of 200k sampled; the base matrix reproduces e-m1@300 to 5e-7). The masks are now read against c1-served | C1 step 1. Predicted: own-collection pub C1 +.01 to +.04; own-domain pub C1 -.10 to -.20; np C1 about flat. |

**Next.**
1. When the stack lands, run `blind/drive.sh` (its GPU phases are the same approved stack's).
2. Build omni for both shard-0 shortlists (`np-clean-00000`, `np-blind-00000`). Then `lists.py assemble/prep`,
   `checks.py`, `blind/probe.py np-panel np-panel-blind`, and `curve_panel.py`.
3. Report coverage, list count and the probe to the lead. Then the remaining 11 shards, blind.
4. Read the grid and C1 against their predictions and report them.
5. Then the registry partition and seals (supply/NOTES.md: decisions A and B taken).

Bench-worktree edits (uncommitted, in bench's tree):
- the gpuscope/mlq parallelism for refit GPU reads;
- `refit_rank_run.py`'s guide at 16G.
They are for bench to adopt.
