---
date: 2026-11-19
line: legacy
arm: toy-unlisted-what-the-never-listed-32-is-made-of
status: completed
result: never-listed .32 splits: (a) DB-present but cut ~.015 (upper .05-.07); absent and unreached <= .30, of which edit/assembly-reachable (b) ~.13-.21 and novel (c) ~.09-.17; popularity break between ranks 1-5 and 6+
topics: toy, c3-absent-truth, popularity
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11555 at b2b89c7b
---
### toy-unlisted: what the never-listed .32 is made of (2026-11-19, completed, CPU)

- **Question.** Split the hidden-like never-listed term (.32 [.24, .41], basin DESIGN §1) into:
  - (a) in a DB but cut by stage 1 or lost to normalisation;
  - (b) absent but reachable by edits or assembly from DB pieces;
  - (c) novel.
  Also measure ranking against truth popularity. This covers basin's test A.
- **Measurement scope.** W1's offline twin on eval_v2g (41.5M rows, 2,236 queries with a true row).
  - Truths are reweighted to the no-spectra reference (`query_weights`, obscurity 1; C2 np+pub n 883, n_eff 101).
  - Pseudo-truths are every non-true DB row: structures scored with no spectrum of their own. Their shortlist
    survival lower-bounds a DB truth's.
  - Eval truths carry series. The darkest reference cell holds 14 truths and .32 of the reference weight.
- **Predictions.** Only the cost was written before the run. I expected (a) at .02-.06, driven by popularity,
  and expected W1's RR to fall about .2 toward dark truths. Both were wrong in the direction of a healthier DB
  side.
- **Stage-1 cut.**
  - Eval truths: stage 1 cuts 20 of 2,236, and one of them is an NP member. C2 survival is .994 reweighted.
  - Pseudo-truths: NP members survive almost wholesale. Dark (popularity bin 0) NP rows survive .80 pub, .86
    np, .99 e180, falling to .58 in windows with more than 200 NP rows (122 queries).
  - Non-NP rows are decided by evidence and popularity (.03 survive in bin 0, .64-.82 in bin 3).
  - Clearing a truth's NP flags costs about .12 RR (.607 against .727 weighted).
- **Popularity curve** (C2 np+pub RR by the truth's popularity rank in its pool, W1 / served):
  - rank 1: .878 / .923;
  - 2-5: .767 / .794;
  - 6-25: .638 / .682;
  - 26-100: .673 / .696;
  - 101-500: .720 / .689;
  - 500+: .756 / .757.

  The break is between ranks 1-5 and 6+. Below that W1 is roughly flat. Served c2's gain (+.025 raw) sits on
  the top 25 and is 0 reweighted (.727 / .727). Prior-only reweighted RR is .08.
- **Split of .32.**
  - **(a) ≈ .015, upper about .05-.07.** Its parts:
    - NP cut ≈ 0-.01 on real truths. The pseudo-truth bound is ≤ .03 per query, or ≤ .05-.07 per row if a
      third of the hidden set is dark NPs.
    - Charged or salt NP ≈ .003; window or adduct ≤ .002; keys 0; unreadable-query fallback about 3/400.
    - PubChem-only dark truths: unidentified, since the pseudo-truth bound is vacuous for non-NP rows.
  - **Absent and unreached ≤ .30.** (b) ≈ .13-.21 and (c) ≈ .09-.17. P(b | grammar-unreached) is .48 for ≤2
    vocabulary exchanges (mmp `tables.md`, `two.parquet`; assembly's `held_beyond` overlaps it and was not
    unioned) and .63-.70 for core-held (M4). This assumes hidden absent truths resemble post-2017 NPs against
    the 2017 world. The judge ratio C3/(C3+Z) = .31 against strict reach .25-.31 is consistent but weak.
- **LB probe.** A deep-tail probe (only the rows past rank 500, NP members first, by inverse evidence) was
  designed and withdrawn. On the 20 truths actually cut it scores RR 0 for 19 of them; the one cut NP truth
  lands at rank 31. It cannot resolve (a) at about 133 public queries.
- **Design implication.**
  - Effort goes to writing (b): holder retrieval from the spectrum, then ≤2-exchange or multi-site edits on
    the holder, then ranking among holder edits.
  - Retrieval needs one cheap fix: admit every NP member in the window to stage 2, about 1.5% more stage-2
    rows. That removes the NP part of (a) for less than it costs to measure it.
  - The prior has no measured loss at hidden weight.
  - This disagrees with the rethink's "~.12 DB-present but cut".
- **Cost.** `casmi.studies.unlisted fate`: 42.5 CPU-s, anon peak 1.07 GB, against a predicted 0.6-0.8 and a
  minimum of 0.4. The scratch first pass took 2.2 GB, caused by window-expression broadcasts, which the
  rewrite fixed. A red-team subagent's corrections are adopted (NOTES, last section).
- **Files.** `data/tmp/toys_20261119/unlisted/{NOTES.md,study/}`; code in `src/casmi/studies/unlisted.py`.

