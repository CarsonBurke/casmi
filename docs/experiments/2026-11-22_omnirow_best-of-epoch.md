---
date: 2026-11-22
line: omnirow
arm: best-of-epoch
status: completed
result: "omni never selects a checkpoint (the last step is read and served); on the fast queries the last read sits at or above the best earlier read in 11 of 16 runs and within 1.7 SE below it in the other 5 (max -.015 +- .009); intermediate full reads dropped, fast reads kept only for the cull (.25, .5 epoch), S2/memo/probe pass (107-277 s) made opt-in"
topics: omni, checkpoints-ema, speed, training-recipe
---

## 2026-11-22: best-of-epoch (omnirow)

**Question (lead).** Before the in-training reads or the schedule are cut: does omni's best-of-epoch selection
actually use the intermediate full reads? Where did the best read fall across the ladder runs? If it is almost always
at the end, drop most intermediate reads. Measured from existing runs only; no GPU.

**Selection.** There is none. `train.py` writes `result["checkpoint_step"] = state["step"]`, the last step. Every
downstream reader (the verifier, ranker, kaggle and npchem lines; `omni/evaluate.py`, `serve.py`, `mine.py`) loads
`ema_<last step>.pt`. A subagent grep of `src/` and `scripts/` found no consumer that decides anything from an
intermediate read's npz or `reads.jsonl` fields outside training. The one reader, `kread`'s `--held-free` CLI,
takes whatever reads exist. Inside training, the intermediate reads feed the autocull, the NLL-guard
alpha controller and the donor-high counter, and the kill lines.

**What the runs read.**
- With `fast_reads` set (every omni ladder run since omni-e1), every read but the last is a fast read: 294 of S1's
  882 queries, a fixed e180-stratified third. The last read is the only full read.
- Only omni-full2 ever made an intermediate full read.
- The fast and full sel values in `reads.jsonl` are therefore over different queries, and can't be compared
  directly.

**Method.** `scripts/omnirow/best_epoch.py`:
- For each run under `runs/omni/ladder` with an `index.npz`, I re-derived each saved read's own RR from
  `reads/<step>.npz` (`kread.S1(...).own_x("all", lambda_halves)`, at the read's own cross-fitted lambdas).
- I restricted it to the queries the run's fast reads scored, and averaged it as sel is: the mean of the e180
  queries' mean and the rest's.
- The recomputed fast values match the logged ones within .0006, so the derivation reproduces the logged values.
- For the last read minus the best earlier read, the paired difference is `kread.paired_sel` over the same queries.
- (I) The own-read scores are the same in fast and full reads: `QueryReader`'s fast set drops window rows only
  from donor reads, which own RR doesn't read.

**Result** (sel on each run's 294 fast queries; f = fast read, F = full read; step 0 is the warm start's
uncontrolled read):

| run | status | reads | last − best earlier (paired) |
|---|---|---|---|
| omni-a-attnres | done | 0f .7210, 708f .7173, 1416f .7429, 2124f .7504, 2832F .7671 | +.0166 ± .0091 (2124) |
| omni-all | done | 0f .7105, 1300f .7412, 2600f .7653, 3900f .7701, 5198F .7717 | +.0016 ± .0080 (3900) |
| omni-e1 | done | 0f .7105, 731f .7251, 1462f .7541, 2193f .7734, 2922F .7759 | +.0025 ± .0070 (2193) |
| omni-e1-a200k | done | 0f .7105, 731f .7360, 1462f .7614, 2193f .7595, 2922F .7689 | +.0075 ± .0081 (1462) |
| omni-e1-match | done | 0f .7105, 731f .6598, 1462f .6925, 2193f .7063, 2922F .7220 | +.0157 ± .0088 (2193) |
| omni-e1-units | done | 0f .7105, 755f .7283, 1510f .7623, 2265f .7518, 3020F .7616 | −.0007 ± .0101 (1510) |
| omni-e1-units-list | done | 0f .7105, 755f .7396, 1510f .7535, 2265f .7547, 3020F .7564 | +.0017 ± .0070 (2265) |
| omni-full | done | 0f .7104, 800f .7036, 1600f .7481, 2400f .7449, 3200f .7556, 4000F .7545 | −.0011 ± .0079 (3200) |
| omni-full2 | done | 0f .7104, 800f .7379, 1600f .7588, 2400 .7608 (f and F)\*, 3200f .7628, 4000F .7552 | −.0076 ± .0068 (3200) |
| omni-full-control2 | culled | 0f .7061, 800f .7084, 1600f .7166, 2400 .7018 (f and F)\* | −.0148 ± .0089 (1600) |
| omni-inv-kin2 | done | 0f .7211, 706f .7256, 1412f .7367, 2118f .7435, 2822F .7735 | +.0300 ± .0081 (2118) |
| omni-kin2 | done | 0f .7211, 706f .7170, 1412f .7420, 2118f .7420, 2822F .7549 | +.0129 ± .0111 (1412) |
| omni-m1 | done | 0f .7210, 708f .7129, 1416f .7399, 2124f .7404, 2832F .7640 | +.0236 ± .0097 (2124) |
| omni-p512 | done | 0f .7134, 707f .7170, 1414f .7463, 2121f .7587, 2827F .7557 | −.0030 ± .0070 (2121) |
| omnirow-b | done | 0f .7204, 706f .7216, 1412f .7496, 2118f .7485, 2822F .7685 | +.0189 ± .0108 (1412) |
| omnirow-c | done | 0f .7204, 706f .7289, 1412f .7423, 2118f .7499, 2822F .7570 | +.0071 ± .0077 (2118) |

\* The cull's full read and the fast read at 2400 were both saved to `reads/2400.npz` (runs from before the
uncontrolled read took `_full`), so the row shows the file's read for both. omni-full-control (culled at 2400; its
last read is that same file) has no comparison. The killed and crashed runs have no last read.

- The last read is at or above the best earlier read in 11 of 16 runs, by over 2 SE in omni-inv-kin2 (+.030) and
  omni-m1 (+.024).
- It is below in 5 runs, all within 1.7 SE. The largest is the culled control omni-full-control2, at −.015 ± .009.
- No run's best earlier read beats its last read by a margin the reads resolve. A best-of checkpoint would buy
  nothing measurable.
- (I) The best earlier read is the maximum of 3 or 4 noisy reads, so it is biased upward. The −.001 to −.008 gaps
  are what that bias alone would produce.

**What the intermediate reads cost and do.**
- Fast reads take 25–60 s each, 3 a run plus the step-0 read: 1–10% of a run's wall. On omnirow-b/c that is
  163–227 s of 1,650–2,250 s (`read_seconds` against `result.seconds`).
- The autocull fired 3 times in the 20 runs, always at the third fast read (step 2400 of 4000):
  - omni-full-control: sel below the reference.
  - omni-full-control2: NLL excess.
  - omni-full2's first segment: NLL excess; the run was then resumed and finished.
- The last full read costs much more: 218–432 s. Of that, the kg pass (S2, memorisation and probes; `seconds[1]`
  in the read npz) took:

| run | kg pass |
|---|---|
| omnirow-b | 107 s |
| omnirow-c | 108 s |
| omni-p512 | 152 s |
| omni-m1 | 197 s |
| omni-kin2 | 277 s |

- A subagent grep found no consumer of S2, memo or probes outside training: not the verifier, ranker, kaggle or
  npchem readers. The only consumer is `fit-prior`'s offline scalar prior, a diagnostic whose result reads
  "served: none".
- The fp32 agreement was already opt-in (`fp32_reads`, 0babac83).

**Adopted (lead, 2026-11-22), on branch omni-reads:**
- No intermediate full reads. With fast reads, `full_reads` was already the last step alone.
- Fast reads only with the cull on, at `read_every`'s first `cull_reads` multiples. "omni" sets `cull_reads` 2
  and `cull_epochs` .25, so it reads at .25 and .5 epoch and the two-read lines can fire at .5.
  - The gain line, which pairs three reads and never fired, needs `cull_reads` 3.
  - `cull_reads` 0, the field's default and what configs from before the field read as, keeps every
    `read_every` read. So the recorded runs' cull replays are unchanged.
- A run with fast reads and `--no-cull` reads only at its end, and skips the warm start's step-0 read as well.
  Rank-unit runs keep the phase-B boundary read.
- The controllers and kill lines judge only these reads:
  - At `kill_nll_after` .30, the NLL kill line is judged at .5 epoch and at the end, instead of at .5, .75 and the end.
  - With `--no-cull`, the NLL guard's alpha, the donor kill line and the NLL kill line don't run before the end.
    For "omni" that costs nothing: it has one alpha.
- Guards:
  - `check_cull` refuses a sized config whose capped reads leave fewer than two at or after `cull_after`. For
    example, `--read-every 500` with `cull_epochs` .25 would otherwise never cull.
  - A resume must keep `fast_reads`, `cull_reads` and `cull_after`. An in-flight run from before the field resumes
    with `--cull-reads 0` and its own `cull_after`. Turning the cull off on resume is allowed.
- `kg_reads` (default off) gates the kg pass. `fit-prior` refuses a run read without it.
  - Its shapes are fitted either way, so S1's graphs and scores don't change.
  - Off, the kg set's warm-up batches are skipped, so shape buckets only kg batches take are not compiled or
    captured.
  - A reference read is paired on S2 only when this read has S2, keyed on the read rather than the config.
  - `kread.summarise` now reports fp32 agreement without S2, as `fp32_reads` alone asks.

The time saved is still to be measured, on the next omni run that uses these defaults; the result will be appended
here.

## 2026-11-23: correction, culled runs' full reads (lead's red-team)

`scripts/omnirow/best_epoch.py` read `reads/<step>.npz` for every read. When a run is culled, that file holds the
step's fast read, and its full read is `<step>_full.npz`. The script now takes a read's own file: the record's
`file`, else `<step>_full` for a full read, as `train.fit_prior_run` does. Rerun output:
data/tmp/omnirow_20261123/best_epoch_rerun.txt.
- omni-full2: its step-2400 fast and full reads now differ (f .7608, F .7588; before, both were the fast file's
  .7608). Last − best earlier is unchanged: −.0076 ± .0068 (3200).
- omni-full-control2: 2400f .7018, 2400F .7015, last − best earlier −.0151 ± .0089 (1600). It was −.0148 ± .0089.
  At 1.70 SE below, it is still "within 1.7 SE".
- omni-full-control (culled; not in the table above) now has a row: 0f .7061, 800f .6622, 1600f .6580, 2400f
  .6787, 2400F .6806, so last − best earlier is +.0184 ± .0135 (800). "Earlier" now excludes the last step's own
  fast read: a culled run reads fast and full at its last step, and its fast read is not an earlier checkpoint.
  The step-0 warm start stays excluded, as before.
- Every other row is unchanged. The result stands: omni selects no checkpoint. Counting omni-full-control, the last
  read sits at or above the best earlier one in 12 of 17 runs, and within 1.7 SE below it in the other 5.

Resuming a run from before `cull_reads`: pass `--cull-reads 0` and its own `cull_after`. For an "omni" preset run
that is `--cull-epochs 0.5`, the preset's value before this branch, which is now .25. A resume that changes either
is refused by name.
