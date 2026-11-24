---
date: 2026-11-21
line: omni2
arm: scores-within-1e-5-rank-as-a-tie-in-every-evaluation
status: completed
result: tie rule (scores within 1e-5 tie, expected RR) moves 1-15 queries per score on W1 same-formula (2,215), no aggregate by more than 1.1e-4 (omni-kin2 .42816 -> .42819); omni cannot rank isomers on 2-7 peak spectra
topics: eval-protocol, metric-key, omni
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 21807 at b2b89c7b
---
### 2026-11-21 · omni2: scores within 1e-5 rank as a tie in every evaluation · note, CPU reads

Rule (`casmi.metric.place` and its polars form `place_expr`, `TIE_RTOL = 1e-5`): two scores tie when they differ by
at most 1e-5 x max(1, |s|), where s is the truth's score. A tie is scored as expected RR. Before this, only an exact
equality tied, so when the evidence could not separate two candidates the order came from reduction noise: batch
layout, kernel or precision.

Readers on the rule:
- `metric.key_counts`, so also `grouped_rr` and `eval.report.tie_counts`;
- `fgate_standalone.per_query` and `standalone`, the same-formula read that omni evaluate, e2s evaluate and
  measure use. Their scores are query-centred, so the tolerance is taken from the truth's raw score; for an
  unscored truth, from the mean it stands at;
- `panelread.roster_rr`, `e2s.kread`, gate_profile, stage_diagnostic, p5, loss_budget, set_forward,
  analog_forward, `aligned.holdout`, `_sigreg_probe_eval`, and the e2s and v4 training monitors.

Not converted: `inverse.train.rank_true`, a midrank training monitor on the device. Ad hoc counters outside these
readers, and scripts under `data/tmp`, still compare exactly.

Pruning before counting changes to match:
- `rank.contenders` and the metric-key rows in `rank.stage2_shortlist` used to keep rows scored at least as high as
  the truth. They now also keep rows tied with it within the tolerance.
- `rank.above_shortlist` and `novelty.mixture_scores` used to shift the head rows up by a lift of
  2 x max|score| + 1, which multiplied their tie tolerance by the lift. The head now keeps its own scores and the
  other rows go below it by the lift, so the order is unchanged. Stage-2 tables already written keep the old
  encoding: a read of one applies the tolerance at the lifted scale.

W1 same-formula RR@25, 2,215 queries, per score at tolerance 0 and 1e-5 (`data/tmp/omni2_20261120/tol/`:
`tol_move` for the counts and means, `tol_who` for the moved queries, `tol_precision` for the precision pairs; each
as .py, .json and .log):
- 1 to 15 queries move per score. The largest single-query move is .25: fwd_ll on qid 1007, a truth at RR 1 that
  ties one rival within the tolerance and goes to .75.
- No W1 aggregate moves by more than 1.1e-4. omni-kin2 goes from .42816 to .42819, kin2 from .38648 to .38637,
  and fwd_readout from .46031 to .46027.
- On the w1-fix rows (53 queries), the largest aggregate move is 2.3e-4 (kin2ch).
- **So the rule changes single queries, not aggregates.** Every move here is far inside the .003 to .005 band this
  record already treats as inconclusive for one run. Paired intervals were not recomputed.
- Precision accounts for little of it: the queries where omni-kin2 fp16 and fp32 disagree fall from 40 to 34, and
  bf16 against fp32 from 232 to 225. Most precision differences are real score shifts larger than 1e-5.

**Where there is no evidence, only the prior and stage 2 separate candidates.** Five of the seven queries
omni-kin2 moves have every spectrum at 2 to 7 peaks, against a W1 median of 76. In three of the seven, omni's scores
over the truth formula's roughly 500 rows take only 2 or 3 distinct values. Candidates that explain the same few peaks
score alike, so omni cannot rank isomers on spectra this sparse. At serve, their order comes from the prior and
stage 2.

