---
date: 2026-11-20
line: omni2
arm: omni-over-kin2-j-s-read-and-the-enveda-block-under-the
status: legacy
result: W1 same-formula RR@25 omni-kin2 .428 vs kin2 .386 (+.042 [+.031,+.053], 2,215 q); J inverse channel -.0005 [-.007,+.006] vs predicted +.015; Enveda block omni-inv +.020 [+.003,+.038] with J tied (inconclusive)
topics: omni, inverse, dev-panels
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 21685 at b2b89c7b
---
### 2026-11-20 · omni2: omni over kin2, J's read, and the Enveda block, under the series guard · GPU scores, CPU reads

Scope and regime for every number here: **series-guard-v2 scope** (above). All three arms are trained at 128 peaks,
warm from kin2's ema_16400, and run for one unit epoch (2,822 steps). Checkpoints are the scheduled final EMA, never
selected by a read: omni-kin2 and omni-inv-kin2 are `runs/omni/ladder/*/ema_2822.pt`, and kin2 is
`runs/e2s/ktrain/kin2/ema_16400.pt`. The library is read nowhere and the instrument class is kept. Each comparison
is a single run per arm. The CIs are 90% query bootstraps, paired on identical rows. They carry no run-to-run
variance.

**1. omni over kin2, W1 same-formula rows: +.042 [+.031, +.053].** 2,215 queries, 825,277 rows, of which 808,591
are scored. The metric is RR@25, unweighted, with expected ties. omni-kin2 is .428. kin2 is .386 (W1's own
`score` cell). On the same rows:
- omni-kin2 minus fwd_ll: +.030 [+.017, +.042].
- omni-kin2 minus fwd_readout: -.032 [-.045, -.020]. fwd_readout was fitted on W1's np/pub eval queries, out of
  fold by query only, so it is a leaky ceiling, not an incumbent.
- By stratum, omni-kin2 minus fwd_readout:
  - e180 C2/C3: +.001 [-.019, +.023];
  - np/pub C2/C3: -.039 [-.055, -.024].
- S1 sel, full read: +.028 over kin2 (SE .009, n 882).

Report: `data/e2s/omni/w1/report_kin2_omni-kin2_same_formula.json`. Regime: W1's frozen same-formula candidate
rows, not served rows.

**2. J, the inverse channel: -.0005 [-.007, +.006] on W1 against a registered +.015.** omni-inv-kin2 minus
omni-kin2 on the same W1 rows. The registered prediction ("omni and omni-inv on kin2", above) was +.015, range
-.005 to +.04. The point prediction missed, and the CI excludes it.

The J-zeroed read of the same omni-inv weights (`--without-inverse`, same graphs) minus omni-kin2 is +.001
[-.005, +.007]. J's own read-time contribution, omni-inv minus its own noJ read, is therefore -.002. The second
registered prediction, that this exceeds omni-inv minus omni because R co-adapts to J, missed as well: both are
zero.

On S1, omni-inv is .727 and omni-kin2 .718 (held-free: .741 and .732). Treat this as within single-run noise: two
numerically different resumes of omni-inv (eager and deferred) flipped 18 of 882 S1 top-1s and moved sel by .003.

Report: `data/e2s/omni/w1/report_omni-kin2_omni-inv-kin2_omni-inv-kin2-noJ_same_formula.json`. Verdict: J as
built does not earn its place. The lead closed J for the clean recipe on this read; "tried and lost" leaves the idea
open, not this form.

**3. Enveda block: omni-inv over omni-kin2 +.020 [+.003, +.038], with J tied.** The panel is the Enveda series,
the 128-query shortlist, read on the truth formula's rows (27,465 rows). RR is .818 for omni-inv-kin2 and .798 for
omni-kin2. On the full 500-row shortlist it is +.021 [+.004, +.039]. The leaky incumbents on the same rows
(stage1 .882, stage2 .967, F .921) are a ceiling, not a bar. Report:
`data/e2s/omni/enveda-s1/panelread_omni-kin2_kin2_omni-inv-kin2_omni-inv-kin2-noJ.json`.

*Why this is not a contradiction.* The omni-inv arm's J-zeroed read scores +.022 [+.006, +.041] over omni-kin2 on
the same rows. So the whole gain is in the weights the two arms share (trunk, E, R), not in J's read:

| Pair, per query (128) | Mean | Queries changed | Up / down | Top-1 gained / lost |
|---|---|---|---|---|
| omni-inv minus omni-kin2 | +.020 | 18 | 11 / 7 | 5 / 1 |
| omni-inv-noJ minus omni-kin2 | +.022 | 18 | 13 / 5 | 5 / 1 |
| omni-inv minus omni-inv-noJ (J's read) | -.002 | 4 | 1 / 3 | 0 / 0 |

The arm pair differs in more than J. omni-inv trained with J in its loss, so its trunk took a different path. The
+.020 sits in six queries: five gaining .5 of RR (five new top-1s) and one gaining .25. The other twelve changes net
to about zero. That is a net four top-1s out of 128. Two readings
remain:
- Training-path variance. This is the likelier one. Its size matches the measured resume noise (18 of 882 S1 top-1s
  flipped by a numerical difference alone), and the query bootstrap does not include it. The same arm pair ties on
  W1's 2,215 queries (-.0005).
- J as a training-time regulariser. Training with J would shape a trunk that transfers better to Enveda's timsTOF
  spectra, 71% of which are cut at 128 peaks, without J being useful at read time.

The served-roster panels separate the two. They hold 2,000 queries a population (`evaluate build --roster`), 15
times this block, with omni-inv scored beside omni-kin2 and kin2. A real regulariser effect should reappear there on
Enveda and not on W1. Until then the +.020 is labelled inconclusive. It does not reverse the lead's J-out decision,
which rests on J's read-time contribution being zero on both panels.

