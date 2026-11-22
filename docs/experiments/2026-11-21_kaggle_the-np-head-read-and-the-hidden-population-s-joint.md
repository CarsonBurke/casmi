---
date: 2026-11-21
line: kaggle
arm: the-np-head-read-and-the-hidden-population-s-joint
status: legacy
result: unknown
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
moved_from: ABLATIONS.md line 23668 at b2b89c7b
---
### 2026-11-21 · kaggle: the np_head read and the hidden population's joint posterior · CPU only

**`np_head` read (58645536, submitted 2026-11-21 02:00 UTC): .390.** Pre-registered: .40 [.32, .48] if the board is
NP/pub-like, ≤ .02 if Enveda-like, .25 at eval's mix. The board is NP/pub-like.
- F = N/T = .390/.510 = .765.
- **The pre-registered conversion e ≈ 1 − F/.79 = .03 was wrong.** .79 is eval's pooled F, which carries eval's
  absent share of the credit (about a quarter).
  - The NP-head share of the credit depends on truth status: .98 (pub) and .99 (np) for present truths, but .23 and
    .31 for absent ones. An absent truth's credit mostly comes from heads that are not NP rows.
  - The board's absent credit is A = .063 of T = .510, about 12%. So its non-e180 part has
    F ≈ (.447 × .98 + .063 × .25)/.510 ≈ .89.
  - Reaching .765 then needs an e180-like share e ≈ .14. This corrects the kaggle message sent to the lead after the
    read ("essentially no e180-like share").

**Joint posterior of (a, RR_a, RR_p) from T, A and N** (`scripts/kaggle/population_posterior.py --np-head 0.390`;
`data/tmp/kaggle_20261120/population/posterior.json`; 28 CPU-min, peak 2.5 GB).
- Model, as in the script's docstring:
  - The board is a mixture of eval's pools (pub, np, e180) with weights w ~ Dirichlet(1, 1, 1).
  - A board-wide absent share a ~ U(0, 1).
  - A zero stratum per truth status, z_a and z_p ~ U(0, 1), carries the board's deficit against eval.
  - The likelihood is Gaussian in the reads, with the cell-mixture covariance / 133 plus .002 run-to-run.
- Computation: importance sampling, pooled over 32 within-cell bootstrap resamples of eval × 150k draws. ESS is
  42-48k, and the spread of posterior medians across resamples is ≤ .015.
- Predicted reads: T .506-.508, A .064-.066, N .383. Observed: .510, .063, .390.

| | untied (z_a, z_p independent) | tied (z_a = z_p) |
|---|---|---|
| a | .273 [.122, .469] | .202 [.128, .302] |
| RR_a | .240 [.118, .448] | .319 [.273, .370] |
| RR_p | .615 [.483, .808] | .558 [.484, .632] |
| e (w_e180) | .140 [.078, .228] | .141 [.078, .228] |
| w_pub / w_np | .43 [.04, .83] / .43 [.05, .81] | .44 [.05, .83] / .41 [.04, .80] |
| z_a / z_p | .50 [.07, .76] / .27 [.04, .43] | .34 [.24, .43] |
| absent headroom a − A | ≈ .21 [.06, .41] | ≈ .14 [.07, .24] |
| log marginal | 2.70 | 2.55 |

Medians with 90% intervals. Eval's cell RR (absent / present): pub .420 / .778, np .547 / .892, e180 .468 / .884.

**What does not depend on the tying:**
- e ≈ .14 [.08, .23].
- The absent credit a·RR_a = .063 (it is the read).
- The present credit (1 − a)·RR_p ≈ .447.
- The present-truth deficit: RR_p is .56-.62 against eval's .78-.89 for present truths, 25-35% lower either way. The
  board's present truths rank worse than eval's, or a share of them is unreachable.
- The pub/np split is unidentified in both variants: its posterior is its prior.

**What does depend on the tying:**
- a, RR_a and RR_p separately, and how the deficit splits between absent and present truths.
- So does the absent headroom a − A: the absent mass the writer and slot_fill could still move into the top 25. It is
  about .14 of the board if absent truths are as much harder than eval's as present ones (tied). It is about .21,
  with an interval up to .41, if they may be harder still (untied).
- No read separates the two. Profiling the gap z_a − z_p:

| gap | a | RR_a | RR_p | log marginal |
|---|---|---|---|---|
| −.2 | .162 [.101, .250] | .399 [.351, .457] | .531 [.460, .601] | 2.59 |
| 0 | .201 [.128, .302] | .320 [.274, .370] | .558 [.484, .632] | 2.56 |
| +.2 | .258 [.170, .367] | .248 [.203, .296] | .600 [.525, .680] | 2.93 |
| +.4 | .332 [.235, .441] | .190 [.146, .240] | .668 [.590, .754] | 3.28 |
| +.5 | .373 [.276, .477] | .167 [.124, .214] | .712 [.636, .795] | 3.44 |

  - The marginal rises .9 nats from gap 0 to +.5, a factor of 2.4. That is weak, and partly prior volume: at a fixed
    gap, z_p is uniform on a narrower range.
  - The macro fork of the `rows_not_pubchem` entry is this ridge. a ≈ .15-.20 with degraded catalogue ranking sits
    at gap ≤ 0; a ≈ .38 with absent truths 2.5× harder than eval's sits at gap ≈ +.5. Both remain open.

**Sensitivities:**
- e follows eval's NP-head rate for present truths. With the pub and np cells' NP-head flags thinned to .85 of
  eval's, e = .04 [.00, .13]; raised to 1.15×, e = .17 [.10, .26]. a, RR_a and RR_p do not move.
- The .498 → .510 step S adds nothing: predicted .006 against .012 observed, within its SD. Every posterior moves by
  ≤ .02.

**For omni-full's regime readout and the guard-clean panels:**
- Use the untied posterior as the population prior, and the tied one as its sensitivity. Draws can be regenerated
  from the script (fixed seed).
- A panel claiming to represent the board must reproduce T .510, A .063 and N .390, each within the board SD of about
  .03.
- It must also carry present truths about 30% harder than eval's.

**The floor probe under this posterior** (lead's question; `floored` in `w1.py` PROBES, the .5% mask). Predicted read
per floored share phi (median and 90% predictive: posterior spread, board noise and run-to-run):

| mask | phi 0 | .1 | .25 | .5 | 1 |
|---|---|---|---|---|---|
| every scan's min ≥ .5% (built) | .097 [.028, .189] | .137 [.066, .226] | .197 [.124, .282] | .297 [.219, .378] | .494 [.403, .583] |
| every scan's min ≥ 1% | .064 [.013, .136] | .107 [.051, .179] | .172 [.109, .245] | .280 [.207, .356] | .494 [.403, .583] |
| every scan's min ≥ .1% | .193 [.084, .332] | .224 [.119, .353] | .269 [.170, .385] | .345 [.254, .443] | .494 [.403, .583] |

- The ".22 no-floor reading" is the .1% mask. Under the built .5% mask, the no-floor reading is about .10.
- Most of each interval's width is the open pub/np split: the natural pass rate is .44 in pub and .07 in np at .5%.
- So the probe reads phi jointly with that split. Below about .12 means phi ≲ .1; above about .30 means phi ≳ .4;
  between is ambiguous.
- 1% separates phi = 0 from .25 slightly better than .5% (.108 against .100 apart, at similar widths). That does not
  justify a new probes release.

**Caveats:**
- The model cannot represent hidden truths easier than eval's within a cell, or chemistry outside eval's three pools.
- The zero stratum stands in for every kind of deficit.
- N's mask is read with the fused head's flags, which differ from the issued head's on 4 of 2,749 queries.

