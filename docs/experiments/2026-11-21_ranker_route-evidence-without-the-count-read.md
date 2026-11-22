---
date: 2026-11-21
line: ranker
arm: route-evidence-without-the-count-read
status: legacy
result: unknown
parent: 2026-11-21: crosshead, a peak x atom cross readout over omni's explanations (agent crosshead; brief: the lead's crosshead brief, archscout REPORT.md §3 rank 3; design `docs/crosshead-design-2026-11-21.md`; code `src/casmi/omni/crosshead.py`; runs `runs/omni/crosshead/`; scratch `data/tmp/crosshead_20261121/`)
moved_from: ABLATIONS.md line 31169 at b2b89c7b
---
### 2026-11-21 · ranker: route evidence without the count (nocount) · read

`read_nocount.json` (g-m1, g-m1-noguide, g-m1-nocount at 800 trees; CUDA twins of the e- arms), and
`diag/guide_novelty.py` for each of g-m1 and g-m1-nocount against g-m1-noguide. +2q unless marked.

| | noguide − g-m1 | nocount − g-m1 |
|---|---|---|
| np/C3 | −.053 [−.099, −.006] | −.057 [−.107, −.010] |
| pub/C3 | −.042 [−.060, −.024] | −.036 [−.054, −.018] |
| pub/C1 | −.018 | −.003 |
| np/C1 (n=40) | +.025 | −.044 [−.090, −.012] |
| np·member | +.010 | −.011 [−.027, +.002] |
| e180/C2 (guard) | +.004 | −.001 [−.008, +.006] |
| boardw | +.002 [−.012, +.019] | −.007 [−.018, +.004] |

The guided gain over noguide, with and without the counts:

| stratum (n) | g-m1 | nocount |
|---|---|---|
| pub series-absent (109) | +.036 [+.007, +.066] | +.002 [−.022, +.027] |
| pub nn < .4 (26) | +.039 [+.003, +.091] | +.010 [−.001, +.028] |
| pub series-absent, 4+ routes (17) | +.181 [+.097, +.276] | +.014 [−.079, +.098] |
| pub series-absent, 1 route (18) | −.035 | −.042 [−.104, −.008] |
| pub series-present, 4+ routes (172) | +.116 [+.080, +.146] | +.017 [−.007, +.040] |
| pub series-present, 1 route (70) | −.024 | −.006 |
| np series-present, 4+ routes (62) | +.101 [+.053, +.156] | +.009 |

Against the predictions:
- Most of them fail.
  - nocount keeps about 15% of the C3 gain on pub (.006 of .042) and none on np.
  - It keeps a tenth of the 4+ gain (+.014 against +.181 on series-absent, +.017 against +.116 on series-present). I
    predicted +.05 to +.09.
  - The 1-route cost on series-absent does not go away (−.042, against a bar of ≥ −.01).
  - Members are not within ±.01: np/C1 is −.044, on n = 40.
- e180 holds.

Reading:
- **The route count is the signal.** guided_sim and the other per-product guided columns carry about nothing without
  it.
  - A product that several independent seed edits converge on sits where the query's top candidates' analog spaces
    overlap: a consensus.
  - How similar the best route's seed is to the query's top candidates says much less. A likely reason, not checked
    here: the seeds were already chosen by that similarity, so it may be high for every guided product and not
    separate them.
- **The 1-route cost belongs to the guided columns, not the count.** It is present without the count, so it comes
  from guided being set at all. A single route is a weak, noisy hint the trees partly trust.
- **The per-route score the lead asked about is not worth building.** The best route already carries it, and route
  multiplicity, not route quality, is what separates. If anything were worth adding it would be how many distinct
  seeds and edit kinds converge on a product (diversity of routes), and that is a count again.
- **Decision (lead's rule):** e-m1, with the counts, goes to omni-full. nocount keeps none of the 4+ gain, and it is
  worse on series-absent (+.002 against +.036) and nn < .4 (+.010 against +.039).

**covnull: built, and a separation check made before the arms read (no change to the predictions).**
- Coverage is defined on 99.1% of rows (pub 98.4%, every np and e180 truth).
- Truth means: cov_k3 .753, cov_null .392, cov_excess .360, 317 formulas. Rival means: .601, .378, .223 and 326
  formulas.
- The truth's percentile among its own formula's rivals (`diag/covnull_sep.py`, ties half):

| | cov_k3 | cov_excess | fwd_explained | omni_total | fewer formulas |
|---|---|---|---|---|---|
| np/C2 | .615 | .720 | .768 | .918 | .665 |
| np/C3 | .542 | .643 | .661 | .933 | .664 |
| pub/C2 | .622 | .690 | .737 | .895 | .597 |
| pub/C3 | .608 | .697 | .744 | .912 | .604 |

- The null lifts raw coverage by 7–10 points, which is npchem's finding at shortlist scale.
- fwd_explained already separates better than the corrected coverage, though, and omni_total far better. The forward
  model's normalisation over its items already discounts much of the basis size.
- The truth having fewer formulas than its rivals separates about as well as raw coverage. No native column carries
  it, and it is cov_null's main content within a formula.
- So any gain likely comes from that formula count, or from discounting fwd_explained by it, not from the excess.
  This leans toward the low end of the registered +.000 to +.015.

