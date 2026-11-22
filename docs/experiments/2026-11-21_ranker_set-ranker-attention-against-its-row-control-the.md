---
date: 2026-11-21
line: ranker
arm: set-ranker-attention-against-its-row-control-the
status: legacy
result: unknown
parent: 2026-11-21: crosshead, a peak x atom cross readout over omni's explanations (agent crosshead; brief: the lead's crosshead brief, archscout REPORT.md §3 rank 3; design `docs/crosshead-design-2026-11-21.md`; code `src/casmi/omni/crosshead.py`; runs `runs/omni/crosshead/`; scratch `data/tmp/crosshead_20261121/`)
moved_from: ABLATIONS.md line 31011 at b2b89c7b
---
### 2026-11-21 · ranker: set ranker attention against its row control; the guided gain on novel truths; route evidence without the count · reads, pre-registration

**n-m1@40 minus n-row@40 (+2q):**

| | Δ | 95% CI |
|---|---|---|
| boardw | −.024 | [−.042, −.009] |
| np·member | −.031 | [−.057, −.007] |
| np/C1 | −.067 | |
| np/C3 | −.017 | [−.064, +.028] |
| pub/C3 | −.002 | |
| e180 | ±.003 | |

- Prediction 2 (C3 ≥ +.01) fails.
- Both arms memorise their training lists (n-row's train RR is also 1.000 at epoch 40). Attention adds capacity that memorises further, and no list context survives it.
- The loss against e-m1 splits in two: the row learner is −.024 on boardw (n-row .737 against e-m1 .761), and attention another −.024.
- n-aug and n-aug-row (queued) test whether drawing lists anew removes both parts.

**The guided gain on novel C3 truths (lead a; `diag/guide_novelty.py`).** Novelty comes from
writer_20261120/reach_v3/truths_novelty.parquet. Series-absent means `halfcore_train` is 0, the novel_z series rule
on c2's training molecules: pub 109 queries, np 13, e180 3. The nearest-training Tanimoto band is `train_nn`.

Guided gain (e-m1@800 minus e-m1-noguide@800) by stratum:

| stratum | n | not reached | 1 route | 2–3 routes | 4+ routes | raw | +2q |
|---|---|---|---|---|---|---|---|
| pub series-absent | 109 | .53 | .17 | .15 | .16 | +.061 [+.017, +.106] | +.025 [−.008, +.057] |
| pub series-present | 476 | .29 | .15 | .20 | .36 | +.058 [+.035, +.082] | +.040 [+.018, +.063] |
| np series-absent | 13 | | | | | −.011 | +.020 (wide) |
| np series-present | 84 | | | | | +.149 [+.094, +.210] | +.098 [+.057, +.142] |
| pub nn < .4 | 26 | .77 | | | | +.062 [+.004, +.141] | +.028 [+.000, +.082] |
| pub nn .4–.7 | 215 | | | | | +.051 | +.038 [+.016, +.061] |
| pub nn ≥ .7 | 344 | | | | | +.063 | +.037 [+.007, +.066] |

The route columns are each stratum's distribution of truth route counts. e180's gain is about 0 in every stratum (its truths are 67–82% not reached).

Within pub series-absent, by route count (+2q):

| routes | n | gain | 95% CI |
|---|---|---|---|
| not reached | 58 | −.015 | |
| 1 | 18 | −.007 | [−.015, −.001] |
| 2–3 | 16 | −.021 | |
| 4+ | 17 | +.241 | [+.123, +.380] |

The series-present pattern is the same: −.052 at 1 route, +.124 at 4+.

Reading:
- Novel truths are reached less often: half of pub's series-absent truths are not reached at all. But the route
  dependence is the same everywhere, and the 4+ gains are large enough that the net stays positive.
- On pub series-present +2q, guided breaks even when there are about .42 truths at 4+ routes per truth at 1 route.
  Series-absent dev has .94.
- The board's sign turns on that ratio for hidden C3 truths. Dev cannot measure that ratio, but series-absent dev is
  the nearest proxy, and there it is positive.

**Route evidence without the count (lead b; `e-m1-nocount` / g-m1-nocount, view `nocount`).**
- The view drops the route counts (guided_routes, n_routes) and keeps guided_sim, the best route's seed similarity
  to the query's top stage-1 candidates. That is the evidence one route carries.
- Predictions (+2q, against e-m1 and against noguide):
  - The pub/C3 1-route cost goes away (nocount minus noguide at 1 route ≥ −.01).
  - About half of the 4+ gain stays (+.05 to +.09 against noguide).
  - C3 overall between noguide and e-m1.
  - Members and e180 within ±.01 of e-m1.
- If nocount keeps the whole gain, the count was a proxy for guided_sim. If it keeps none, the count is the signal,
  and the evidence the lead asked for needs a per-route score: the mean or the top-k seed similarity over a
  product's routes, which guided.parquet does not record (it keeps the best-placed route only).

