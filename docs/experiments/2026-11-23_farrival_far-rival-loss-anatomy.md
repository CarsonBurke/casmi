---
date: 2026-11-23
line: farrival
arm: far-rival-loss-anatomy
status: completed
result: "dev np (Enveda NP examples): far (< .6, same-formula) rivals take .62 [.46,.77] of W1 outranked loss because they are 409 per shortlist against 19 near and W1 outranks them at the same per-rival rate (.017 far, .016 near), not because readers fail on them; T1 .95 is the offset-free inter readout (serving row_A .81); of np far loss prior-led .32 [.21,.44], combiner reads spectra against the raw readers .21 [.13,.30], readers favour the rival with <=3-cut fragments explained equally .38 [.23,.51], truth explains better .03; measured rivals outrank 4-14x more than unmeasured; c2 and W1 far errors are near-disjoint (both wrong .002 of far pairs; fusion-adjudication bound np +.059 within formula); H1 agrees on the fragment null and a ~.3 prior-led share (.27 [.22,.32]) but its prior is NP-likeness and origin, not popularity"
topics: ranker-gbdt, catalogue-prior, c3-absent-truth, forward-model, np-chemistry, eval-protocol
scratch: data/tmp/farrival_20261123/
---

## 2026-11-23: far-rival-loss-anatomy (farrival)

**Question (lead).** Readers separate dissimilar same-formula structures on held-out measured pairs (T1, writer
inter .93 pub / .95 np, `2026-11-20_legacy_rethink-frame-...`), yet W1 loses half its outranking loss to
same-formula rivals under .6 Tanimoto (`2026-11-10_legacy_w1-loss-budget-by-cause`). Which mechanism puts the far
rival above the truth on np queries, and what share of the far-rival loss does each explanation carry?

**Prior records (`records find`).**
- `2026-11-10_legacy_w1-loss-budget-by-cause`: outranked .336, same formula .323; winner Tanimoto < .4 .164,
  .4-.6 .065 (so < .6 is .229, 71% of the same-formula loss, not half). Pooled np+pub at HEADLINE_POOLS .5/.5;
  pub C2 .134 and np C3 .097 are the largest ranking cells.
- `2026-11-20_legacy_rethink-frame-...` T1: .93/.95 is **inter** (AA + BB > AB + BA), offset-free by design; the
  serving readout row_A (AA > AB) is .80 pub / .81 np raw; np is 41 pairs on 31 formulas; B are measured molecules.
- `2026-11-21_ranker_why-lightgbm-wins-by-feature-family-the-evidence` (e-m1, not W1): catalogue Shapley is
  negative on C3 (np -.082), its removal lifts np/C3 +.097.
- `2026-11-19_legacy_issued-list-ranking-budget-and-reader`: truth-provenance oracle +.144, NP C3 +.407 within cell.
- `2026-11-22_omni-scale_np-far-scaffold-misses-...`: <= 3-cut fragments explain truth and omni's top rival
  equally on W1 np (median +.000, identifiable-unused .02).
- `2026-11-11_legacy_what-a-spectrum-determines-...`: fwd_explained truth/rivals np .734/.703.

**Method.**
- W1 stage 2 rebuilt exactly as `scripts/e180fix/w1_feature_parity.py` does (boosters
  `data/models/ranker_v3frag_g_s2`, stage-1 folds, the five score tables); parity of OOF against
  `ranked_v3frag_g_s2.parquet` is checked before any read.
- Both truth worlds (member .78, cleared non-NP .22) as the headline mixes them; query weights `query_weights`.
- Per query-world: rivals strictly above the truth (ties half), Morgan r2/2048 Tanimoto to the truth; a query's
  deficit 1 - RR is credited to the rivals above it in equal shares (symmetric credit), and separately to the top
  winner (the 11-10 convention).
- Components: TreeSHAP (`pred_contrib`) of the held-out booster for the truth and every far rival above it, summed by
  family: catalogue/prior, generation, inverse, forward, analogs, library, formula/context. Margin = rival - truth.
  A rival is "spectral-led" when the spectral families' margin is positive, "prior-led" when it is not and the total
  is. Raw reader margins beside it: within-query z of inverse joint_mean, fwd_ll, fwd_readout, and c2's
  q_cond - q_prior (PMI) where `c2tables/v1/eval` scored both.
- (v): ions of <= 3 cuts (the npmiss step-1 scorer, top 50 peaks, sqrt weights) explained share, truth minus rival.
- (i): far-rival outrank rate for measured rivals (in_library) against unmeasured ones at matched Tanimoto band.
- Intervals: 90% bootstrap over truth-formula clusters within (pool, class) cells.

**Predictions (before any read).**
1. np far-rival (< .6, same formula) loss is 45-60% of np outranked loss; most of it in np C3.
2. Of np far-rival loss, prior-led 40% [25, 55]; on np C3 prior-led above 60%; in the cleared world above 70%.
3. Fragment test: truth minus rival explained share median within +-.02; identifiable-unused (>= +.10) at most 10%.
4. Measured (in_library) far rivals outrank the truth at most half as often as unmeasured ones.
5. Per-rival far outrank rate in W1 np .01-.04; far rivals per np shortlist median 150-350.
6. c2 PMI prefers the truth over the lead far rival on at least 65% of np far-rival loss.

**Cost.** CPU only, 0 GPU-s. Estimate .05 CPU-h, peak anon 4 GB (the full stage-1 table, 41.5M rows with the prior
columns, is the floor of the parity path: about 1.5 GB; the shortlist features in blocks add < .5 GB).

### Amendment before any read: H1 side by side (coordinator, from genrank's dev-vs-board finding)

Dev (eval) never-listed is .038 and dev boardw RR .731 against the board's .510; H1 (CASMI 2022, 154 present
targets) scores .370 against .811 internal on the same pipeline, so H1 reproduces the deficit. The same read runs on
H1's frozen ledgers: `components/h1_ranked.parquet` (stage2 = W1, fused = served), stage-1 rows for SMILES and raw
fields, Astra's path attributions (`h1_features/edges.parquet`, rival - truth by family, forward only bounded because
H1's raw forward values were discarded), and H1's own spectra for the fragment test. Unweighted over 154 queries.
genrank's class split (`data/tmp/never_20261123/`) is read, not redone.

Predictions: 7. H1 far-rival (< .6, same formula) share of W1 stage-2 outranked loss 45% [30, 60]. 8. H1 prior-led
share of far loss (spectral point margin <= 0) exceeds dev np's by at least 15 points (Astra's H1 record: NP-likeness
and catalogue paths favour rivals on H1, truths historically). 9. Fragment test on H1 as on dev: median within +-.02.

## 2026-11-23: results

**Runs.** `data/tmp/farrival_20261123/`: `build.py` (mlq 24456: 290 CPU-s, anon peak 5.17 GB against a 4 GB
prediction; the overshoot is the full 41.5M-row stage-1 table with the prior columns plus the shortlist frame
holding SMILES, a defect of this script, not a floor), `read.py` (mlq 24535: 1.34 GB), `analyse.py`, `partition.py`,
`h1.py` (mlq 24461: 0.68 GB), `h1_analyse.py`. Outputs: `summary.json`, `partition.json`, `rates.csv`,
`h1_summary.json`, `rivals.parquet`, `h1_rivals.parquet`, `lead_frag.parquet`, `h1_lead_frag.parquet`.
- Parity: the rebuilt OOF equals `ranked_v3frag_g_s2` up to a constant shift (-13.6234; the stored table's offset)
  on 1,371,057 of 1,371,319 shortlist rows. The rest (262 rows) are in one query. Orders, and with them every margin,
  are W1's.
- Dev np is one library (enveda-np-examples, Enveda's instrument): 248 queries with a listed truth. Weights are
  `query_weights`; worlds are mixed .78/.22. Intervals are 90% over truth-formula clusters within (pool, class).
- Credit: each query's deficit 1 - RR is split equally among the rivals above its truth (ties half).

**The contradiction, quantitatively.**
1. The premise mixes populations and metrics.
   - The 11-10 "half" is pooled np+pub. In its own numbers, < .6 is .229 of .323, which is 71%.
   - T1's .93/.95 is `inter` (AA + BB > AB + BA), which cancels structure and spectrum offsets. What serving
     needs is `row_A`: .80 pub / .81 np. Unweighted clean np pairs are 29 at < .5 (writer .90, fwd_ll .86) and 9 at
     .5-.7 (.56/.56).
2. Multiplicity, not weak far reading.
   - Per np shortlist (median): 409 same-formula far rivals, 19 near.
   - W1's per-rival outrank rate on np is flat by similarity: far .0169, near .0160. Pub far is .0185; e180 far is
     .0043.
   - So W1 does not exploit what T1 shows, that far pairs are easier. Far rivals take the loss in proportion to
     their number, less query concentration: np far share of outranked loss .62 [.46, .77], pub .71 [.66, .76],
     e180 .39 [.33, .46].
   - Errors concentrate in queries: the median np query has no far rival above its truth.
3. Explanation (i), as stated, is wrong in sign. Measured far rivals (`in_library`) outrank the np truth 4-14x more
   often than unmeasured ones: < .3 .072 vs .017; .3-.5 .194 vs .013. But measured rivals carry only .13
   [.08, .22] of np far loss. T1's pairs (B measured) are therefore not easier for that reason; the reader there is
   c2, not W1.

**What puts the far rival above (dev np, exclusive shares of far loss; TreeSHAP family margins, rival - truth).**

| mechanism | np | np C3 (.59 of np weight) | np C2 | pub | e180 |
|---|---|---|---|---|---|
| A prior-led: spectral families favour the truth, catalogue/generation lift the rival (iii) | .32 [.21, .44] | .34 [.23, .47] | .04 [.01, .10] | .18 [.15, .21] | .31 [.23, .39] |
| B combiner: spectral SHAP favours the rival while the raw z-sum (joint_mean + fwd_ll + fwd_readout) favours the truth (iv) | .21 [.13, .30] | .21 [.12, .31] | .36 [.14, .56] | .16 [.14, .20] | .39 [.31, .47] |
| C readers favour the rival; <= 3-cut fragments explain both within .10 (v, weak form) | .38 [.23, .51] | .36 [.19, .49] | .23 [.09, .44] | .39 [.30, .48] | .28 [.22, .35] |
| D readers favour the rival though the truth's fragments explain .10+ more (reader error on identifiable evidence) | .03 [.00, .07] | .03 [.00, .07] | .10 [.00, .22] | .02 [.01, .04] | .00 |
| E readers favour the rival; rival explains more, or no usable spectrum | .06 [.03, .12] | .06 [.02, .12] | .28 [.05, .53] | .26 [.15, .35] | .02 [.01, .04] |

- Loss-weighted mean margins on np far rivals: catalogue +.47, forward +.22, inverse +.20, library +.04, analogs +.03,
  generation -.16; total +.81.
  - The catalogue is the single largest term on np. On pub it favours the truth (-.25) and forward carries +.64.
  - On e180, analogs (+.50) carry it.
- The rivals: .56 of np far loss is to generated rivals, and the truth itself is listed in the library on .04.
  "Far rivals are DB entries" is half true at most.
- (v) in its strong form ("the spectrum cannot separate them") is not supported. Fragment-formula sets do not
  separate them (C + D + E: median truth - rival ~0, as in 11-22). But measured spectra do: the 11-11 replicate
  oracle gives .001-.002 confusion under .3. So the separating evidence is in intensities, which the readers predict
  badly for these rivals.
- c2 PMI prefers the truth over W1's far rival on .66 [.56, .77] of np far loss (coverage .88). This is selection,
  not superiority: PMI alone ranks within formula at np .08.
  - The informative read is independence. Per far pair on np: W1 wrong .0174, c2 q_cond wrong .0150, both .0020
    (c2 is wrong on 11% of W1's errors).
  - Served fusion (weight2) is wrong on .0057.
  - An adjudication bound (a far rival stays above only when W1, c2 and the fusion are all wrong) lifts unweighted
    within-formula np .762 -> .821 and pub .700 -> .753.
- (ii) domain: within dev, np and pub per-rival rates are equal and e180 (the same instrument) is 4x lower. On
  Enveda's instrument the excess follows NP chemistry and class, not acquisition. No share is attributable to
  acquisition on dev np.

**H1 beside dev (one more out-of-distribution read; 105 ledger queries, unweighted).**
- Rivals and orders: W1 `stage2` and the served `fused` from Astra's `components/h1_ranked.parquet`.
- Families: Astra's path attributions (`h1_features/edges.parquet`). Forward has no point value there, only bounds,
  so the residual (+.40 mean) is counted as spectral.
- Far share of outranked loss: .64 [.57, .71] stage2, .62 [.55, .69] fused.
- Prior-led share of far loss: .27 [.22, .32] (.44 [.38, .51] if the residual is excluded). No pair is prior-led
  with certainty under the bounds.
- Fragment test on lead far rivals (n = 33): median -.005, truth explains more 3%.
- Mean margins: residual/forward +.40, analogs +.15, NP-likeness (`chemical_prior`) +.15, candidate origin +.14,
  catalogue counts -.13.
  - Popularity favours the truth on H1, while on dev np it is the rival's largest lift. Only 6% of H1 truths are
    COCONUT/LOTUS members.
- genrank's H1 class split (`data/tmp/never_20261123/h1/h1.json`) is not redone here: loss at ranks 2-25 .55, beyond
  25 .36, stage-1 cut .09.
- Holds on both: the readers lift far rivals whose fragment sets explain the spectrum as well as the truth's do, and
  about .3 of far loss is non-spectral lift. What differs: dev's lift is catalogue popularity and membership, H1's is
  NP-likeness and origin. Hidden np (Enveda instrument, NP) is closer to dev.

**Predictions.**
1. Partly: .62, above the 45-60% predicted.
2. The np prior-led share held (.32). C3 above 60% was wrong (.34). The cleared world was not read separately.
3. Held.
4. Wrong in sign.
5. The per-rival rate held (.017). The far count was wrong: 409, above 150-350.
6. Held at .66, but it is a selection effect (see above).
7. Wrong: .64, above 30-60%.
8. Wrong: H1's prior-led share is .27, not 15 points above dev.
9. Held.

**Mechanisms proposed (not run).**
1. Disagreement-adjudicated fusion of W1 and c2 on far pairs (attacks B + C, .59 of np far loss).
   - Within each issued formula group, a pairwise logistic gate decides the order of each candidate pair whose W1
     and c2 orders disagree. Inputs: both margins, the pair's Tanimoto (pair fingerprints from the Morgan cache for
     the top 25), fwd_ll and analog margins.
   - It is fitted by formula-fold CV on `c2tables/v1/eval` plus `rows.parquet`: minutes of CPU.
   - Falsifier (before fitting): held-out np within-formula RR below weight2 + .010, or a fitted gate that leans
     less on c2 as Tanimoto falls, or a pub C2 loss of more than .005. Any of these kills it.
   - Prediction: offline np within-formula +.018 [+.005, +.030], about 30% of the .059 bound. Board +.003
     [.000, +.007] after the .22 transfer.
   - H1 caveat: c2 adds about nothing there, so a gate trusting c2 may not transfer outside Enveda's instrument.
2. Spectral veto on the non-spectral margin (attacks A, .32 np, and the ~.3 that holds on H1).
   - For a pair whose spectral-family SHAP margin opposes its catalogue + generation margin by more than tau, the
     latter is capped at kappa.
   - It needs TreeSHAP family sums for the full top 25 (`build.py` extended: minutes).
   - Falsifier: no held-out (tau, kappa) reaches +.010 judge with no np/pub C2 point loss above .005. Or its sign on
     H1's edges (point attributions) is negative.
   - Prediction: offline +.004 [-.004, +.012] headline, board +.001 [-.001, +.003].
   - It differs from the failed provenance readers (11-19) in estimating no provenance. Its ceiling is below e-m1's
     class oracle (+.0125 boardw).
