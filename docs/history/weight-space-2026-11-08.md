# Weight-space reading of the CASMI stack, 2026-11-08

Read the trained models' weights as programs (after rikiyat's "weight-space programming"): what each computes, what
the training objective pays for, and where that diverges from MRR@25 on the leaderboard (LB). The focus is analytical:
interventions are cheap, frozen-weight probes or one-recipe refits, not recipe search. Nothing tracked was edited and
nothing was submitted.

Labels: **[obs]** direct reading of weights/scores; **[interp]** interpretation; **[test]** prediction written down
before the probe and then run. Effects are paired-bootstrap 90% CIs. Many arms were run (forward 28, inverse see
below), so borderline effects are flagged as such.

Targets: inverse `runs/inverse/v3_mined8x/best.pt` (A3) and `runs/inverse/v3_frag/best.pt` (W1, public 0.484);
forward `runs/forward/v2/best.pt`; readouts `data/models/readout_fwd_v2_g.pt`,
`data/tmp/w2_p1_20261022/models/readout_fwd_v2_mined8x_g.pt`; Stage-2 PoE `data/tmp/poe_release_20261107/{full,
route_free}/poe_artifact.json` (full = `poe_v2`, served as A3 + P6 full PoE, public 0.408).

Outputs: `data/tmp/weight_space_20261108/{poe,forward,inverse}/` (each has `findings.md`, `predictions.md`, JSON,
figures). Scripts: `scripts/weight_space/`. Report with figures: `reports/weight-space-2026-11-08.html`.

## 1. Synthesis: what the objectives pay for that MRR@25 does not

1. **Stage 2 learns a class prior through a global DB intercept** [obs + test]. The training query weights `wh`
   give C3 (truth in no DB) 0.39 of mass versus 0.19 in the LB calibration. In C3 lists the truth is never a DB entry
   while ~48% of rivals are. The cheapest C3 lever is therefore a large negative in_pubchem (-3.36) together with
   positive guided/route terms. Refitting with LB-mix weights (pre-registered P1): in_pubchem -1.81, the contrast
   in_pubchem - guided -1.20 -> -0.47, guided_routes slope -34%; LB-mix OOF +0.013 [+0.003, +0.024], headline -0.014.
   On e180/C2 (weight 0 in both objectives, but C2 is upweighted by the LB mix, so this is not independent): 0.762 ->
   0.841, and top-1 guided-only products fall from 20.1% to 6.5%. Visible test placeholders are e180-like, and served P6
   put guided-only new products at top-1 in 122/400 (none true; other session's `lb_diag_20261108`). [interp]
   This is the strongest weight-level mechanism consistent with the 0.484 (W1) -> 0.408 (A3 + P6 PoE) drop. It is not
   isolated: the two submissions also differ in inverse checkpoint (A3 retrieval-only npx MRR 0.442 vs W1 0.468,
   although A3's sum is higher) and candidate generation. The public LB sample (~130 molecules, SE ~0.04) puts the
   gap at about 2 SE. The inverse domain defect (item 7) is shared by W1 and A3, so it cannot explain the gap.
   Same-code controls rule out code drift: current code reproduces served poe_v2 and `lbmix` exactly (OOF
   |diff| 0; mlq 18644/18645).
2. **Route features read simulation regeneration density** [obs]. Truths have a median of 3-7 summed routes versus 1
   for rivals in every class. Guided routes count how many top stage-1 candidates' one-edit neighbourhoods converge on
   a structure. In the simulation the truths sit inside dense DB families. Stylised exact reading: a redox
   guided-only product with 4 routes at sim 1.0 gets +3.3 nats over a plain DB candidate (median top1-top2 gap 1.26).
   [test] Routes are worth about +0.02 LB-mix OOF overall, yet route-free scores about 0.02 higher on e180/C2 under
   both weightings. [interp] The route gain is real in the simulation but density-optimistic.
3. **The list-softmax surrogate is pulled by hopeless lists** [obs]. 35.6% of weighted as-is NLL comes from the 8.8%
   of weight whose truth ranks > 25, which is worth zero MRR@25 either way. C3 carries 43% of NLL on 31% of weight.
   Caveats: share of loss is not share of gradient, and the NP-cleared copies are excluded. The other session's
   bounded smooth-rank objectives (ABLATIONS, "MRR-respecting PoE objectives") gave up C3 and lost to softmax, so
   "replace the surrogate" is not supported; the class mix (item 1) is the lever that tested positive.
4. **The NP-clearing augmentation leaks a truth marker** [interp]. Clearing nulls the truth's coconut/lotus,
   np_likeness and organisms, sets generated to False and sets n_routes to 0. In cleared lists, "null DB fields / not
   generated / no routes" therefore marks the truth. The np_likeness (-1.08/SD for NP-DB rows), organisms, generated
   and seed intercepts are confounded by this and are not pure priors.
5. **Mass error is scaled away** [obs]. abs_ppm is standardised by SD 136 ppm, set by 449 rows (0.03%) above
   10 ppm, so in the 0-10 ppm window its learned function moves < 0.05 nats. The truth formula has the lowest |ppm|
   in 37.6% of 2,010 multi-formula queries.
6. **The forward likelihood is a formula model; isomer discrimination comes from the readout** [obs]. Mean density
   gain over noise is 4.77 nats/spectrum, versus a between-candidate SD of 0.70. All of the readout's +0.050 is
   within-formula. The forward's library row for test spectra (row 1, enveda-np-examples, `data/test_set.py`
   PROXY_LIB) is exactly at random init, because lib_dropout is 0.0 and the forward has no unseen remap; the np dev
   split uses the same row. The readouts have no library parameters. The inverse models differ: lib_dropout 0.1, and
   test spectra map to a trained `unknown` row 11 (`spec.unseen_lib`). [test] Frozen forward, all spectra forced to
   another row: enveda-180 -0.022 [-0.040, -0.004] (np -0.021, n.s.); unknown -0.041; row 1 for pub spectra -0.026.
   No available row beats row 1 on np, so recovering the cost needs a retrain.
7. **Library dropout without domain dropout turns the domain into a library identity** [obs + test]. Every training
   timstof spectrum is enveda-180 (822,361; enveda-np-examples spectra are all held out or excluded), and the
   inverse's lib_dropout drops only the library, so "timstof + unknown library", which is exactly the test
   conditioning, was trained on enveda-180 alone. The objective is indifferent to whether the identity lives in the
   library or the domain row. Opposite consequences by model: replacing the timstof row helps the inverse on held-out
   enveda-np-examples (+0.06..0.08 within-formula, section 4) but hurts the forward (-0.02..-0.05 np MRR@25), whose
   density target makes the row instrument physics. Selection hides it: enveda-180 is 36% of inverse val at 0.92 MRR.

## 2. Stage-2 PoE (details: `poe/findings.md`)

- Program [obs]: additive GAM with 17-knot piecewise-linear functions on standardised inputs and a 5-fold mean. It is
  near-linear on the data (weighted R2 0.73). `ana_s1.pct` is constant (dead input). Median within-query SD is
  3.36 nats.
- Family within-query SD (nats): inv_cross 2.64, forward 1.45, env 1.15, db_prior 1.08, inv_embed 1.01, route 0.96,
  analog 0.92, mass/formula 0.72, library 0.13. Top-1 flips when a family's variation is removed (sensitivity of the
  fitted program, no refit): inv_cross 41%, db_prior 40%, forward 35%, route 24%.
- Evidence reads form contrasts. Reads of one score (z / fgap / pct) cancel 51-73%. Within- versus between-formula
  slopes: fwd_readout +1.47 / -0.02 is the isomer channel. fwd_ll -0.31 / +1.04 picks the formula; given the
  readout, PoE subtracts part of fwd_ll's isomer component (a collinearity reading, not anti-information).
  inv_mean beats inv_max.
- Provenance intercepts (fold mean, nats): in_pubchem -3.36, in_library +2.94, in_coconut +1.12, guided -2.16,
  generated -1.29, move -2.09, attach -0.75, redox +0.68, guided_routes.log +1.2/SD.

## 3. Forward v2 and readouts (details: `forward/findings.md`)

- [test] Readouts g and mined8x_g are the same function: swap -0.001 [-0.004, +0.001], within-query Pearson
  0.9998. They do not explain the LB drop.
- [obs] Ranking signal lives in the cut description. Removing the cut block costs -0.194, cut count -0.091, formula
  block -0.058, pooled fragment atoms -0.019; the molecule state is ~0.
- [obs] When a decoy wins, 55% of its advantage is decoy-only peaks (49% under the other attribution order;
  selection-biased). There is no missing-ion term, so candidates with more fragment formulas gain (Spearman +0.10).
- [test] A lighter noise share hurts (-0.039). A heavier one is n.s.; best versus last_ema is n.s.
- [obs] Structure: embeddings moved 1-5% from init; the distance-bias table is 65% at init; head distance profiles
  are constant across layers; pair state ~2-D; FiLM saturated.
- [test, P18 falsified] Domain row swap on timstof (np) spectra, frozen weights, np macro MRR@25: qtof -0.027
  [-0.052, -0.006], hires_mean -0.019 (n.s.), zero -0.035, never-trained row -0.051 [-0.087, -0.018]; pub exactly 0.
  The forward uses the timstof row as transferable instrument physics (`forward_domain_probe.py`).
- [interp, untested] Likelihood improves while ranking stalls. Two explanations are equally consistent: a
  formula-level gradient, or overfitting (0.8-nat train-val gap, max logit 7 -> 19.7).

## 4. Inverse A3 / W1 (details: `inverse/findings.md`)

Metric: paired within-formula isomer RR (about 52 candidates per spectrum), 95% structure-bootstrap CI. Populations:
`val` (2,981 training-validation spectra) and `npx` (926 enveda-np-examples spectra of 210 held-out structures,
conditioned exactly as the hidden test: library `unknown`, domain timstof; verified against `data/test_set.py` and
`inverse/score.py`). Reproduction: val within 0.0007 of logged EMA; exact seed-0 init recovered, so W - W0 is known.
These are not LB MRR@25 numbers.

- [test] **timstof row swap** on npx, retrieval + cross sum, W1 / A3: qtof +0.077 [0.046, 0.107] / +0.069
  [0.035, 0.103]; zero row +0.065 / +0.054; never-trained random row +0.063 / +0.053. 34% of spectra improve, 17%
  get worse. Control: non-e180 val spectra relabelled timstof lose -0.039 / -0.026, relabelled random ~0. Domain
  code's direct share of the owner-vs-decoy margin: +0.79 on e180 val, -0.48 / -0.59 on npx. Costs on e180 val under
  own-library conditioning: -0.026 / -0.007 sum (-0.061 / -0.044 retrieval).
- [test, pre-registered P-lead-1, confirmed] e180 val spectra conditioned exactly as test (lib_unknown), timstof row
  replaced, sum (95% CI), W1 / A3: qtof -0.047 [-0.064, -0.030] / -0.022 [-0.036, -0.007]; mean hi-res -0.033 /
  -0.010; zero -0.020 [-0.033, -0.009] / -0.003 [-0.014, +0.007]. The swap trades e180 for np; zero is the
  cheapest way to drop the identity. Dropping the library (lib_unknown) itself costs e180 ~0: the domain row
  alone carries it. End to end through Stage 1/2: section 5.
- [test, post hoc] Within formula the cross head carries most of the isomer signal: retrieval + 4 x cross beats the
  plain sum (npx +0.016 / +0.025), but the weight was picked on the same data and Stage 2 already learns separate
  inv_embed / inv_cross weights.
- [obs] The fingerprint's global token carries about 40% of within-query retrieval variance (atom-pair block most
  important). Within-formula embedding spread is only 28% of global spread, so the embedding is mostly a formula
  separator. Peak-to-atom cross-attention is not fragment-local (0.8-1.0 x size share); fragment evidence enters
  through pooled fragment states.
- [obs] mined8x's top `cross.ann_in` direction is the signed mass-error column 69 (2.5 x frag). Its ranking effect is
  not established (+0.008 npx from one checkpoint among dozens of arms).
- [test, falsified] Rare fingerprint bits got larger updates (Adam), but zeroing them slightly hurts npx: not a
  memorisation shortcut.
- [obs] Precursor Fourier features matter 4x more on npx than on val (-0.07..-0.08 vs -0.02 iso). Precursor mass is
  constant within a query, so it acts as context for reading peaks.

## 5. Open items

- Running: inverse domain remap end to end (zero row; `domain_e2e/prereg.md`, scripts
  `scripts/weight_space/domain_e2e/`, mlq 18743-18754).
- Done: forward domain swap (`forward/domain_probe/results.json`; P18 falsified).
- Done: same-code controls (code snapshot `poe/refit/studies_poe_snapshot_f25e6bd1.py`) reproduce poe_v2 and lbmix.

## 6. Recommendations (prioritised)

Ordered by expected LB value per unit of cost, with evidence status. Items already acted on by the other session
are marked [done elsewhere].

1. **Stage 2 class prior.** Fit with LB-mix (+ e180) weights, not `wh` [done elsewhere: `--train-mix lb --e180`].
   The next step the weights point to: replace the global DB intercept with a per-query gate, P(truth in DB | query
   evidence), mixing a DB-conditional and a novel-conditional ranker. That makes the class prior an explicit,
   checkable quantity rather than something `wh` sets by accident. Untested.
2. **Inverse domain/library collinearity.** At the next inverse retrain, drop the domain jointly with the library
   (or drop domain independently at the same rate) so "timstof + unknown" sees non-e180 spectra. At inference, a
   frozen domain swap is a candidate only if the queued test-conditioned e180 check (mlq 18722/18723) shows the e180
   cost is small. Then it still needs an end-to-end Stage-2 rescore before any LB use. Do NOT swap the forward's
   domain row (it hurts, section 3/C4).
3. **Forward library dropout onto a learned `unknown` row** at the next forward retrain, mapping test spectra to it.
   Estimated value: the pub analogue of an untrained row costs -0.02..-0.03 MRR@25 (frozen probe); the np cost is
   not separable at inference (no alternative row beats row 1). Pair with domain dropout per item 2, but keep the
   domain available most of the time, since the forward needs instrument physics.
4. **Selection on test-like data.** Inverse val is 36% enveda-180 at 0.92 MRR, so an edit worth +0.07 on npx moves
   val by < 0.01. Add an npx-style held-out enveda-np-examples score to checkpoint selection, for both inverse and
   forward (the forward's val likelihood was not tested as a general selection criterion).
5. **Clearing augmentation must clear every provenance field symmetrically** [done elsewhere for curated flags;
   confirmed material]. Audit the remaining asymmetric fields (generated, n_routes, seed_*): a cleared truth should
   look like a real novel truth, which may have routes.
6. **Mass error in Stage 2** [done elsewhere: clipped `--dppm`]. The weights showed the 136 ppm SD scaling; truth is
   the lowest-|ppm| formula in 37.6% of multi-formula queries.
7. **Route features only with a density-matched validation** (truth routes about equal to rival routes), since in the
   simulation truth regeneration density (median 3-7 vs 1) is what routes read; route-free is better on e180/C2.
8. **Forward isomer signal.** The likelihood is mostly formula-level; the readout carries all of the isomer gain.
   An isomer-level forward training term (same-formula listwise, or coverage-normalised / missing-ion) is the
   architectural lever; the cut-description and cut-count paths, not pooled atoms, carry ranking signal.
9. Low priority, observation only: collinear z/fgap/pct reads cancel 51-73% (collapse to one within- and one
   formula-level read); forward distance-bias table 65% at init, saturated FiLM, ~2-D pair state; inverse condition
   codes are fixed-size random vectors that barely move (initialise small so they become learned).

## Reproduction notes

- The live `src/casmi/poe.py` (untracked) has drifted from the artifacts' bound hash. `poe_read.py` loads the bound
  copy `data/tmp/poe_release_20261107/runtime_tree/src/casmi/poe.py`.
- PoE readings use exact OOF contributions (parity with `lb_diag_20261108/oof_scores.parquet`, max |diff| 1.7e-6).
- GPU probes ran via mlq in BF16; forward fidelity is macro 0.2609 versus protocol 0.2605.
