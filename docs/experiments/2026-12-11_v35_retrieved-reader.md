---
date: 2026-12-11
line: v35
arm: retrieved-reader
status: planned
result: unknown
topics: retrieval-recall, shortcut-leakage, training-recipe, metric-key, eval-protocol
code: scripts/v35/retrieved_reader.py
scratch: data/tmp/v35_retrieved_reader_20261211/
---

## 2026-12-11: retrieved-reader (v35)

### 2026-12-11 · Before training

[Training slates](2026-12-11_v33_training-slates.md) counted 6,810 historical fold-1 owners before quarantine. [Owner quarantine](2026-12-11_posterior_owner-quarantine.md) found six unmasked answers despite original labels. [Outside mass](2026-12-11_v33_outside-mass.md) tested the event loss on fixtures, with no real fit. Can [a reader of retrieved alternatives](../ideas/retrieval-outside-choice.md) learn that failure event and distinguish recovered molecules using only the released search measurements? This is an internal discharge test on legacy training data. No separate validation roster, challenge, protected or public input. No deployment or leaderboard inference.

Require authenticated TRAIN-only inputs from retrieved_fit with the certified rival projection, canonical one-key alternatives and relative target −1 on misses. Record native absences and certification losses separately when available. Include every admitted owner, including empty slates with deterministic outside probability one. Five equal-protocol family folds via retrieved_split, closing family, identity, formula, alias, observed acquisition and verified component links supplied by custody. Whole training questions whose candidates touch a held alias or formula are purged per fold. Record that count, component and fit counts. Neither rival deletion within a fold nor insertion of answers is allowed. A component assignment for the reader cannot exclude pre-existing exposure in upstream retrieval.

For each nonempty question fit the sum of missing-event binary NLL and, for present answers, the exact recovered key's conditional softmax NLL over all its admitted rivals. Equal question weight. Fit independent linear logits for each term by L-BFGS, fixed ridge .001 on standardized slopes and a half-success/half-failure pseudocount at the missing intercept. Conditional scores use per-question centered asinh(score − maximum), with is_c3 centered without compression. Outside uses log(1 + width), generated fraction when allowed, mean and runner-up gap in the same compressed scale per permitted score. Normalize on training questions only. No feature selection by grade. Use only certified s_ret, ppm, isotope and analog columns. Exclude C1 and matched-peak inputs whose historical construction treated answers and decoys differently. Exclude all explicit priors, generator route, sample weight, owner and regime, preparation position, top-k indicators and raw FoldA.

Four fixed arms use the same split, rivals and loss. Uniform has intercept-only missing probability and tied candidates. Source reads is_c3 and width. Retrieval reads the released measurements and width. Full combines source and retrieval. Tie full within each source as an additional intervention preserving both source sums of exp(logit) and the outside logit per question. The independent retrieved_grade read uses expected reciprocal rank at 25 including zero misses, top-one, joint NLL, conditional NLL on recovered owners, outside NLL, calibration and Brier. Primary contrast full minus source. Also report retrieval minus source, full minus retrieval, and full minus tied within. Report paired component-bootstrap pointwise intervals on fixed predictions. These intervals exclude refitting, prior adaptive decisions and upstream bias. Predict full beats source by over .01 RR and reduces joint NLL, with positive full minus tied RR. Missing likelihood may largely follow width and generation support. No tuning or assessment on other rosters.

CPU only. At one million recovered rows, one authenticated pass, fold projections, batched matrix products for ~200 loss evaluations and paired component draws require an estimated 3–7 CPU-s and .3 GiB for imports plus active columns. Predict 10–55 CPU-s and .6–1.6 GiB RSS including the grade. One native math thread, up to 2 CPUs, 4G cap and 82s wall. Synthetic reader checks floor ~.5 CPU-s and .2 GiB for imports and tiny float64 arrays, expected 1–5 CPU-s, .55 GiB RSS, 2 CPUs and 2G cap, 24s. Combined reader allowance .035 CPU-h. Separate splitter fixtures floor .4 CPU-s and .13 GiB, expected .8–3 CPU-s and .25–.55 GiB, 2 CPUs, 2G, 19s. Independent gradient checks floor .7 CPU-s and .2 GiB, expected 1–5 CPU-s, .55 GiB, 1 CPU, 2G, 27s. No GPU.

### 2026-12-11 · Input restrictions before fit

The six earlier collisions were in the separate extra_2148 study and motivate caution only. The historical dual-mode analog donor filters used the answer fingerprint and identity, including its curated neighbours. Remove all analog columns. Require s_ret, log_p_ppm, log_p_iso and candidate is_c3. Ignore exact mass. Apply any further field exclusion only on a custody finding before fit. For internal folds, purge all views of a contacting training owner when a negative overlaps a held formula or alias. Other owners in that training family are unaffected by this directional embargo. Upstream selection, filtering and negative projection can encode the source even when no explicit regime indicator is available. Source-only and tied-within controls measure part of this risk. There is no Murcko or candidate skeleton claim.

37459 ran fourteen independent grading fixtures in .33s pytest under 1 CPU, 1.5G and 22s with .01 GB sampled anonymous on the brief process. Synthetic owners only.

### 2026-12-11 · Synthetic checks and support diagnostics before fit

37473 passed 25 [split fixtures](../../tests/test_v35_retrieved_split.py) in .543 CPU-s at .266 GiB RSS and .117 sampled anonymous. 37486 passed six [independent gradient and isolation fixtures](../../tests/test_v35_retrieved_gradient.py) in .37s pytest. 37492 passed seven [reader fixtures](../../tests/test_v35_retrieved_reader.py) in .33s pytest. Both brief jobs sampled .01 GB anonymous. The negative embargo and changing held labels did not move those held predictions. The independent oracle reproduced the objective and gradients including large tied logits.

[Retrieval custody](2026-12-11_v35_retrieved-fit.md) preliminary five-shard cache census found stored keys for 45,530/48,534 database alternatives and 442/12,604 generated. This strongly different retention threatens source attribution. Use the existing fixed predictions to report database-only, generation-only, mixed, recovered-source and at-least-two-within-source slices. Distinguish archived literal-key misses from answers lost under projection. Unresolved aliases mean a literal miss is an archival status only. [Earlier mass default audit](2026-12-11_posterior_rival-attention.md) motivates reporting zero frequency in each released score for hits versus owner-matched rivals of the same origin. No extra fit. The historical retrieval scores and mass terms were computed on candidate structures and measured scan/adduct inputs. The retained population still passed answer-conditioned donor selection.

Check reporting logic on fixtures before issuing. Floor one import and small arrays ~.6 CPU-s, .2 GiB. Expect 1–5 CPU-s, .55 GiB RSS, 2 CPUs, 2G cap, 23s. Include in the original .035 CPU-h. At the revised ~400k retained rows, expect 5–25 CPU-s, .45–1.2 GiB RSS for real training plus grading with ~2 CPU-s and .25 GiB working floor. Set 47s cap, 2 CPUs, 4G, 0 GPU. Save only aggregated report, fitted coefficients and array digests.

### 2026-12-11 · Support limits before fit

37499 passed nine reader and reporting fixtures in .52s pytest, .01 GB sampled anonymous. Bound omitted-rival effects independently with retrieved_support.bounds. Count known literal matches lost, remaining literal misses and unverified possible aliases. Report rank envelopes retaining the order of certified candidates versus allowing reranking on changed support. The audit traverses each issued score once more within the training budget, with no added fit or change to the primary contrast. Synthetic checks separately use 1 CPU and 1.5G with 22s cap, .4 CPU-s and .1 GiB floor, 1–4 CPU-s and .4 GiB RSS expected, no GPU. These statistical limits do not certify the upstream population.
