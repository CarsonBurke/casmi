---
date: 2026-12-11
line: v35
arm: retrieved-reader
status: completed
result: "1,505 partial TRAIN lists, RR25 .40963 vs source .08502, Δ+.32461 [.30301,.34759]. Missing Brier Δ−.00112 [−.00285,+.00060]. Only 2.63% of generated rivals retained. Allowing omitted rivals can reverse the gain."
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

### 2026-12-11 · Locked reader and candidate policy

37515 release candidate SHA-256 8d54836bb6ee8ed8e1a46ae83ca2d35ae42d00d48f1c6b84eefaca769a18e6df. The builder reports all 1,505 lists incomplete, with 465,648 of 578,444 catalogue entries and 3,997 of 152,076 generated entries retained. Fit only if independent eligibility checks close. Lock [reader](../../scripts/v35/retrieved_reader.py) SHA-256 52ed2e4a and [runner](../../scripts/v35/retrieved_reader_run.py) 8428717d before exposure. The catalogue-only slice is the full issued list on questions with catalogue entries and zero admitted generated alternatives. Do not remove candidates for any fit or treatment. 37521 passed twelve support-bound fixtures in .34s pytest at .01 GB sampled anonymous. Final integration fixtures reuse the original budget, floor .6 CPU-s and .2 GiB for imports, expect 1–5 CPU-s, .6 GiB RSS under 2G and 2 CPUs with 24s cap. No real rows in these checks.

### 2026-12-11 · Eligibility release

37527 passed 66 reader, gradient, split, grade and support tests in .67s pytest. The independent review verified receipt 8d54836b and producer 72950675, with actual owner plus formula linked to the historical TRAIN component. Cleared for the restricted internal comparison only. Fit a new reader from zero with directional embargo and no inherited calibration. The missing status and bounds refer exclusively to this release.

### 2026-12-11 · Cross-fitted results on the restricted training lists

37530 ran `python -m scripts.v35.retrieved_reader_run` with one BLAS thread, 2 CPUs and 4G via cpujob. [Report](../../data/tmp/v35_retrieved_reader_20261211/report.json) SHA-256 521dedece45d72780b8c546d460793437cc7da16b1c095e6e457aa0d45ab7f0e, 109,414 bytes. Five sets of coefficients in original feature units, code and prediction digests and aggregates only. 0.926 process CPU-s, .507 GiB RSS, .339 GiB sampled anonymous. CPU was below the forecast because the fit uses four columns, a compact difference matrix per objective and vectorized gradients. The measured cost supersedes the estimated minimum for this size.

All 1,505 owners had partial support. 469,645 of 730,520 entries retained, 80.50% of catalogue and 2.63% of generated. 1,314 answers recovered, 188 original literal misses, three further projected losses. No empty lists. Across 1,061 components, largest nine owners, five folds held 301 owners each. The directional embargo removed 34, 45, 33, 36 and 40 training owners respectively, leaving 1,170, 1,159, 1,171, 1,168 and 1,164. The table uses expected RR@25, zeros on misses and all-owner likelihoods except conditional NLL on the 1,314 recovered keys.

| Reader | RR25 | Top one | Top 25 | Joint NLL | Conditional NLL | Missing NLL | Missing Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | .01218 | .00323 | .07873 | 5.36194 | 5.70414 | .38172 | .11108 |
| Source | .08502 | .05588 | .18001 | 5.13366 | 5.44884 | .37634 | .10933 |
| Retrieval | .40568 | .27708 | .76146 | 2.97167 | 2.97438 | .37478 | .10915 |
| Full | .40963 | .28372 | .76279 | 2.96272 | 2.96660 | .37262 | .10821 |
| Tie full within sources | .08094 | .05268 | .17393 | 5.11713 | 5.43416 | .37262 | .10821 |

Full minus source RR +.32461 [.30301,.34759], joint NLL −2.17094 [−2.28811,−2.05772]. Retrieval minus source RR +.32065 [.29966,.34283]. Full minus retrieval +.00395 [.00056,.00756] and full minus tied within +.32869 [.30771,.35136]. These are pointwise 95% paired intervals from 4,096 component draws conditional on fixed predictions. Adding retrieval to source moved missing Brier by −.00112 [−.00285,+.00060], missing NLL by −.00372 [−.01176,+.00490]. Full predicted .12755 mean missing vs .12691 observed, ten-bin calibration error .00510. Predictions averaged .15092 on the 188 literal misses and .15005 on three losses. No clear advantage for the failure predictor over width plus source.

| Slice | Owners | Recovered | Source | Retrieval | Full | Tied within |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Only catalogue entries | 388 | 308 | .01293 | .36556 | .36556 | .01293 |
| Both sources | 1,117 | 1,006 | .11007 | .41961 | .42494 | .10457 |
| Recovered catalogue | 1,137 | 1,137 | .00986 | .45001 | .46195 | .01076 |
| Recovered generated | 177 | 177 | .65961 | .55865 | .51561 | .61915 |
| Generated with another generated rival | 136 | 136 | .55699 | .54528 | .51049 | .53374 |

The first two rows partition the roster. The remaining rows condition on recovery. No generated-only lists. The source-only control puts generated entries first in every fold, with coefficient +2.89 to +3.12. That supplies 41 automatic wins on owners whose sole retained generated structure is correct. With the measurements, the same coefficient becomes −.68 to −.41 and the retrieval coefficient is +2.64 to +2.68. Compared with retrieval alone, catalogue hits add .00902 to all-owner RR and generated hits cost .00506. Compared with preserving the full source masses and tying the keys, catalogue hits add .34086 and generated hits cost .01218. Tying can alter which source ranks first. For this reason these are ordering effects at fixed source probability mass. They do not establish individual pair preferences or causal source trust.

For recovered answers with at least one same-source rival, zero rates match the mean within-owner rival rates. Both retrieval and ppm are never zero. Isotope is zero on 15.57% catalogue and 11.03% generated in both roles. This excludes one simple default-value explanation. A large score effect can still come from differential censoring or historical retrieval selection.

[Support bounds](../../scripts/v35/retrieved_support.py) for full minus source include zero even if every omitted row is a negative and the ordering of retained comparisons stays fixed [−.08502,+.40963]. Restoring literal hits gives [−.08702,+.41162], allowing unresolved answers [−.21193,+.53654]. Letting scores reorder the partial lists on restoration gives the uninformative canonical range [−1,1]. The fits establish a training signal on catalogue rankings within the restricted support. They do not measure complete-list accuracy, native reach or transfer.
