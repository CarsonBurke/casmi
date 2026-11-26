---
date: 2026-11-26
line: codex-c3-open
arm: w1-c3-oof-placement
status: completed
result: "H1-guarded family-OOF v4 multi-key placement scores .69035 strict and .65937 disjoint, +.02725 [+.02186,+.03336] over matched fixed slot 5. 130 exact issues, 0 top-25 evictions, H1 bitwise bypass."
topics: c3-absent-truth, writer, eval-protocol, architecture
---

## Prediction and read

Keep the signed 26796 blind proposal tape, the incumbent full 1,371,319-row W1 +2q parent and the frozen ABSENT request prefix. Measure all 2,736 strict W1 bags with expected ties and metric-key deduplication. Assign every acquisition family wholly to one of five outer folds before fitting. Use only label-free p_absent, formula posterior, and exact draw frequency/entropy. Add writer PMI and canonical writer score relative to the incumbent DB top score only where both use a signed, comparable teacher-forced score gauge. Decoded sequence scores establish the archived picker control.

Fit a regularized query-softmax candidate exact-key probability with a no-nomination state, using other folds. Estimate incumbent displacement by smoothing exact per-slot losses in observable-feature space over the same training folds. Select the held action with largest predicted net reciprocal rank, including skip and all ordered actions of up to three keys over DB slots 1, 2, 3, 5. Evaluate one-key and multi-key policies and fixed rank-five reranking. Freeze scores and actions before opening held truth. Use no held results to choose regularization, feature sets, risk price, or actions. Report expected-tie RR by class and candidate reach versus issuance, including exact C1/C2 losses and top-25 evictions. H1 uses the previously frozen acquisition guard and checks score parity on the signed H1 comparator. H1 transfer after allowing issuance remains unmeasured.

Prediction: learned placement improves strict W1 over .66338 by .003–.010, with multi-key improving reach, and with the higher-loss tail concentrated in C1/C2. Require W1 above .66338 and disjoint above .62095 for the calibrated policy to advance. We use the incumbent fixed rank-five and the pre-existing W1 beam calibration as controls, since their proposal and displacement mechanisms differ.

## Cost and split

CPU-only feature stage uses one pass over the prior full parent metric keys and one exact-key lookup per distinct valid drawing from the 23,721 blind spellings. Expect 10–50 CPU-s and .7–1.5 GiB anon, using four threads and a 2.5 GiB cap. Fit/scoring uses one model per fold, one compact exact geometry pass over the parent and one loss matrix over actions. Expect 20–90 CPU-s and 1–2 GiB anon, with four threads under a 3 GiB cap. No new GPU decoding is needed. Any exact teacher-forced feature read is a separately priced fixed-proposal score pass.

[Fixed issue baseline](2026-11-26_codex-c3-open_w1-issued-replay.md) · [Existing absence and displacement study](2026-11-25_bayes-posterior_w1-beam-calibration.md)


## Held family results

The strict denominator is 2,736, with 549 blind requests. The existing acquisition guard retains 468 of those requests. Every exact query key and every benchmark family stay in one inherited outer fold. Posterior fitting and displacement smoothing both exclude the scored fold. The fold separation is at the placement layer and uses frozen upstream score tapes. The legacy W1 OOF ranker has a different fold assignment and is not refit inside each placement fold. This is a family-held-out calibration on archival W1 rather than an untouched end-to-end development set.

The candidate posterior normalizes over novel metric keys and a no-generated-truth state. The neighbor loss model uses only query aggregates of the admitted observables. The full policy solves expected generated RR minus expected incumbent RR loss over skip and all ordered one- to three-key combinations of DB slots 1, 2, 3 and 5. A slot means the next intact incumbent tie boundary. Multiple insertions can advance a new candidate's ordinal relative to that boundary. Use class labels for evaluation slices and family IDs for the outer splits.

| Policy | Strict W1 | Disjoint | True issues | Top-25 evictions |
| --- | ---: | ---: | ---: | ---: |
| Legacy full +2q | .65619 | .61066 | 0 | 0 |
| Fixed blind slot 5, all requests | .66338 | .62095 | 100 | 0 |
| Fixed blind slot 5, acquisition guard | .66310 | .62049 | 96 | 0 |
| Guarded learned key at slot 5 | .66376 | .62142 | 105 | 0 |
| Guarded one key, all allowed observables | .68748 | .65525 | 105 | 0 |
| Guarded multi-key, posterior and draw observables | .68745 | .65508 | 126 | 0 |
| Guarded multi-key, all allowed observables | **.69035** | **.65937** | **130** | **0** |
| Guarded multi-key, all allowed observables and 1.5× risk | .68809 | .65626 | 130 | 0 |
| Multi-key, all allowed observables, no acquisition guard | .69169 | .66153 | 135 | 1 |

The full guarded model improves strict over its matched fixed-slot control by +.02725009 [+.02185900,+.03335678] and disjoint by +.03888385 [+.03050133,+.04770370], family-paired percentile intervals conditional on the frozen policies. It scores .76788 on NP nonmembers versus .76531 for matched fixed placement. The policy issues 1,088 distinct keys across 409 strict bags. Among its 130 true issues, 79 finish at rank 1, 25 at rank 2, 13 at rank 3 and 13 at ranks 4–6. C1 has one rank slip and score .80911, −.00011544 relative to matched fixed placement. C2 has four rescues and 13 slips with score .84600, −.00089219 [−.00375531,+.00227182] relative to matched fixed placement. C3 issues 126 true keys, has nine slips and reaches .47843, +.06647095 relative to matched fixed placement. The one-key and 1.5× risk versions are prespecified contrasts. Higher risk pricing reduces total slips from 23 to 19 at .00227 strict MRR cost.

Transfer is the limiting uncertainty. Enveda-180 accounts for 123/130 exact issues and +.07248 MRR within its panel. PubChem gains +.00122 and the NP panel +.00101 versus matched fixed placement. Of the five outer folds, the two Enveda-heavy folds gain +.03625 and +.04169. The other three change −.00011, +.00286 and −.00078. The C3 writer supports much stronger placement on this W1 source mix than the hard natural-product tests support elsewhere.

## H1 and compute audit

The previously specified fallback admits a bag only with measured collision energy or an acquisition roster entirely within supported QTOF/timsTOF domains. The signed H1 replay checks 1,997 Orbitrap scans with zero finite collision energies. It rejects all 154 H1 bags, including 29 numerical IDs shared with W1 records. The full 76,600 scores and K128 19,703 scores stay bitwise unchanged, with .52723730 full MRR and .50157873 K128. This verifies rejection/fallback. No generated H1 calibration exists. Join runtime artifacts by scan-bound provenance before applying query ids.

CPU 26837 produced 19,322 exact novel-key representatives with frequency and formula features in 126.85 CPU-s and .795 GiB anon. GPU 26843 used zero decode and 12.25 wall-s of fixed-proposal scoring to get native teacher-forced PMI and a same-gauge canonical score gap to the legacy top-ranked DB drawing. 19,141 candidates had both fields, and the 549 finite incumbent reference scores were bit-identical to the archived v4 scores. Unsupported canonical representatives carry explicit missing features. CPU 26845 evaluated both feature sets in 5.43 CPU-s and .659 GiB anon. The direct materialized replay 26846 reissued all guarded one-key, multi-key and risk plans and reproduced strict, disjoint and class MRR, gains, losses and evictions exactly under the metric evaluator. It used 2.16 CPU-s and .679 GiB anon.

[OOF observations and actions](../../data/tmp/c3_open_20261126/oof_final/report.json) · [Independent full-slate parity](../../data/tmp/c3_open_20261126/oof_verify/verify.json) · [H1 safety](../../data/tmp/c3_open_20261126/oof_h1/guard.json) · [Teacher-forced receipt](../../data/tmp/c3_open_20261126/oof_q/read/scores.json)
