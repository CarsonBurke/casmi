---
date: 2026-12-11
line: v34
arm: domain-transfer
status: completed
result: "190 strict cross, 845 Direct development owners. Instrument repair changes 3/2/3 decisions and adds .00117/.00117/.00047 RR25 in raw, conditional, neural. Conditional still −.02327 [−.03867,−.01102] vs Direct."
topics: forward-model, eval-protocol, likelihood-q, shortlist
code: scripts/v34/domain_transfer.py
scratch: data/tmp/v34_domain_transfer_20261211/
---

## 2026-12-11 · Does the instrument correction rescue cross-channel decisions?

The [original transfer](2026-12-11_v33_response-transfer.md) and [physical transfer](2026-12-11_v33_physical-transfer.md) applied full V34, FoldA and its conditional calibration to identical Direct duels. On 190 strict cross pairs, lost mixed RR25 vs Direct exceeded .024 in each. [Instrument ancestry](2026-12-11_v33_response-domains.md) identifies a development-only shim error. All acquisition IDs were timsTOF. Of 9,212 votes, 1,857 should be qTOF or Orbitrap. Those votes include 31,736 selected ions. Previous source data, Direct rankings, learned models and the challenge assignment stay fixed.

Before corrected votes or grades, predict at least one strict cross-channel swap will change in each physical arm but absolute primary weighted movement will remain below .01 in all three. The 130-correct to 22-incorrect incumbent imbalance makes rescue unlikely. Estimate each change vs its frozen arm and vs Direct, on all 845 development owners with the previous .85/.15 family-weighted RR25 and 4,096 paired draws. Include recovered truths, harms and weighted RR components for both directions. Primary strict cross, secondary strict within and additional Forward formula exclusions. Include affected vs unchanged and source instrumentation. Report no public-score prediction. No fit, thresholds, model selection, held labels or submission.

Bind the original roster 0165946e and corrected instrument IDs directly to raw acquisition metadata. Check the exact unchanged votes and features. Restore the original 512-vote CUDA BF16 batches for the neural reader on changed votes, with its graph reversal and old-score control. Apply the frozen conditional package, preserving raw and calibrated global terms on empty selected fragments. Seal all votes before opening the judge, replay original signed baselines against their previous reports, and reject a change of eligibility, convention, or outcomes.

Budget under cpujob, 2 CPUs and 3G. Fixtures and detached judge each 3–11 CPU-s, .85 GiB RSS and 39s limit, 1.4 CPU-s/.4 GiB import and bootstrap floor. Signed issue through lead mlq, 2 CPUs, 3G host, 2 GiB CUDA and 34s limit. Estimated 3–8 CPU-s, 1.7 GiB RSS and 1–3 GPU-s including startup from 36752 at 2.29 CPU-s and 1.70 GiB RSS for six models. Minimum one 31,736-peak gather plus 4 fixed-size batches in each of three passes and authenticated input reads. Less than .15 GPU-s for the batches themselves. Keep unchanged slots by reference and project only the changing observations. The GPU reservation covers the fixed CUDA startup, one frozen reader and its activations. Measured 36752 peak allocation .75 GiB, estimated here .45 GiB, minimum .3 GiB.

### 2026-12-11 · Before CPU source proof

Check signed correction 38cf4d55 against raw metadata and old controls before requesting GPU. The same 3G, two CPU, 39s, 3–11 CPU-s estimate applies. Expected RSS 1.3 GiB including neural and physical mmap file checks. Minimum .65 GiB with eager imports and one changed axis. The producer's sign checks count 188 raw vote sign changes including ties. The unknown result remains Direct duel recoveries versus losses and calibrated/neural movement.

### 2026-12-11 · Changed instrument duels offer no recoveries

[Issuer](../../scripts/v34/domain_transfer_issue.py) 00079759 checked instrument names independently against DOMAIN_INDEX for every raw acquisition in 5dc3249f. Also checked precursor, collision-energy arrays, original zeros and actual IDs in [grid](../../data/tmp/v34_slate_20261211/physics_domains/receipt.json) 22df6343. On the 1,857 affected votes (856 qTOF and 1,001 Orbitrap), old controls reproduced on exactly those slots. The 7,355 remaining inputs and scores were unchanged bitwise. No corrections to the 3,499 duel definitions, Direct scores or supporting scans. 37100 source proof passed. 37116 [signed votes](../../data/tmp/v34_domain_transfer_20261211/signed.npz) 442ef49d, [receipt](../../data/tmp/v34_domain_transfer_20261211/receipt.json) e74ffffa and domain.npy 08343262, before reading the judge. Of 9,212 individual votes, sign reversals excluding ties were 156 raw, 177 conditional and 136 neural, or 188, 210 and 142 counting ties.

37130 [judge](../../scripts/v34/domain_transfer.py) reproduced both prior signed grades down to all counts, weighted changes and paired intervals. [Report](../../data/tmp/v34_domain_transfer_20261211/report.json) 6e06f806. Cross-channel compares same-formula catalogue and generated candidates that pass all strict exclusions. Each swap keeps the two previous rank positions. Ties retain Direct order. Every paired interval retains all 845 development owners and uses 4,096 draws by family.

| Strict cross, 190 pairs | Recover / 22 | Harm / 130 | AUC | Δ vs old [95%] | Δ vs Direct [95%] |
|---|---:|---:|---:|---:|---:|
| Raw FoldA | 16 | 36 | .81923 | +.00117 [0,.00406] | −.02533 [−.04110,−.01265] |
| Conditional | 15 | 35 | .84336 | +.00117 [0,.00398] | −.02327 [−.03867,−.01102] |
| Neural full | 18 | 38 | .83007 | +.00047 [−.00199,.00357] | −.02520 [−.03953,−.01335] |

Only 60 eligible cross duels use corrected inputs. They comprise 16 qTOF, 33 Orbitrap and 11 with both instruments. Among those 60, 38 put truth first, 22 contain neither truth and **zero** put truth second. The adjustment could only help by avoiding previous harms. Each arm avoids one harm, full incurs a different one, and two raw plus one conditional and one full change have no target in either slot. All 22 recoverable incumbents lie inside the 130 timsTOF comparisons. Even the timsTOF contributions are negative across the full weighted panel at −.01304, −.01258 and −.01213 respectively. A comparison of rescue rates by source on these data cannot identify instrument quality.

In the conditional arm, .00612 weighted RR recovered vs .02939 lost, broken down as −.02743 net contribution from members and +.00416 from masked owners. Full has 17 recoveries and three harms on masked owners, one recovery and 35 harms on members. Membership is hidden at serving. Total possible recovery was only .00955 with .10263 exposed. On 461 strict within-channel pairs raw, conditional and full lose .04021, .03508 and .03375. With 80 cross-channel duels after excluding all seen Forward formulas they lose .01744, .01623 and .01512. These figures test the fixed unconditional override. No evidence to deploy it or to derive a domain-specific policy.

37100 used 1.28 process CPU-s, .63 GiB RSS. 37116 used 2.45 CPU-s, 1.59 GiB RSS, .98 GiB anonymous and .177 GiB peak CUDA allocation. Actual allocation was smaller than estimated because only changed rows were projected. 37130 cost 1.47 CPU-s and .76 GiB RSS, .38 GiB anonymous. 37143 passed all 15 acquisition, ordering, empty-scan and attribution tests, .37 GB peak anonymous.

### 2026-12-11 · Reconcile corrected full-slate edges

[Original geometry](2026-12-11_v34_calibration-geometry.md) recovered old signed votes from 1,681,201 full-slate edges to 1.07e−14. Check the corrected [whole-slate model](2026-12-11_v34_slate-model.md) bd417cfa against the 9,212 independently signed votes by indexing ordered endpoints once. Require both raw and conditional agreement to 1e−10. Predict no sign changes outside exact ties. Use direct signed edges, since complete-graph projection is nonadditive. No judge or new fit. Also verify the grade above via --verify 6e06f806. Each job cpujob two CPUs 3G 39s, expected 1–4 CPU-s/.8 GiB and .75 CPU-s/.4 GiB import minimum, zero GPU. Same budget for updated synthetic parity fixtures.

### 2026-12-11 · Corrected whole-slate parity and read-only replay

37170 [edge check](../../scripts/v34/domain_transfer_edges.py) recovered every corrected vote by keyed graph endpoints and signed upper-triangle lookup from [model_domains](../../data/tmp/v34_slate_20261211/model_domains/receipt.json) bd417cfa. The largest discrepancies were 4.44e−16 for raw offsets and 1.07e−14 for direct conditional margins. All 9,212 signs agree in both arms including all 222 raw ties and 217 conditional ties. This checks the signed edge before complete-graph reduction. One indexed pass 0.77 CPU-s, .62 GiB RSS. 37172 passed all 16 fixtures, .40 GB peak anonymous. 37161 reproduced all grades exactly at 1.61 CPU-s, .74 GiB RSS. The read-only verification commands under the budgets above are

```sh
scripts/host/cpujob --mem 3G --threads 2 --time-limit 39s --name domain-transfer-replay -- \
  env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1 \
  .venv/bin/python -m scripts.v34.domain_transfer \
  --receipt e74ffffacfc61de3c07cc17403ef3fc29eba8b1f47eb25b4374cdd7e7294bff7 \
  --verify 6e06f8067b4d226bc7ef4b70257e11aeb3310d5ef4bbdedc08ae6927d3688a5e
scripts/host/cpujob --mem 3G --threads 2 --time-limit 39s --name domain-transfer-edge-check -- \
  env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1 \
  .venv/bin/python -m scripts.v34.domain_transfer_edges
```
