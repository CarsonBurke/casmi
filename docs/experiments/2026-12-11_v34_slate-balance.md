---
date: 2026-12-11
line: v34
arm: slate-balance
status: completed
result: "845 corrected RR25 .40317 vs .42076 conditional, Δ−.01759 [−.02891,−.00502]. 90/3,499 old duel means reversed by full-slate projection. Shared intensity dominates drift."
topics: forward-model, training-recipe, shortlist, eval-protocol
code: scripts/v34/slate_balance.py
scratch: data/tmp/v34_slate_balance_20261211/
---

## 2026-12-11 · Transfer paired balance to coherent whole-slate scores

[36804](2026-12-11_v33_response-balance.md) increased near single accuracy .84004 → .87069 over raw, gaining .00575 [−.00772,+.01931] over the ordinary conditional correction, but increased near log loss over conditional .31279 → .37105. In 190 cross-channel challenges the balanced model still cost .02302 Direct RR25 across 845 development questions. The selected challenges have little recovery opportunity and strongly favor the incumbent. [The larger support](2026-12-11_v34_slate-inputs.md) admits a different question. Does reducing shared graph preference improve standalone ranking over all 34,615 Direct keys without receiving source, incumbent or challenger features?

### 2026-12-11 · Register before projection or calibration

Freeze the exact [balance coefficients](../../data/tmp/v34_balance_20261211/frozen.json) 665f1d4b. Predict on each scan against every available graph, including those outside the same formula. Use the [shared projection](2026-12-11_v34_slate-model.md) of frozen raw Forward and the 100 signed, train-scaled, clipped physical coordinates. Each coordinate potential equals its row sum including a zero diagonal divided by the number of candidates on this scan. Applying the balance linear coefficients then gives the zero-mean least-squares fit to all the original signed pair margins, exact on transitive margins and every two-way choice. Average potentials over available acquisitions. Keep global evidence when no peaks were selected. Mark a key missing only if it has no acquisition. Independently reconstruct the published ordinary conditional scores from the identical basis as a projection check. Physically coherent scores can still depend on opponents through nonlinear pair interactions.

For calibration fit one strictly positive inverse temperature on cross-fitted training margins using the original fourfold near weight and binary log loss. Refit the balance head four times, omitting one whole local component fold among 1–4 each time. Fit all RMS scales on the remaining folds. No fold zero, transfer scores, offer metadata, masked roles, answer, catalogue or candidate-source prior enters this fit. Preserve the deployed balance coefficients and the complete uncalibrated ranking. Report pre/post calibration fit loss and fold details as training diagnostics. Calibration pertains to the training pair distribution and does not imply calibrated multiclass probabilities on a new support.

Issue only the balance arm on this [845-owner projection](2026-12-11_v34_slate-judge.md). Compare RR25 to conditional primarily, raw and Direct secondarily, using the judge's paired family draws and .85/.15 mix. Retain unavailable slots per judge. Source breakdown or prior combination stays separate. Predict an inverse temperature above one with lower training calibration loss, a balanced-conditional difference within ±.01 and positive balance minus raw, both physical readers below Direct. This panel has already informed development. No panel fitting, protected inputs, release or leaderboard claims.

CPU only. Fixtures through cpujob 3G, two CPUs, 41s. Minimum ~.6 CPU-s/.15 GiB for imports, expect 2–7 CPU-s (.002 CPU-h) and .6 GiB RSS. Temperature via cpujob 3G, two CPUs, 42s with one BLAS thread. Minimum one read and reduction of ~1.2M peaks and four 100-term convex fits, ~1.4 CPU-s/.4 GiB, expect 2–8 CPU-s (.003 CPU-h) and .9 GiB RSS from 36804. Issue by multiplying shared projections once, no new ion reductions, cpujob 2G, two CPUs, 29s. Minimum ~.4 CPU-s/.2 GiB for imports, digest checks and one ~80 MB dense pass. Expect 1–5 CPU-s (.002 CPU-h), .55 GiB RSS. Record usage and exact binding hashes. Independent judgement budget held by the common judge.

### 2026-12-11 · Frozen temperature before issue

36883 passed seven fixtures on training-fold rejection, scale exclusion, signs and the exact weighted logistic optimum. 36885 consumed 1.96 CPU-s, .55 GiB peak RSS, .18 GB anonymous. [Temperature](../../data/tmp/v34_slate_balance_20261211/temperature.json) f20f6b31 multiplies the deployed logit by 2.6699726268240163. Four folds needed 77, 77, 75 and 78 iterations. Calibration-fit weighted loss .11322 → .09268, near .34962 → .28785 across 1,199 close training pairs. Although each underlying margin was out of fold, its label informed this common multiplier. The reduction measures calibration fit. It does not assess transfer. Source terms remain in separate experiments.

Issuer fixtures use the same 3G, two CPU, 41s budget, minimum ~1 CPU-s/.2 GiB, estimated 2–9 CPU-s/.8 GiB including the shared reducer import.

### 2026-12-11 · Before checking stability on old physical comparisons

36916 passed 12 fixtures including independent signed least squares with a cycle, multiple scans, reordered candidates, singleton, unsupported slots and independent gauge checks. [Projection](../../data/tmp/v34_slate_20261211/receipt.json) 7bf65f43 has 84,107 scan–graph instances on all 34,615 slots.

[The geometry read](2026-12-11_v34_calibration-geometry.md) found that conditional margins were nonadditive on 1,565 of 1,616 smaller archived scan graphs. Which evidence changes a margin when adding all surrounding rivals? No matching term-level drift result was found. Keep the exact 9,212 ordered X−Y nominations from 36804, with no label, source or incumbent metadata. Compare frozen raw, conditional and balance learned pair margins to differences of full-slate potentials on these same scans. Apply the old exact-zero convention on the 99 empty observations for both margins. This isolates slate context from changing the empty-scan rule. Compare 9,212 acquisitions and the original 3,499 mean margins independently, with numerical ties at 1e−10 and strict sign reversals. Use the updated temperature on both balance vectors. Predict no raw drift, reversals in 1–10% of the conditional and balance nominations.

Group the coordinates into global, fragment evidence, unique intensity, shared intensity and cosine. For each term group report its signed contribution to squared drift as its dot product with total drift divided by total squared drift. This splits a mixed product symmetrically. Negative shares indicate cancellation and the shares sum to one. Recover the original coordinate-level edges from the small transfer physics archive once because 36804 saved scalar votes alone. Check every reconstructed raw, conditional and balance margin against those signed votes. Expect unique or shared intensity to drive more drift than clipping global terms. Opponent dependence can improve or degrade order. This is an unlabeled diagnostic independent of judgment.

One more fixture batch under cpujob 3G, 2 CPUs, 41s for drift decomposition, synthetic empty votes and grouping, floor 1 CPU-s/.2 GiB and forecast 2–7 CPU-s/.7 GiB. Signed diagnostic under cpujob 2G, two CPUs, 29s. Floor one reduction of 355k old peaks, 9k contrasts and several coordinate products, ~.6 CPU-s/.23 GiB. Forecast 1–5 CPU-s (.002 CPU-h)/.65 GiB including maps. No extra physics prediction or full pair pass, no GPU.

### 2026-12-11 · Frozen issuer and drift calculation

36951 passed all 14 [fixtures](../../tests/test_v34_slate_balance.py), .66s pytest. [Calibration](../../scripts/v34/slate_balance_fit.py) code 04a75c4b, [issuer](../../scripts/v34/slate_balance.py) abb45478 and [drift analysis](../../scripts/v34/slate_balance_drift.py) 32091fa0. [Signed full physics](../../data/tmp/v34_slate_20261211/physics/receipt.json) 075fa050. Apply the training multiplier to both old and new balance logits only, after within-key mean on the new support. No Direct, source or formula flags enter prediction. Limit BLAS to one thread.

```bash
scripts/host/cpujob --mem 2G --threads 2 --time-limit 29s --name v34-balance-issue -- env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m scripts.v34.slate_balance --model-sha "$MODEL_SHA"
scripts/host/cpujob --mem 2G --threads 2 --time-limit 29s --name v34-balance-drift -- env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m scripts.v34.slate_balance_drift --scores-sha "$BALANCE_SHA"
```

### 2026-12-11 · Complete original support and margin drift

36974, .484 CPU-s/.313 GiB RSS, applied [model projection](../../data/tmp/v34_slate_20261211/model/receipt.json) 0f796d60 to all 34,615 keys, maximum ordinary conditional discrepancy 0. [Score receipt](../../data/tmp/v34_slate_balance_20261211/receipt.json) 9d3dd71c and [scores](../../data/tmp/v34_slate_balance_20261211/scores.npz) e2f95269. 36979, .742 CPU-s/.409 GiB RSS, matched every previous signed contrast before measuring [drift](../../data/tmp/v34_slate_balance_20261211/drift.json) 3fedf21e. Original development domain assignments are under audit. These are paired observations under that archived assignment only.

| Quantity | Raw | Conditional | Balance |
|---|---:|---:|---:|
| Changed margins out of 9,212 | 0 | 8,867 | 8,867 |
| Reversed margins out of 9,212 | 0 | 192 | 341 |
| Reversed duel means out of 3,499 | 0 | 72 | 90 |
| RMS duel change | <1e−15 | .385 | .367 |
| RMS original duel | .924 | 4.471 | 4.404 |
| Shared intensity share | — | .830 | 1.094 |
| Unique intensity share | — | −.170 | −.139 |
| Fragment evidence share | — | .253 | .040 |
| Cosine share | — | .087 | .004 |
| Global share | — | <1e−15 | <1e−15 |

All readers start with 302 tied observation votes and 33 tied duels. Both corrections end with 299 and 31. The historical 99 empty votes remained ties by construction for this comparison only. Opponent-dependent shared intensity terms drive most of the squared margin change among these nominated rivals. The negative contribution of unique terms partly cancels this effect. The operation can either recover or damage a correct answer. [Unary sensitivity](2026-12-11_v34_slate-unary.md) isolates the relevance of preserving additive evidence.

### 2026-12-11 · Report on original domains and registered correction

37006 [technical support](../../data/tmp/v34_slate_judge_20261211/physical.json) 520e3521. On 845 owners RR25 was .40565 for balance, .41583 conditional, .39379 raw and .78721 Direct. Balance minus conditional −.01018 [−.02219,+.00149], raw +.01186 [−.00174,+.02757], Direct −.38156 [−.40912,−.35260]. On strict support, retaining Direct where inadmissible, balance minus conditional +.00179 [−.00692,+.01082]. No standalone gain established over conditional. The earlier same-pair single advantage provides little information about selected multiway ranking here.

[Archived domain correction](2026-12-11_v34_slate-physics.md) restores 738 instrument assignments, leaving 1,315 scans unchanged. Reissue balance using the same frozen coefficients and temperature with the independently regenerated basis. Require exact conditional reproduction and unchanged unaffected slots. Register no new decision. Predict analogous ordering to original. One CPUjob 2G/two CPUs/29s, zero GPU. Minimum ~.4 CPU-s/.2 GiB for two basis products and checks. Expect 1–5 CPU-s (.002 CPU-h) and .55 GiB RSS. Joint synthetic tests with unary issuance under its budget. Keep the corrected tape in data/tmp/v34_slate_balance_20261211/domains/.

### 2026-12-11 · Instrument-corrected issue

37082 passed all 20 balance and unary checks including source-free changed-scan propagation. 37084, .60 CPU-s/.299 GiB RSS, [corrected projection](../../data/tmp/v34_slate_20261211/model_domains/receipt.json) bd417cfa to [balance receipt](../../data/tmp/v34_slate_balance_20261211/domains/receipt.json) 3e9191a6. Exactly reproduced the corrected conditional arm. On 14,279 keys covering at least one [affected measurement](2026-12-11_v33_response-domains.md), 14,197 changed by more than 1e−11. Mean absolute logit change .622 across all affected slots. All 20,336 other keys identical.

### 2026-12-11 · Instrument-corrected development comparison

37110 [external judge](../../data/tmp/v34_slate_judge_20261211/domains.json) a9fda4e9. All 845, technical support, measured domains. Balance .40317 RR25 versus raw .38512, conditional .42076, Direct .78721. Balance minus raw +.01806 [+.00358,+.03285], conditional −.01759 [−.02891,−.00502], Direct −.38404 [−.41168,−.35419]. Balance versus its original domain assignment −.00248 [−.00965,+.00559]. Simultaneous intervals over the full menu include zero for both physical contrasts, [−.01137,+.04748] and [−.04185,+.00666].

Restricting moves to strict slots, with Direct retained elsewhere, gives −.00667 [−.01564,+.00181] versus conditional. On 496 timsTOF owners balance minus conditional −.02231 [−.03722,−.00629] with comparable point differences for member and masked. On 96 timsTOF owners with fully strict slates −.00742 [−.03967,+.02551]. These subgroup differences are unweighted, unlike the .85/.15 exact score.

The calibration scalar reduced near single-acquisition loss .37105 → .30079 [on the local diagnostic](2026-12-11_v34_slate-unary.md), preserving the near point advantage on correct signs. This did not predict improved whole-slate ordering over ordinary conditional calibration. The treatment still uses a fixed two-answer distribution during fitting. Error source remains unresolved between extrapolation to competitive evidence, rival composition, measurement conditions and the preference loss itself. No standalone promotion.
