---
date: 2026-12-11
line: v34
arm: slate-response
status: completed
result: "Measured-instrument strict pool .772753 vs Direct .787209 on 845, Δ−.014456 [−.025268,−.005589], seven top-one saves and 19 harms. Unrestricted physical calibration gains .03565 over raw."
topics: neural-ranker, forward-model, shortlist, eval-protocol
code: scripts/v34/slate_response.py
scratch: data/tmp/v34_slate_20261211/combined/
---

## 2026-12-11 · Preserve formula mass while replacing the evidence about isomer order

[Pair overrides](2026-12-11_v33_response-transfer.md) damage too many correct favourites. [Hindsight limits](2026-12-11_v34_rank-limits.md) leave .00955 possible at most on those slots. The [atlas](2026-12-11_board_loss-atlas.md) attributes .13562 to same-formula decisions. Can we reallocate probability among all those candidates, including the lower-ranked ones, while protecting the inferred formula? Require [the complete offered support](2026-12-11_v34_slate-inputs.md), [pre-existing priors](2026-12-11_v34_slate-prior.md) and the [precommitted physical score](2026-12-11_v34_slate-model.md). No owner, query or source label in inference. The model sees only the partition and score vectors. All evaluations reuse exposed development owners.

Let D denote the higher-better panel Direct logit, P the signed conditional projection and S its shared-ion-only intervention. Within each supported owner and formula group issue L − logsumexp(L) + logsumexp(D). Preserve D exactly for singletons. Preserve missing slots through abstention. Grouping by an empty formula is prohibited by the projection's singleton policy. This conserves mass at the original Direct temperature. Relative moves between formulas remain possible through changes in concentration. Both readers use spectra, so the primary treatment uses the equally weighted geometric mean of conditional probabilities, L = (D+P)/2. In contrast independent uses D+P, conditional_only uses P, residual uses D+(P−S), by_origin uses the primary rule separately inside each catalogue/generated group. clear_pool and library_pool substitute fixed Direct with prior terms removed upstream or last-layer leave-library-out, each paired with its own comparator. The retained set still reflects the original prior. No fitted mixing coefficient and no reuse of the 845-owner answer files.

Primary [judge](2026-12-11_v34_slate-judge.md) contrast pool minus Direct, strict eligible support, expected RR at 25 on all 845. Display same-formula slot exchange, gross recoveries and damage, complete technical support and sensitivities. Predict −.02 to +.005 under strict eligibility. Expect smaller movements for origin-preserving and residual treatments and a larger loss from full replacement. A positive result would require prospective confirmation. No release or sealed cohort.

CPUjob, 2 CPUs 3G 43s for fixtures and issuer each. Minimum 34,615 positions, one grouped reduction per treatment, about .4 CPU-s and .16 GiB for imports, predict 1–6 CPU-s (.0017 CPU-h) and .45–.85 GiB RSS including NumPy, projection verification and tests. No GPU. Recheck malformed-owner/source flags in rank limits at the same time.

### 2026-12-11 · Instrument correction and independent checks

37007 passed eight fixtures. [37009](../../data/tmp/v34_slate_20261211/combined/receipt.json) consumed .515 CPU-s, .210 GiB peak RSS, 34,615 supported. The [historical instrument diagnostic](../../data/tmp/v34_slate_judge_20261211/combined.json) scored the primary −.01801 [−.02962,−.00860] vs Direct, simultaneous [−.03717,+.00115]. Seven top-one rescues and 23 spoiled. Physically unsupported claims are especially risky because the historical [zero-domain shim](2026-12-11_v33_response-domains.md) applied the target instrument to 738 other scans. The [independent contract](2026-12-11_v34_slate-contract.md) reproduced every order. Strict action eligibility still permits upstream influence from other candidates. Also report owners with all endpoints outside the measured exposure.

Repeat all nine frozen arms and the same independent grading on the [repaired instrument export](2026-12-11_v34_slate-physics.md) in combined_domains. No changes to pooling. Expect movement among non-timsTOF owners and exact stability for all target-instrument scans, with the same negative sign on the mixture. CPUjob 2 threads 2G 21s, minimum one rank pass and import ~.45 CPU-s and .15 GiB, predict .5–2 CPU-s (.0006 CPU-h) and .25–.4 GiB RSS. No GPU.

### 2026-12-11 · Measured instrument and attribution

37064 issued 9234b78e using .495 CPU-s and .215 GiB RSS. [37110](2026-12-11_v34_slate-judge.md) gave 29 wins and 43 losses, gross +.00766 against .02211 damage, simultaneous 776-contrast [−.034542,+.005631]. Same-formula restriction −.014468. On 247 completely eligible owners −.04217 unweighted. The 607 members lose .018436 and 238 masked gain .0081. Among 496 timsTOF owners −.006436 [−.016613,+.002254]. On all slots without strict eligibility physical conditional improves .385115→.420765 against raw [+ .020249,+.050018], simultaneous [.005327,.065973]. This establishes a physical improvement but cannot justify overriding the incumbent.

Strict pooling reduces same-formula within-source cost .08798→.08320 but increases opposing-source cost .04764→.06614. [37118 and 37166](2026-12-11_v34_slate-contract.md) reproduced both releases within 1.43e−14 and bounded the fixed-slate impact of partial-owner context by .003464. [37272](2026-12-11_v35_pooled-terms.md) traced 15 of the 19 lost first choices to catalogue answers displaced by generated alternatives. Conserving probability within each source restores 13 losses while preserving the seven rescues. The full-panel RR change remains −.002020. Keep the experiment as a negative deployment result.
