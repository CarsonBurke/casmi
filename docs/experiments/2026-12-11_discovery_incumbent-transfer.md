---
date: 2026-12-11
line: discovery
arm: incumbent-transfer
status: completed
topics: writer, decision-layer-2q, eval-protocol, metric-key
result: "845 dev, replacing only ranks of shared keys in global v32 + raw V5 gains .07597 masked [.0225,.1270], .00689 exact [−.0106,.0265]. Channel sequence accounts for .05858 masked."
scratch: data/tmp/discovery_20261211/
---

## 2026-12-11 · Identification versus channel choice

The [global OOF writer union](2026-12-11_discovery_writer-arbitration.md) gets .60626 masked vs v13 .68181 despite 225/238 answers reachable. [v32](2026-12-11_v32_c2-decomp-and-c3-arbitration.md) highlights the PUB precursor mismatch. [Pass 2](2026-12-04_v13_pass2-c3-calibration.md), the [native comparison](2026-12-05_specworld_native-zero-lgbm-arm.md) and the [stack audit](2026-12-05_audit_stack-knockout-s2-dissection.md) motivate testing a [separate channel decision](../ideas/incumbent-transfer.md) on these same offers.

Use scripts/discovery/incumbent_transfer.py. Freeze all existing artifacts. Verify canonical ordered v13 top 25 from scored rows and verify v32 and both v13 RR tapes. Primary recipient is the frozen global v32 + raw V5 union, with v32 alone as control and V5 as independent anchor. Keep raw-window and original v13 separate. The former only removes off-window PUB proposals and rescores existing rows. It retains legacy evidence and cannot add new raw proposals. No tuning, trainable model or confirmation use.

* Hold each recipient's full set and every unshared rank fixed. On shared canonical keys independently swap the sequence of v13 hypothesis versus member labels, the within-hypothesis order and the within-member order. Use v13's own written or nonmember rule for the shared partition and give the first issued alias precedence. Score all eight literal permutations at RR@25. Attribute the net effect by averaging each change over switch orders. Decompose the leftover into differences on shared answers, exclusively reachable answers and joint misses. Expect at least +.03 masked from swapping all three on the union and more from the channel sequence than within-hypothesis order.
* Independently change only channel log odds on the full modern offer set. Recover v13 odds from the two top-25 exponentiated score sums **before** canonical deduplication, requiring exact normalization where both exist. Keep modern within-channel relative scores. Separate retrieved v32 catalogue keys from generated or writer-exclusive keys. Compare original, equal mass and historical odds, abstaining when one channel is absent. Isolate the archived leading F0 log-likelihood difference by deleting that term and testing it alone. Expect the recovered odds to beat equal mass on exact and the F0 term to help on masked. This is a transfer diagnostic, conditional on v13 leaders.
* On shared hypotheses scored by all three, replace their relative order alone with forward F0, independent writer A′, proposal writer q, or q minus its formula prior. Compare to v13's relative order on identical slots. Also test F0 on all shared hypotheses for which it exists. Expect A′ to beat q on masked. Scores test sufficiency, with no assumption of independence from each other or modern upstream models.

Keep all 607 members and 238 masked owners for paired contrasts with 8,192 merged-family bootstrap draws, report .85/.15 exact and each side. Also remove previously flagged V5 exposure families at grading only. Archive tapes and upstream training are adapted and possibly non-nested. No leaderboard claim. Output aggregate data/tmp/discovery_20261211/incumbent_transfer.json only. CPU job 2 threads, 3 GiB, no GPU. Minimum one projected read of v13, v32 and seven slot lanes with one pass per shared key plus paired family sums, about 3 CPU-s and .6 GiB RSS including imports. Expect 8–25 CPU-s (<.007 CPU-h) and .8–1.6 GiB RSS. Synthetic tests <.002 CPU-h including imports.

### 2026-12-11 · Primary findings

[36179](../../data/tmp/discovery_20261211/incumbent_transfer.json) used 4.46 CPU-s, .860 GiB peak RSS, .63 GB anon. Six synthetic tests passed in 36177. Every issued v13 list, raw and original, matched to the ordered key and every historical RR matched. No v13 canonical aliases on these rows. Raw-window v13 .79792 members / .68181 masked / .78051 exact, original .82652 / .68181 / .80481. All intervals below are pointwise over 581 merged families conditional on the tapes. The artifact also records simultaneous exact intervals.

| Recipient and transfer | Members | Masked | Exact | Exact delta vs unchanged, 95% |
|---|---:|---:|---:|---:|
| v32 | .80948 | .54837 | .77032 | |
| Shared order, raw window | .81313 | .64234 | .78751 | +.01719 [−.0008,.0333] |
| Shared order, original | .81485 | .64234 | .78897 | +.01866 [.0008,.0350] |
| Odds, raw window | .81260 | .62095 | .78385 | +.01354 [.0029,.0243] |
| Odds, original | .81256 | .62095 | .78382 | +.01350 [.0029,.0243] |
| Global v32 + raw V5 | .81506 | .60626 | .78374 | |
| Shared order, raw window | .80976 | .68223 | .79063 | +.00689 [−.0106,.0265] |
| Shared order, original | .81161 | .68223 | .79220 | +.00847 [−.0096,.0287] |
| Odds, raw window | .80908 | .66927 | .78811 | +.00437 [−.0058,.0141] |
| Odds, original | .80952 | .66927 | .78848 | +.00475 [−.0052,.0144] |

Of 238 masked answers, 214 were reachable by both the union and v13, 11 by the union alone, 5 by v13 alone, 8 by neither. Switching all shared ranks gave +.07597 [.0225,.1270]. The remaining v13 minus intervention gap −.00043 combines different distractor slots on shared answers (+.00626), union-only (−.01429) and v13-only (+.00761). v32 alone shared only 190 answers with v13. For raw members the union reaches all 573 v13 answers plus 18 more. After removing the three flagged V5 families at grading only, the shared swap gave +.07087 masked and +.00646 exact.

For the union on masked queries, swapping only the sequence of hypothesis and member slots gained .04573 and only the within-hypothesis order .00454. Their interaction matters. Averaged over all switch orders the sequence contributes +.05858 [.0149,.1001], within hypotheses +.01739 [−.0105,.0463] and within members zero. The corresponding raw-window member effects were −.00086, −.00084 and −.00359. For v32 alone the masked split was +.07537, +.01860 and zero. The sequence includes confidence in leaders and is not itself a scalar channel probability.

A stricter test takes only the historical query-level log odds and leaves every relative score within each **modern** channel intact. Active for 578 members and all 238 masked under the raw window. On global, odds gained .06302 [.0287,.0948] masked but the equal-mass intervention already gained .05332 [.0246,.0817], costing .01296 members. Odds minus equal gave +.00739 [−.0011,.0148] exact. Deleting the F0 gap from the odds cost .00504 masked and .00075 exact. Historical odds lost .02125 on PUB vs global. The exposure exclusion left +.06018 masked, +.00357 exact.

On the same eligible positions, 228 masked queries have at least two scored hypotheses and 211 include the answer. Swapping v13's complete order there gained .00611 vs global. F0 alone lost .20280, A′ .08988, q .08421 and q minus prior .29691. A′ minus q −.00567 [−.0434,.0339] contradicts the direction predicted. F0 on the wider support gave the same grade. The evidence points first to probability between channels. The ordering tests concern each score alone and cannot establish whether those inputs are valuable in a learned joint comparison.

### 2026-12-11 · Native scalar registered after the primary read

No historical query input in this follow-up. The [blind cohort](2026-11-29_ideate-chem_blind-cohort-empirical-bayes.md) found channel mass sensitive to support. The original [writer arbiter](2026-12-11_discovery_writer-arbitration.md) found strong key agreement. Keep the global OOF union and every within-channel score, split canonical keys using retrieved DB precedence at the modern input. On every mixed query normalize its two top 25 heads individually. Equal mass is the control. For each search top-25 key take its v32 softmax probability times the reciprocal of its raw V5 rank, zero for no writer match. Sum separately by channel. Give each channel its own sum and half of all remaining mass. This tests whether concordance identifies which channel warrants higher probability without a new fit. Clamp to [1e−6, 1−1e−6] as in the historical issuer. Predicted positive exact vs equal and fewer member losses.

Hold the distribution of reciprocal ranks in each channel fixed and average those endorsements over random within-channel permutations as a control for which structures agree. Also report probabilities determined only by the writer's total reciprocal ranks in each channel and by search mass, diagnostic controls. All 845 owners including previously ineligible v13 queries, same 8,192 paired bootstrap and external grading exclusion. No fitting, tuning or adaptive thresholds. Test support by swapping alias precedence and check one-channel abstention. Scripts/discovery/incumbent_native.py, output data/tmp/discovery_20261211/incumbent_native.json. No GPU, 2 CPUs with 3 GiB. Minimum projected read plus one aggregate per canonical key and family, about 1.8 CPU-s and .55 GiB RSS including imports. Expect 3–6 CPU-s (<.002 CPU-h), .65–1 GiB RSS. Synthetic tests <.002 CPU-h.

### 2026-12-11 · Native scalar findings

[36207](../../data/tmp/discovery_20261211/incumbent_native.json) 1.91 CPU-s, .646 GiB peak RSS and .47 GB anon. Ten synthetic tests passed in 36205. All 845 modern slates mixed both channels. Of 429,665 offers, 55 keys had both retrieved and generated aliases. Reversing precedence cost .00001 exact. There were 2,099 writer matches in search top 25 across 641 queries.

| Modern channel probabilities | Members | Masked | Exact delta vs global, 95% |
|---|---:|---:|---:|
| Equal | .80142 | .65958 | −.00360 [−.01077,.00388] |
| Endorsement | .80389 | .65089 | −.00280 [−.00836,.00325] |
| Expected after permutation | .80009 | .66642 | −.00370 [−.01019,.00292] |
| Writer reciprocal mass | .44849 | .71827 | −.29478 [−.34181,−.25263] |
| Search softmax mass | .81107 | .57621 | −.00790 [−.01317,−.00343] |

Endorsement changed exact by +.00080 [−.00281,.00477] vs equal and +.00090 [−.00208,.00444] vs the permutation control. The predicted direction against equal was small and uncertain. It lost to global both overall and after exposure removal (−.00300). Agreement is already a global feature. For this added probability rule, preserving **which** structures agree supplied little. Taking the writer's mass literally causes 332 member losses for three wins. The availability of unlisted writer proposals tells us little on its own about whether the answer is among them.

### 2026-12-11 · Historical input attribution registered after the native test

The [CommonKey audit](2026-12-03_v12_board-gate-commonkey.md) warns that the leading hypothesis level can shift under within-hypothesis standardization. Test which channel ingredients matter on the modern global offer union. Decompose archived log odds into the original bias, incumbent release lead (slot-one flag and log rank advantage), F0 gap, member-side Stage 2 margin and E2E absence, and leading hypothesis level. Arm 1 permutes release only among members, so its highest member release is unchanged. Arm 2 uses the actual leading hypothesis's pre-refill release. Confirm the level residual matches the frozen SlotFill and F0 terms up to the allowed bounded physical adjustment of 3.5 × .0325511 × .444159 / 3 logit. Assess removal of each group from the historical odds.

Then approximate the scalar on the same W1 Stage A rows **without** the v13 member reranker or Stage B models. Compute the leading hypothesis by frozen SlotFill plus the two F0 corrections, the leading member by original release. Keep bias, release advantage, F0 gap and leading hypothesis level. For each leave-out, select the hypothesis anew. Test deleting the F0 terms, A′ terms, proposal writer terms or release advantage. These interventions retain the historical proposals and their original release scores, so even writer ablation leaves proposal selection and possibly writer information in release intact. Expect the release advantage removal to hurt exact most, and F0 to have more value when it helps select the leader than in the final gap alone. Use the same two historical windows, abstention on missing channels, global recipient, 845 owners and 8,192 paired draws. No selection or fit. Scripts/discovery/incumbent_terms.py. Output data/tmp/discovery_20261211/incumbent_terms.json. CPU job 2 workers, 3 GiB, no GPU. Minimum one narrow W1 feature read and two vectorized passes, about 3 CPU-s and .7 GiB RSS. Expected 5–15 CPU-s (<.005 CPU-h), .9–1.6 GiB RSS. Synthetic tests <.002 CPU-h.

### 2026-12-11 · Reconstruction correction before grading

36238 stopped on a .0168882 logit discrepancy exceeding the .0168675 physical bound. The baseline W1 E2E probability is replaced by the E2E-TTA export in scripts/v13_gate/fit_eval_v13_v8contract_r2.py, function _v8_w1_plugins. Use the actual replacement e2e_p_absent and retain the same bound and treatments. No score emitted.

### 2026-12-11 · Input contributions

[36247](../../data/tmp/discovery_20261211/incumbent_terms.json) ran in 3.64 CPU-s, .888 GiB peak RSS, .51 GB anon. 36237 passed 13 synthetic tests. Both historical variants verified the physical bound to floating-point precision and reproduced all three common controls (base, historical channel odds and deletion of the F0 gap). With historical Stage A only and no Stage B reranker, the modern union scored .80558 members / .68402 masked / .78735 exact in the raw window. That is −.00947 [−.01930,−.00028] members, +.07776 [.04378,.10997] masked and +.00361 [−.00699,.01372] exact vs global. Original-window exact .78771. Removing the flagged families from grading left +.00282 on raw-window exact. The Stage A scalar and the full historical scalar minus the member-side terms have identical aggregate scores here.

| Contribution when included | Raw members | Masked | Raw exact, pointwise 95% | Original exact |
|---|---:|---:|---:|---:|
| Full history release advantage | −.00234 | +.04685 | +.00504 [−.00294,.01190] | +.00593 |
| Full history leading hypothesis level | +.00821 | −.02080 | +.00386 [.00088,.00708] | +.00397 |
| Full history F0 gap | −.00001 | +.00504 | +.00075 [.00001,.00178] | +.00075 |
| Full history member terms | +.00350 | −.01474 | +.00076 [−.00157,.00348] | +.00078 |
| Stage A release advantage | −.00056 | +.02474 | +.00323 [−.00447,.00972] | +.00422 |
| Stage A all F0 | +.00321 | −.01038 | +.00117 [−.00061,.00280] | +.00127 |
| Stage A A′ | +.00592 | −.00600 | +.00413 [.00128,.00713] | +.00397 |
| Stage A writer score terms | −.00298 | +.01587 | −.00015 [−.00350,.00269] | +.00049 |

The historical release advantage buys masked RR (+.04685 [.02314,.07001]). The other large contribution is member protection from the leading hypothesis level (+.00821 [.00547,.01151]). The A′ omission effect on raw exact has simultaneous interval [−.00004,.00841]. Its terms penalize hypotheses and could merely change calibration. Removing the direct writer terms retains indirect effects through the historical slate and its release order. These are conditional deletions with interactions, so their effects do not add.

### 2026-12-11 · Calibration control registered after input contributions

A′ gap, log rank and missingness all reduce the price assigned to generated candidates. Its deletion could resemble changing an intercept. The [earlier blind cohort](2026-11-29_ideate-chem_blind-cohort-empirical-bayes.md) also showed the need to isolate a changing channel probability from a fixed preference. For each deletion let d be the actual change in log odds when the group is restored, including any change of hypothesis leader. Compare assigning each owner its own d to the exact expected reciprocal rank over all permutations of the same d values among active owners. Preserve each owner's remaining log odds and support. Also condition the permutation on whether the modern union originally ranks a generated key first. The pointwise controls use no labels. Compute expectations from empirical cumulative distributions at the first 25 opposing keys' score thresholds. Freeze the permutation distribution for paired uncertainty conditional on this panel. Primary A′ prediction is that more than half of its observed +.00413 reflects a population shift. Expect the release advantage to carry positive query-specific information. Use both windows and the same merged-family draws. No fitting or calibration to labels. Scripts/discovery/incumbent_permutation.py, data/tmp/discovery_20261211/incumbent_permutation.json. CPU job 2 workers and 3 GiB, no GPU. Minimum 3 CPU-s and .7 GiB RSS per preceding read with one analytic integration per query and arm. Expect 5–10 CPU-s (<.003 CPU-h), .9–1.5 GiB RSS. Synthetic tests <.002 CPU-h.

### 2026-12-11 · Calibration control findings

[36258](../../data/tmp/discovery_20261211/incumbent_permutation.json) ran in 3.51 CPU-s, .890 GiB peak RSS, .52 GB anon. All 18 tests passed in 36256, including literal enumeration of shuffled orders with ties and beyond the cutoff. The analytic step functions reproduced all previous arm grades in seven cells in both windows to 1e−12. In the raw window, 173 active owners had a generated modern leader and 643 a retrieved one. The 29 inactive owners retain their unchanged grades. Each row is the full-price RR minus expected RR after assigning that ingredient's contribution to a random owner **within the same modern leader channel**.

| Ingredient | Raw members | Masked | Raw exact, simultaneous 95% across 16 contrasts | Original exact |
|---|---:|---:|---:|---:|
| Historical release advantage | +.00737 | +.05296 | +.01421 [.00241,.02449] | +.01522 |
| Historical F0 gap | −.00006 | +.00198 | +.00025 [−.00064,.00146] | +.00023 |
| Historical leading hypothesis level | −.00227 | +.01103 | −.00028 [−.00397,.00252] | −.00003 |
| Historical member terms | −.00241 | +.00681 | −.00103 [−.00412,.00199] | −.00090 |
| Stage A release advantage | +.01643 | +.05373 | +.02203 [.00982,.03289] | +.02298 |
| Stage A F0 | −.00014 | +.00104 | +.00004 [−.00256,.00224] | +.00004 |
| Stage A A′ | +.00295 | +.00863 | +.00380 [.00023,.00770] | +.00365 |
| Stage A writer terms | +.00381 | +.00714 | +.00431 [−.00021,.00828] | +.00467 |

The A′ calibration prediction failed. Its exact effect against unrestricted permutation was +.00424 [.00064,.00821] simultaneous, similar to its +.00413 effect against omission. The writer terms also improved over unrestricted permutation by .00588 [.00128,.00986] despite little benefit over omission. A permutation can be worse than omission because it actively assigns misleading signal. Neither contrast estimates the gain of fitting a new model. The estimates are conditional on the frozen evidence, including the rest of the price and any dependencies between its ingredients. Misalignment can break interactions, so a positive result cannot establish an independent spectral cause.

The highest-priority input for a modern channel model is the relative position of each shortlisted leader under an earlier comparison, recorded before reranking. Next test the two sequence models' score gaps and ranks as support for these leaders. A′ looks useful for pricing despite its poor performance as the sole order inside a generated list. The historical offering and masking procedure may itself change release ranks or which scores are missing. Test new features on modern raw slates with identical provenance rules in training and serving, and guard against member loss and library shifts. No claim of improvement over global on exact, hidden data or the board follows from the historical comparisons.

### 2026-12-11 · Exposure correction and cohort disaggregation

The [exposure audit](2026-12-11_discovery_historical-exposure.md) traces the exported W1 fit behind the historical probabilities and orders. Treat the odds, Lite controls, release and within-channel swaps as exposed diagnostics. Even though a historical input is frozen, its coefficients can include supervised fits on the test owners in this retrospective study. [36400](2026-12-11_discovery_leader-channel.md) checked all aggregate grades and split the 238 masked owners. Of the +.24595 shared-rank swap effect on the 97 NP owners over global, channel sequence contributed +.21960 and within-hypothesis order +.02634. On 141 Enveda-180 owners the total was −.04096. All changes include misses. Against v32 alone equal channel mass gave +.22213 NP and lost .01637 on the 607 members. No historical treatment is a clean estimate of deployable gain.
