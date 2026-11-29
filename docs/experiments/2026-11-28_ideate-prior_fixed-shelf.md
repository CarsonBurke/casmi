---
date: 2026-11-28
line: ideate-prior
arm: fixed-shelf
status: completed
result: "W1 same-formula oracle +.14728 [.12799,.16710]. Formula-local popularity Δ −.01128 [−.01635,−.00670] W1 and +.03244 [.02028,.04557] H1. Raw NP-likeness −.00088 W1. Fixed standalone product −.24652 W1; residual product −.00681 W1 and +.03406 H1."
topics: catalogue-prior, popularity, dev-panels, board-probes
---

## 2026-11-28 · Fixed-shelf registration

The .518 board anchor is frozen. The [prior probe](2026-11-24_lead_board-member-advantage-from-nopop.md) loses .016 with an overlay change. A [bounded prior on a standalone spectral scorer](2026-11-25_bayes-posterior_board-safe-catalogue-prior.md) helps overall W1 and NP500 and harms nonmembers. The [ordering census](2026-11-28_ideate-order_shelf-audit.md) supplies the +.14728 same-formula oracle. This test holds formula positions fixed and challenges the actual archived order of its candidate keys. Never open H2. Read only existing evidence, with no new V4 exposure or training, and omit depositor counts.

Freeze the following four checks before opening candidate feature data.

1. **Local popularity.** Compute P = capped log literature + capped log synonyms + half capped log patents + half capped log CIDs, using release caps. Compare absolute P/11.5 against its mid-percentile among distinct keys in the same formula. The archived rank adjustment is exp(ln(2) × prior cue)/rank within each formula. Formula positions stay fixed. Expect the local arm to outperform absolute by <.01 on class-mix W1, with no convincing +.02 net on all panels. A local gain ≥.02 with positive lower interval and no stress-panel harm would overturn this.
2. **Registry agreement and NP likelihood.** Test curated registry count (saturated at two registries and divided by two), and NP-likeness mid-percentile within formula with missing values neutral. Expect stronger curated count on NP500 than on H1 and W1 C3, and improvement below .01 on W1 C1/C2 after weighting. With neutral NP-likeness on missing candidates, expect weak positive standalone direction on NP500 and ≤.005 incremental W1. Park the raw proxies if transfer signs disagree, or perfect rescue on high-margin disagreements falls below .02 after absence sensitivity.
3. **Temper the incremental prior.** For formulas with two scored rivals, apply the opposite local popularity tilt. Reduce its strength by half for queries with one observed polarity and a proton/deprotonation adduct only, and leave it at full strength for observed mixed polarity or other carriers. This tests the hypothesis that popularity is most valuable with limited acquisition context. Expect blanket downweighting to hurt H1 and conditional downweighting to avoid part of that loss, with <.01 improvement on class-mix W1. A positive lower interval above .01 with independent-panel consistency would motivate a matched spectrum-evidence test.
4. **Fixed product proxy.** Use within-formula mid-percentiles of frozen forward and inverse features, mean of available readers and .5 if both are unavailable. Multiply the inverse within-formula rank by two to the power of this evidence and popularity (each ranges from zero to one). Also read the replacement order using only the reader score plus the popularity term in log odds, and readers alone. This has finite odds on the existing support and is a sensitivity calculation with dependent, uncalibrated reader scores. Expect the incumbent to lead the standalone product on W1 and H1 by >.03, and residual product to move W1 by <+.01. Reverse the decision only on matched panels with gains over the full incumbent and exposure/permutation evidence.

Include all attempted queries and distinguish native versus issued. W1 native is the historical held-fold e-m1 comparator behind the branch, H1 is exact native v7-fix, NP500 is the signed blind native shortlist. Use best-score drawing per metric key where the signed metric key exists, preserve expected ties, and report portability by family bootstrap. NP500 requires cross-check of metric-key resolution and entry-stage binding. Read the archived key map when available; report any ambiguity as an unavailable comparator. Label truth-formula columns as analysis only. Report disputed prior direction on native losses and controls, the C1/C2/C3 components, and the sensitivity setting gain to zero for .20–.27 absolute C3 weight. Use the visible 400 only for acquisition poststratification with its published uncertainty and explicitly distinguish it from Enveda-180. No optimal parameters or class cutoffs will be selected from these reads.

Expected CPU cost 15–50 s with analytic floor about 6 s for tape hashing, projected reads and group ordering. Expected peak anon .5–1.3 GiB, minimum about .30 GiB for projected feature arrays. Run through cpujob at priority 2 with two CPUs and a 2.5 GiB cap. Scope stats are recorded with the read.

### Amendment before scoring

A twofold single-cue odds range cannot strictly reverse ranks one and two. Use a fourfold maximum per full-strength cue throughout the residual arms. A rank-one swap now needs a cue difference exceeding .5. The capped transforms come from v5.3 for this test. The actual .518 legacy e-m1 control uses uncapped log counts, a separate composite, and learned interactions. On NP500 the signed blind ranking supplies only registry flags, so restrict it to the two shared flags for the registry replay. Catalogue-independent NP scores and all-score product comparisons are unavailable on this NP500 tape. Treat H1 and NP500 registry counts as two-source measures and report that same column on W1.

### 2026-11-28 · Read

W1 has 1,713 eligible owners, 853,685 finite drawings, 1,274 reached keys and MRR@25 .59629 in the board class mix (.59011 plain). The exact H1 cache-backed read keeps 76,600 valid drawings, 145 of 154 reached keys and .52724 MRR. NP500 has 249,305 signed nominees and 482/500 reached. The native NP500 rank proxy uses exact truth matching and ordinary keys for unresolved rivals. Its .78842 is a pre-writer stage estimand with residual rival-alias ambiguity. The original issued v7-fix is .82126. A cached-key extension changes the two-registry NP500 delta by .00051. Use the stronger coverage read in the [registry transfer](2026-11-28_ideate-prior_registry-transfer.md).

| Fixed-formula-slot delta | W1 class mix [95%] | H1 native [95%] |
| --- | ---: | ---: |
| Absolute capped popularity | −.00018 [−.00364, +.00351] | +.00497 [−.00032, +.01112] |
| Formula-local popularity | −.01128 [−.01635, −.00670] | +.03244 [+.02028, +.04557] |
| Reverse popularity tilt | −.07073 [−.08305, −.05869] | −.11218 [−.13922, −.08519] |
| Ion-conditional reverse tilt | −.03357 [−.04212, −.02506] | −.06221 [−.08605, −.03991] |
| NP-likeness | −.00088 [−.00514, +.00384] | −.00210 [−.00593, +.00030] |
| Residual product proxy | −.00681 [−.01075, −.00298] | +.03406 [+.02081, +.04945] |
| Standalone product proxy | −.24652 [−.26963, −.22386] | +.00938 [−.04315, +.06557] |
| Readers alone | −.34953 [−.37205, −.32672] | −.36398 |

In W1's 326 reached losses with only same-formula keys ahead, raw capped popularity strictly ranks the truth below at least one key on 303, and below 25 or more keys on 189. The top incumbent rival beats the truth on raw capped popularity in 172 of these cases and loses in 98. On 77 comparable H1 losses those directions are 28 and 49. NP500 has 113 such losses under the native key proxy. Registry direction favors the rival on 19 and truth on 28 when comparing the corresponding pair within the formula. The [order audit](2026-11-28_ideate-order_shelf-audit.md) additionally reports exact native top-rival membership direction with a different denominator. Counts describe score order, which can favor true proposals far down the incumbent shelf or familiar false keys. They do not identify the counterfactual contribution of an incumbent feature.

The local popularity forecast succeeded for W1 and missed the positive H1 result. The formula percentile leaves the prior's standalone ordering invariant within formula and changes the size of the residual boost. H1's purchased-standard population can create the observed advantage. The product replacement prediction succeeded on W1 and failed on H1, where its interval spans substantial harm and benefit. The raw NP-likeness feature is mostly COCONUT annotation. Missing values receive a neutral numeric cue, and annotation availability still shifts the observed contrasts. Ion-dependent shrinking avoided part of the blanket harm and was negative on both panels. It subtracts a correlated cue from frozen ranks and cannot isolate the incumbent's learned popularity contribution. The [matched arm](2026-11-28_ideate-prior_matched-nopop.md) addresses that distinction.

Jobs 29842, 29844 and 29846 used two CPUs and no fits or GPU. The first setup failed because H1 labels lack a pool column. Job 29844 used 81.64 scoped CPU-s and 1.44 GB anon, above forecast due to cold NP500 structure-cache lookups from a worktree-local cache. Its H1 projection also omitted uncached rival keys. The corrected full H1 read used shared stores, 1.43 CPU-s and .73 GB anon in job 29846, replacing the incomplete H1 projection. The later shared-cache NP500 repeat reuses the registered store and refreshes the approximate key mapping. The scratch files record their scope and digests.

[Replay code](../../data/tmp/ideate_prior_20261128/replay.py) · [W1 first receipt](../../data/tmp/ideate_prior_20261128/replay.json) · [Exact H1 receipt](../../data/tmp/ideate_prior_20261128/h1-exact.json)
