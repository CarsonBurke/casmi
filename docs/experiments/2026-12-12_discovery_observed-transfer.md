---
date: 2026-12-12
line: discovery
arm: observed-transfer
status: completed
result: "38771/72 raw prospective all 1,438 .37719→.51483 fixed formula mass (+.13765 [.11143,.16387]), .52844 joint across formulas. Historical mixed .16261→.28042→.31005. 1,072 retained of 1,310 offered prospective."
topics: inverse, eval-protocol, formula-adduct, retrieval-recall, kaggle-serving, shortcut-leakage
code: scripts/discovery/observed_transfer*.py, tests/test_discovery_observed_transfer*.py
scratch: data/tmp/discovery_observed_transfer_20261212/
---

## 2026-12-12 · Transfer of within-formula decisions when formula is unknown

Records searches for transfer-residual, rel-reader, raw-gate and observed-search found [38683–84](2026-12-12_discovery_transfer-grade.md), [38570](2026-12-12_discovery_rel-reader-grade.md), [38480](2026-12-12_discovery_raw-gate.md) and [38637](2026-12-12_discovery_observed-search.md). Given formula, the transfer fit gains .06451 on 18,038 held-family owners. On 845 historical menus chosen by other models, mixed gain .27721 is prior-sensitive. [Public lookup](2026-12-12_discovery_transfer-prior.md) identified a strong availability shortcut on historical generated competitors. Raw inputs require their own charge for candidate search and grant no success for absent answers. No opening the reserve. No leaderboard conversion.

Commit to the frozen fit 68664e894da21229aa3a7d6ced33d394cc4d43e75e16f49399e398b914cce123. Score the history 845, prospective 1,438 and visible test 400 under all three issued [raw menu policies](2026-12-12_discovery_observed-issue.md), up to 128 physical positions each. Keep all owners in place. Use no target, writer or source features. Reuse one site projection per distinct physical ID and one score correction per distinct owner and structure. Require historical global removals on structure and annotation lookups. Test receives count and overlap diagnostics only. Complete and sign all three sets of rankings before this study reads any answers. Use the same callable operator for production.

Each model arm uses the native Structure energy E, the frozen fitted conditional logit z, and a menu-specific base score s. Compare the held-family transfer without public features, provenance, and joint. Set d = z − E. Within a formula the offset s − E is constant. Primary policy fixes each formula's total retained unnormalized probability by subtracting logsumexp(s+d) − logsumexp(s) over that owner's retained slots of that formula. Also record the direct s+d result to quantify transport across formulas. No rescaling, learned offsets, outside promotion or mixing of arms. Singletons preserve exact original price. Require every score and group-mass identity within numerical tolerances including interleaved inventories and empty searches. Test direct projection against the original posterior and exact native rankings including ties. Formula totals only refer to retained slots. A pruned formula or answer cannot return.

Primary contrast is joint with retained formula mass fixed vs unmodified evidence policy, on all prospective owners and historical .85 member/.15 masked mix. Secondary contrasts measure cross-formula application, public evidence, chemistry and policy changes. Use the original answer-side custodian, zero for absent or pruned keys, expected RR@25 at the competition tie convention, paired simultaneous 95% family intervals, source and acquisition stratification, and a comparison conditional on the answer's retained formula to locate losses. Historical overlap and prospective family selection both limit transport. Predict prospective all-owner RR .38 with evidence, .39 transfer, .446 joint preserved, .458 joint across formulas. Historical mixed forecasts .14, .15, .302 and .321 respectively. C3 all zero in this catalogue-only treatment. These numerical predictions test spectral transport and realized search, not hidden outcomes.

Two CPUs for fixtures under cpujob with 3 GiB cap and 31s. Forecast .002 CPU-h and 1.1 GiB process peak vs 2 CPU-s and .5 GiB imports. Prepare each role on CPU once, with two CPUs, 5 GiB cap and 51s, ~8–22 CPU-s (.0062 CPU-h), 3.5 GiB process peak and 1.4 GiB anonymous vs ~4 CPU-s and .7 GiB to authenticate inputs, scan up to 1.99 GB score bytes and gather graph data and the public index. Retain the graph and per-role lookup only until the signed scores exist. On the shared GPU one real-path profile and final issuance via gpuscope, each ≤30s, 2 CPUs, 4 GiB host and 5 GiB device, ~7–14 GPU-s, .005 CPU-h, 3.2 GiB host RSS, 1.9 GiB anonymous and 2.8 GiB device. Lower bound ~3 GPU-s for startup and authenticated weights, 176 MB interaction weights, one 96 × 16 ion tensor per owner, one 48 × 8 site table per physical ID, and 256 × 16,384 × 8 lookup values per device batch. Up to ~62 MB released correction and price arrays. Grade via cpujob after all releases with two CPUs, 7 GiB and 70s per role, 12–38 CPU-s (.011 CPU-h), 4.7 GiB process RSS, 2.1 GiB anonymous vs ~5 CPU-s and 1.2 GiB to authenticate the public scores and private judge and compare matched positions.

### 2026-12-12 · Three staged roles and numerical controls

38740, 38742 and 38743 authenticated and staged history, test and prospective. Process CPU-s / RSS / sampled anonymous GiB 10.54 / 2.51 / .89, 7.44 / 1.82 / .78, and 11.32 / 2.71 / 1.08. Physical draws 230,021, 116,710 and 387,110 for 324,288, 153,600 and 541,740 policy slots. Topology exactly retained in 199,174, 116,679 and 378,926 drawings respectively. The rest include contraction at 48 sites or loss of edges above the four-neighbor budget. Every raw physical candidate has public evidence. 38749 passed 12 CPU tests including interleaved formulas, large offsets, variable depth, multi-block union, functional equivalence and empty searches.

The owner of the independent base-menu grade relayed the uncorrected aggregate results after the targets, protocol, scoring code and input projections for this study were fixed and before issuing our corrections. We have not accessed labels in this study. No endpoint, policy, model, or coefficient was changed in response. The [independent base grade](2026-12-12_discovery_observed-issue.md) is the source of control credits for later verification.

38751 profiled every fourth raw history owner and checked every seventh nonempty sampled row against a separate direct posterior on each original uncompressed menu. Maximum absolute error 9.54e−6 across all arms and policies, within 2e−5 plus 1e−6 relative. Read .345s and compute 1.776s with first-use kernels. 5.21 CPU-s, 2.25 GiB peak RSS, 1.50 GiB anonymous and .56 GiB reserved CUDA. Full issue forecast 7–14 GPU-s, .004 CPU-h, 2.7 GiB RSS, 1.9 GiB anonymous, 1.3 GiB CUDA reserved. Set 3 GiB host / 3 GiB device at 2 CPUs for 25s accounting for verified profile and 2× shared-card timing range.

### 2026-12-12 · Closure before attaching labels

38753 issued all roles under pin 834d4d63f0b76ab0f2da8f3ef2705b71235da2032e0a43c87a45de34962f8891. Process 6.18 CPU-s, 2.26 GiB RSS, 1.55 GiB sampled anonymous, .94 GiB CUDA reserved. Compute seconds history 1.921, test .201, prospective .499. 38770 passed 16 controls. Among served evidence menus, the joint fixed-mass correction changed 486/845 historical leaders and 661/1,412 prospective leaders but only 76/400 visible leaders. Only 3 of the latter changed formulas. A transport read will compare competition and intensity of corrections without any visible outcome or answer-side input. Use staged projections for a label-free diagnostic under cpujob 2 CPUs 3 GiB 34s, ~5–13 CPU-s and 1.8 GiB process peak vs ~3s and .8 GiB imports and 360 MB signed inputs.

Grade all three policies × three fitted arms × two transports plus the raw controls. Use 8,192 family resamples and 45 contrasts per principal score, comprising policy-local deltas from base, cross minus preserved, joint minus each other arm, and evidence minus other policies at base and both joint transports. Require the old grade's per-owner RR and exact ranks for all three frozen controls including the prospective native tie. Report kept inventory credits excluding rivals of other formulas, the ceiling if the answer inherited the leading score of its own group, and retained support, each over all owners unless explicitly stratified. The latter is an ordering oracle with all other prices fixed. It does not indicate a feasible policy. Unmatched answers from any cause are zero throughout.

### 2026-12-12 · Diagnostic of aggregate transport

The fixed-mass intervention moved 76 of 400 visible leaders compared with 661 of 1,412 supported prospective leaders. Use only raw scores and public evidence, no answers. Report evidence-policy top-two gap and total probability concentration, number of formulas among retained keys, top-two public evidence spread, and contributions to the difference between old and new leaders from native energy scale, public counts and learned graph/ion adjustment. An additive partition of joint score on an already selected pair is descriptive. The retained candidate selection and shift in public evidence can also change the distribution. Compare leadership change rates conditional on uncorrected gap bins 0, .5, 1, 2, 4, 8, ∞, and the winner’s share of retained score mass. Estimate how much the observed gap frequencies alone explain by applying prospective *change rates* to those frequencies, exempting bins without common support. Predict larger raw gaps and fewer competing formulas among visible owners. No fitting to performance or direction changes.

### 2026-12-12 · Grade and gap shift

[38772](../../data/tmp/discovery_observed_transfer_20261212/prospective_grade.json) 89a5dd34 and [38771](../../data/tmp/discovery_observed_transfer_20261212/history_grade.json) 4cbabcb3 reproduce every prior grade's control credit and deterministic rank. Every prospective owner and historical class member is included. The historical column weights 607 members at .85 and 238 masked at .15. No catalogue-only policy can return a globally masked key.

| Policy and correction | Prospective | History mix |
|---|---:|---:|
| Native energy | .29096 | 0.12237 |
| Conditional formula | .33981 | 0.14589 |
| Evidence | .37719 | .16261 |
| Evidence, transfer preserved | .38875 | .16709 |
| Evidence, provenance preserved | .50464 | .28218 |
| Evidence, joint preserved | .51483 | .28042 |
| Evidence, transfer across formulas | .39018 | .16718 |
| Evidence, provenance across formulas | .51731 | .31049 |
| Evidence, joint across formulas | .52844 | .31005 |

Primary gains +.13765 [.11143,.16387] prospective and +.11781 [.08373,.15189] history. Allowing the joint correction to move formula mass improves a further +.01360 [.00454,.02267] and +.02963 [.01323,.04604]. Joint across formulas beats the raw evidence by +.15125 [.12385,.17865] and +.14744 [.10967,.18522]. These intervals are simultaneous over the 45 registered contrasts for each endpoint. Joint across formulas minus provenance alone gives +.01113 [−.00176,.02402] prospective and −.00044 [−.01832,.01744] history. Thus the extra graph and ion contribution on top of the public correction is unresolved here. The point forecasts understated prospective transport by .069 and .070, and overstated historical transport by .022 and .011.

| Prospective source | Owners | Evidence | Joint across formulas | Retained answers | First |
|---|---:|---:|---:|---:|---:|
| Enveda-180 | 700 | .61060 | .6508 | 636 | 381 |
| Enveda NP examples | 38 | .07409 | .5022 | 23 | 17 |
| GNPS | 400 | .1851 | .3921 | 239 | 126 |
| MassBank | 300 | .1271 | .4281 | 174 | 114 |
| All | 1,438 | .37719 | .52844 | 1,072 | 638 |

On the 1,367 with both train and v13 exclusion flags clear the same contrast is .3880 → .5306. Across 1,438 total, 89 unindexed, 39 outside search, 238 priced but outside the evidence prefix, and 1,072 retained. Of 1,072 retained, 1,069 have at least one other position of the matching formula. Joint rescues 258 strict firsts and spoils 40, gaining .16975 and losing .01850 RR. Restricting scoring to the answer's retained group gives .55020. Giving it that group's *highest existing* price against all other groups would score .71550. The support ceiling is 1,072/1,438 = 0.74548. With history's global mask the evidence prefix retains 367 of 585 offered answers, versus 199 native and 322 conditional. Early pricing is a major remaining opportunity, especially for the historical surviving members.

[38787](../../data/tmp/discovery_observed_transfer_20261212/shift.json) 6404308a found visible median top-two gap 1.714 vs .655 prospective, best retained probability .647 vs .374, median three formulas vs four. Joint across formulas moved .1925 vs .5085 of supported leaders. Applying the prospective change rates at observed gap frequencies yields .3252. The gap alone leaves a substantial difference. Baseline leaders have literature in 3.5% of visible vs 11.26% of prospective searches and COCONUT 0% vs 3.05%. Among changed leaders the joint score's public contribution averages +1.385 vs +3.276. The synonym term accounts for +1.351 vs +3.098. The graph and ion contribution averages +.683 vs +.529. These are selected contrasts. No conclusion about whether any visible change helped follows.

Measured 38772, 38771 and 38787 CPU-s / RSS / sampled anonymous GiB 11.76 / 2.87 / 1.29, 13.67 / 2.87 / 1.18, 4.14 / 1.15 / .66. Test has no grade route. The program and [projection recipe](../../scripts/discovery/observed_transfer_inputs.py) can regenerate every temporary array, with the three checksums and stage metadata preserved. Keep the scores, grades and diagnostic only after checking source differences.

### 2026-12-12 · Does acquisition source explain visible margins?

[The prospective source draw](2026-12-12_discovery_prospective-raw.md) has Enveda-180 in 700 of 1,438 owners. Compare prospective source aggregates to the visible churn and gap diagnostic without access to hidden outcomes. Expect the gap and smaller public term on Enveda-180 to be closer to the visible data than those on the heterogeneous pool. Same cpujob allocation 3 GiB and 2 CPUs for 34s, ~5–13 CPU-s, 1.8 GiB peak vs 3s and .8 GiB imports and input load. This does not identify hidden source shares.

38839 found visible top-two median gap 1.714 and 77/400 leaders moving vs Enveda-180 1.007 and 210/692 active (.3035). Under the same gap frequencies the Enveda-180 rate is .2187 vs the visible .1925, much closer than the prospective pool's .3252. Effective sample 396. Maximum relative weight 12.69×, with only three Enveda-180 owners in the ≥8 bin. Fixed formula mass rates .1900 visible and .2117 standardized. The average public contribution on changed leaders is +1.444 for Enveda-180 and +1.385 visible. The corresponding synonym contributions are +1.399 and +1.351. By comparison the public terms in GNPS, MassBank and NP examples are +3.668, +4.399 and +4.869. This supports a source-dependent mixture of margins and prior influence. It says nothing directly about how often those changes are right on visible data. [Source diagnostic](../../scripts/discovery/observed_transfer_source_shift.py) 38835 four tests, 38839 4.13 CPU-s, 1.28 GiB RSS, .60 GiB anonymous.

### 2026-12-12 · Shared input retention

The [raw completion projection](../../scripts/discovery/rel_completion_raw_issue.py) now opens the signed physical inputs through observed_transfer_inputs.load. Keep the three projections alongside their receipts for that consumer, 422,975,529 bytes total including the existing scores, grades and shift diagnostic.
