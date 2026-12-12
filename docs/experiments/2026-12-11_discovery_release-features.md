---
date: 2026-12-11
line: discovery
arm: release-features
status: completed
result: Rank and level present on 8/8 raw H1 v13 and 816/816 two-sided W1. Visible v13 stub. On 400 visible v8 layouts the final hypothesis can lead in release rank on at most 50/400 vs 189/816 W1.
topics: decision-layer-2q, kaggle-serving, release, dev-panels
code: scripts/discovery/release_features.py
scratch: data/tmp/release_features_20261211/
---

## 2026-12-11 · Can the high-value source features be observed during raw inference?

[Weight replay](2026-12-11_discovery_v13-weights.md) assigned the largest credit to release advantage and hypothesis level on the fitted W1 archive. [The winning v13](2026-12-04_v13_v8contract-cleanlib.md) inherited v8 Arm2. The [v8 visible execution](2026-11-29_v8-release_v1.md) and [release audit](2026-12-03_v10-release_redteam-invariant-gates.md) show why both engine presence and feature availability need checking. The [400 visible owners](2026-12-11_board_acquisition-shift.md) are training copies. No cached v13 visible full decision tape found in records. The retained v13 commit receipt is a stub. [Check availability](../ideas/release-feature-availability.md) without labels, outcomes or grades. No hidden inferences, transfer claims, GPU, protected assets or submission.

Inspect only trace metadata first. Bind inputs and use projected columns from existing raw inference tapes. Separate the visible v8 Stage A export and receipt from v13's archived H1 eight-query Stage B FP16 execution and from the historical 845 W1 raw-window emulation. Include any other verified visible Stage A capture when the full slot table is needed. Never substitute an upstream shortlist, public receipt, or different engine stack for a v13 terminal read. Verify the v13 reconstructed row scores on available traces. Measure eligibility, direct availability, source-specific fallbacks and decision values on the same two-sided cohort within each trace, plus missing and one-sided owners. Compare query distributions and report small counts, clipping and source paths. Retain aggregate tables only. Expect release and level to be available on nearly all two-sided questions, inverse absence to cover a smaller fraction of rows than of member leaders, and written leaders to differ from listed edits in both level and input coverage. A grade-free receipt can distinguish missing channels from observed zeros. It cannot identify a hidden score change.

CPU via cpujob. Metadata and hash inventory 1 thread, 1 GiB cap, 16 s limit, .1 CPU-s and .05 GiB minimum for headers, expect .3–2 CPU-s (.0006 CPU-h), .2 GiB. Synthetic checks 1 thread, 1.5 GiB cap, 22 s, .6 CPU-s and .25 GiB minimum for imports, expect 2–5 CPU-s and .55 GiB. Aggregate run 2 threads, 4 GiB cap, 52 s. Minimum 2 CPU-s and .4 GiB for projected tables and within-source ordering. Expect 6–14 CPU-s (.0039 CPU-h), 1.6 GiB from the prior replay. Zero GPU-s. Each trace processed separately.

### 2026-12-11 · Before the value read

Header jobs 36941 and 36965 found the v8 visible archive retains only the top 500 before and after SlotFill. Its report has all-row F0 and hypothesis coverage. Arm2's selected hypothesis origin is unobserved there. Reconstruct only the **best earlier source slots** through release rank 500. Within each source the set of release positions is unchanged by SlotFill and member reordering. The best hypothesis slot therefore bounds the final hypothesis leader's release advantage from above. Require a recorded origin for every included slot or report it as unidentified.

The largest cached full visible slot table found has 40 owners, from the older local tiered rehearsal using the same SlotFill coefficients. Verify scan identity against the official visible input. Use it separately for a deterministic v13 **conditional interval**, also checking the derivation on the two full traces. At fixed pre-Arm1 slots the member permutation preserves the release and fused-score multisets. It leaves every hypothesis's base score unchanged. Add the exact F0 corrections and bound the omitted centered physics correction by 3.5 times its absolute coefficient on listed hypotheses and zero on writes. The largest lower bound and largest upper bound bracket the winning level. A hypothesis cannot win if its upper bound is below that largest lower bound. Range the first-slot flag and clipped rank advantage over the remaining candidates. Expect fewer unresolved winners after this bound than before it. Verify every observed value is contained on both full traces. These bounds concern the given slots only and do not reconstruct changes in proposals, engines or cohorts.

### 2026-12-11 · Extend the drift report after the first read

CPU 37057 reconstructed all 425,583 archived scores within 7.2e−15. H1 and W1 had both leaders in 8/8 and 816/845 respectively. The visible 40-owner conditional intervals determined rank on 39 and level on 25. The visible 400 had 50 earliest hypothesis slots. The writer's reported fractions are for **hypotheses** only, with F0’s scored row count reported separately across the full slate. Make this denominator explicit. For cross-path comparisons propagate the 40-owner uncertainty through each empirical distribution. At each threshold, counting upper endpoints below or at it gives the minimum CDF, counting lower endpoints the maximum. The largest distance of the W1 CDF to the interval is a lower bound on KS. The largest distance to either endpoint is an upper bound. This reuses the same traces with one re-read at the original budget. No fitted extrapolation.

### 2026-12-11 · Full score traces and visible evidence

**The two strongest features are computable at raw inference. The 400-owner v13 receipt is a stub, so it cannot establish their deployment distribution.** The two-shard v13 H1 rehearsal reused the [eight widest H1 owners](2026-11-29_v8-release_v1.md) with a full Stage A and all seven live FP16 readers. Using the pinned bundle, original slots, exact reader joins and source normalizers reproduced all 4,166 archived log scores to 3.6e−15. W1's historical raw-window emulation matched all 421,417 to 7.2e−15. W1 supplies 816 two-sided decisions, four member-only and 25 empty. Its offers trace back to fitted upstream models. Neither trace estimates out-of-sample performance.

| Feature at the source decision | W1 observed / 816 | W1 observed mean | H1 observed / 8 | H1 observed mean |
|---|---:|---:|---:|---:|
| Hypothesis leader earlier at release | 816 | .232 | 8 | .125 |
| Log rank advantage | 816 | −.926 | 8 | −1.648 |
| F0 gap | 813 | .018 | 8 | −.614 |
| Centered E2E absence | 745 | −.192 | 8 | .140 |
| Standardized Stage 2 member margin | 816 | 1.798 | 8 | 1.100 |
| Hypothesis level | 816 | −1.408 | 8 | −2.085 |

Rank hit the clip on 79 W1 owners, level on 18. Each hit it once on H1. F0 defaulted to zero three times and inverse absence 71 times on W1. For 57 of the latter a different member carried the reading. E2E absence covered just 10,845 of 162,954 W1 member rows. Its high leader coverage depends on who wins. All 78 zero Stage 2 margins on W1 had both inputs. The [independent absence control](../../src/casmi/v8_unify/decision.py) preserves v13's leader-only read.

The W1 hypothesis leader was a write on 379 decisions, with mean rank advantage −1.166 and level −1.523. On 437 listed leaders these means were −.717 and −1.308. Writes have no Stage 2 or direct reader scores. They carry sampled-rank evidence and F0. Among the 379 written leaders all had F0, 378 had A′. Of 437 listed leaders 435 had F0 and 424 had A′. On H1 every member leader and all six listed hypothesis leaders had all seven engine scores. Neither of the two written leaders had any. Source probability medians were .200 on W1 and .151 on H1.

**Visible test.** The v8 writer receipt covers 213,218 slots. F0 scored 213,215 including all 97,457 hypotheses. Of hypotheses 99.69% had the writer score and 80.14% had A′. In the retained top 500, every owner had both sources and every included key had an identifiable origin. Only 50/400 had an earlier hypothesis slot compared with 205/816 W1. Mean best-slot rank advantage was −.664 vs −.505, empirical KS .151. On these fixed layouts the reranked hypothesis can retain or lose its earlier position against the best member. Thus at most 12.5% could activate the release flag vs the actual 189/816 (23.2%) W1. This concerns an input to the logit, independent of which source ultimately ranks first. The v8 receipt's median source probability is .190.

**Conditional v13 on a separate visible path.** The older BF16 rehearsal has 21,297 complete slots for 40 owners verified against the official scan rows and uses the same SlotFill weights. The registered bound contained all three measured terms on both full traces. On the 40 it identifies all 40 flags (9 positive), 39 ranks and 25 levels. Between 25 and 26 hypothesis leaders are writes. Mean rank advantage lies in [−1.0888, −1.0643], at least .1387 lower than W1, KS .1074. Mean level lies in [−1.4344, −1.4072], KS in [.1292, .1598]. These are deterministic outer bounds on the given slots. Raw rescoring, a new shortlist or changed precision can alter the slots. The 400 visible owners are training copies. No hidden data or grades enter this read.

Reproduce with `scripts/host/cpujob --mem 2.5G --threads 2 --time-limit 52s --name v13-release-features -- python -m scripts.discovery.release_features`. The [input bindings](../../scripts/discovery/release_features_inputs.py) pin the raw material. Only the aggregate `data/tmp/release_features_20261211/report.json` remains, SHA256 `e15ddf2a35dbae2967de50b02468c84e2526693b462ec73c66c7474d43b373cb`. CPU 37057 used 10.14 CPU-s, 1.79 GiB process peak and 1.06 GB anonymous. Final 37123 used 8.74 CPU-s, 1.76 GiB process peak and 1.27 GB anonymous with the cap reduced to 2.5 GB. The peak includes mapped pages and projected frames for scoring, with a single W1 materialization. Jobs 37063 and 37128 read the aggregates. CPU 37122 passed all four synthetic tests at .47 GB anonymous. Zero GPU-s.
