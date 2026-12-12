---
date: 2026-12-11
line: discovery
arm: historical-exposure
status: completed
result: "0/845 strict independent v13 labels. Slot fit used 824 positives + 21 null, export Arm2 included 820 positives, A′ sampled 415/607 members and 0/238 masked. Raw v13−v32 +.01019 [−.01076,+.03010] is diagnostic only."
topics: writer, shortcut-leakage, eval-protocol, dev-panels, prior-shift
code: scripts/discovery/historical_exposure.py
scratch: data/tmp/historical_exposure_20261211/
---

## 2026-12-11: historical-exposure (discovery)

### 2026-12-11 · Evidence inventory before scoring

The [legacy audit](2026-11-22_gen_c2-dev-truth-exposure-and-the-rc-2q-read.md) reports 1,599 dev truths appended to the c2 formula prior. This is a direct selection mechanism, but individual exposure depends on which rows training actually sampled. [SpecUni](2026-12-06_specuni_v33-alias-clean.md) separated a clean student from its upstream teacher, and [Writer V5 lineage](2026-12-11_discovery_writer-lineage.md) separated analogy from supervision. [Incumbent transfer](2026-12-11_discovery_incumbent-transfer.md) found a large historic masked lead in channel arbitration. Test [per-stage answer exposure](../ideas/historical-answer-exposure.md) on the pinned 845 historical queries.

Before joining any archived response, inspect training manifests, frozen code, sampling schedules, file schemas and surviving receipts. Expect most members to be present in c2's and A′'s auxiliary prior, with only a subset drawn. Expect much lower measured-supervision overlap for v32 E. Treat all missing parent records as unknown, ordinary competitive database membership separately, and joint-OOF ancestry separately from all-data training. No new model or official test inputs. No sealed cohorts, live release outputs or GPU. Budget for compact inventory jobs under cpujob 2 threads 3 GiB each, 22s bound. Floor projected metadata + JSON parsing, .2 CPU-s and ~80 MiB loaded. Expect .3–3 CPU-s and <.6 GiB RSS per inventory. Register scoring and exact replay cost before the run.

### 2026-12-11 · Protocol after inventory and before joining scores

The release binding retains [reconstructed A′ counts](../../data/tmp/toys_20261119/astra/challenge_f0_placement/cross_writer/scoring/EXPOSURE.md), with the state-derived focus share .85. Its data precede the deletion of A′ last.pt. Use those SHA-bound 12k trunk and 3k branch counts, matched to all occurrences in wpack2, including previously normalized aliases. Report A′ query matches through its old raw keys alone separately. c0 → c2 lacks that receipt and used worker-local RNG with mutable draw order at 4c2ca36a4. Report only eligibility, with an illustrative expected sampling probability per 3,000 updates under .85 NP share or .50 c0 and observed trunk bucket frequencies. Treat every such owner as exposed for a conservative check. Trace measured owner or scan/mirror membership as a separate outcome. Test v13 F0 and v32 Forward on conservative input pools before any unobserved filters, V32 E via the 25k sampled owners' scan keys, and v32 Part 5 via actual declared training folds including sibling views and extra support. Absence in a covering pool rules out direct membership there. Positive hits in covering pools are only possible. Exclude sealed data, comparator-specific live masks and live releases. Explicitly list unknown upstream stages.

Composition on the fixed 845 from replay.roster and deltas.exact_roster, W1 + view family transitive closure via posterior.domains. Retain 607 members and 238 masked in every full score, .85/.15, both oracle-input and raw-window v13 against v32, with 8,192 common merged-family paired bootstrap draws. Also keep the published archived no-writer v13 counterfactual as a dependence diagnostic. Show touched-owner contributions under the full denominator. Re-score unchanged predictions after common removal of (i) confirmed A′ draws, (ii) all potential input hits, (iii) DB aliases on masked answers, at owner level and with whole touched families excluded. No mixed score when a class vanishes. An exposed-minus-unexposed difference is descriptive, with both prior labels and catalogue availability confounding it. Predict concentration of actual sampling in catalogue members, near-zero sampled masked overlap, and loss of member support under the strongest cut. The original source claim (0/88 exclusive writer answers on masked C3 directly exposed) can fail through a canonical alias or through an upstream auxiliary model.

Inventory 36279, 36280, 36291, 36302/303/305, 36307/309/327 used at most .31 CPU-s and .10 GiB RSS per successful read. One helper shadowed stdlib inspect, then needed a tensor-state discard for inspecting one pretrain shard. No score reads. The actual pretraining pickles are 10.57 GB of inline numpy. Start with the necessary owner superset and avoid unpacking them if it proves disjoint. Budget up to .01 CPU-h per census or final job, 0 GPU, through cpujob 2 threads / 3 GiB / 38 s cap. Floor ~1 CPU-s for SHA and projections of compressed arrays and .15 GiB for key indexes. Expect 3–10 CPU-s and .8–1.5 GiB including imports, decompression, conservative alias joins, and the bootstrap. Synthetic tests budget .003 CPU-h, <.5 GiB, 2 threads / 2 GiB / 15 s.

### 2026-12-11 · Coverage finding and prespecified identity refinement

Job 36357 passed five fixtures. 36359 stopped before the score join because the reported "25k" selection actually contains 27,460 owners, all unique and covering 27,460 query files' rows (36361). Requiring that exact roster, 36364 produced the first ledger at 3.19 CPU-s and .816 GiB. Jobs 36367/368 and 36372 inspected the exposure columns (the earlier helper's Boolean comparison needed casting). 602/607 members but 0/238 masked owners were eligible from the appended evaluation pool. V32 E's 27,460 owners cover no answer hits, including training aliases. There are no crossfold answers in the v32 Part 5 replay (1,012 + 2,146). The measured alias graph suggested 1 v13 writer and 1 v32 Forward owner hit, both W1 qid 2609. Forty answers have possible v32 distill matches after the original exact exclusion, including 1 masked. These are upper bounds. No signed comparison read yet.

The old normalized-prior map only has 165,822 nonempty keys in 8,378,423 original rows. Add every already-computed raw/metric pair in isomers.key_rows to the alias closure and apply Forward-v8's actual skeleton exclusion. Use one cached catalogue scan to resolve the alias hits and original panel exclusions. Predeclare the strict cut on the resulting union plus an even more conservative raw-key-only-filter upper bound. Expect fewer v32 hits after skeleton exclusion. Do not access withheld identities or infer a training draw from a positive pool. Catalogue projection cost floor one memory-mapped scan, 2 GiB file-backed, ~1.5 CPU-s. Expect 4–12 CPU-s and 2.8 GiB RSS including mmap, <1.1 GiB anonymous, 2 CPU / 4 GiB / 38 s. The same accounting and frozen comparisons apply. The parent inventory is superseded by the final expanded ledger.

### 2026-12-11 · Writer and upstream exposure result

Jobs 36375/378/380 pinned the catalogue aliases, passed six fixtures and expanded to 982 alias keys. 36380 took 8.02 CPU-s, 2.379 GiB RSS including the 90.8M-row mmap, .59 GiB anonymous. 36389 passed seven fixtures and 36394 produced [paired scores](../../data/tmp/historical_exposure_20261211/comparisons.json), 1.22 CPU-s and .254 GiB RSS. 36396 extracted checksums. The [ledger](../../data/tmp/historical_exposure_20261211/ledger.parquet) SHA 06e12c1992355c9eef0780d87e976a42fa0fc50c10fd335e7c6a35e650a2641e, [inventory](../../data/tmp/historical_exposure_20261211/inventory.json) and comparisons are immutable inputs for the decision-layer audit below. Run `scripts.discovery.historical_exposure` and `scripts.discovery.historical_exposure_stats` with python -m from the root.

| Stage | Members /607 | Masked /238 | Meaning |
|---|---:|---:|---|
| c2 original corpus | 0 | 0 | Matches under available keys |
| c0/c2 appended prior | 602 | 0 | Known deliberately added eval row, eligible in both continuations |
| c2 simulated | 569 | 0 | Eligible |
| A′ prior / simulated | 602 / 549 | 0 / 0 | Eligible |
| A′ prior / simulated | 392 / 364 | 0 / 0 | Actual draws reconstructed from bound sampler, 341 both, 415 either, 28 via restored F0 focus |
| c2 measured scans / mirrors | 0 / 0 | 0 / 0 | Within the existing mirror detector |
| Writer measured owners / F0 kgroups | 1 / 0 | 0 / 0 | Covering pools with alias links, possible only |
| Forward-v8 measured | 0 | 0 | Single aliased match excluded by skeleton, matching the 242,118 retained |
| Forward-v8 distill | ≤24 | 0 | Alias superset after skeleton filter, before status, additional exclusions and formula-group restrictions |
| V32 E / Part 5 | 0 / 0 | 0 / 0 | E owner input superset incl. scan aliases and Part 5 other-fold positives and source labels |
| DB candidate in v13 raw / v32 | 571 / 589 | 0 / 0 | Mere competitive proposal |

The c2 and c0 prior expectations total 388.1 and 244.0 row visits across the 602 members, synthetic 387.4 and 242.7. These are prospective means, not counts of distinct sampled owners. A′ replay agreed with the prior direct-key flags on all 845. The exact raw key tape cannot exclude every alias. Even 3,045,218 sparse catalogue key pairs and the training alias graph leave some original-prior metric keys unknown.

| Common comparison | n member / masked | v13 raw window minus v32, mixed | Same contrast on masked |
|---|---:|---:|---:|
| Full | 607 / 238 | +.01019 [−.01076,+.03010] | +.13343 [+.07709,+.18961] |
| Remove A′ draws by owner | 192 / 238 | +.01927 [−.01457,+.05176] | +.13343 [+.07709,+.18961] |
| Remove A′ draws by family | 160 / 169 | −.00155 [−.03548,+.03091] | +.10021 [+.03205,+.16687] |
| Also remove measured and v32 possible by family | 140 / 167 | +.00452 [−.03111,+.03974] | +.09572 [+.02720,+.16270] |
| Remove all eligible writer and upstream families | 4 / 152 | Insufficient member support | +.09743 [+.02399,+.16908] |

Original oracle-window v13 leads v32 by .03449 [.01374,.05383] on all 845. The A′ sampled members contribute −.00959 to the full raw-window gap at unchanged denominators. Removing the c2 columns and writer proposals jointly drops raw v13 by .23257 [.18271,.28820] on masked, and .29502 [.22832,.36587] after all eligible upstream families are removed. None of 88 masked v13 writer-exclusive answers match the known upstream inputs. On those 88 v13 trails v32 by .05207 [−.13638,+.03298]. The writer can be critical to v13's own reach without generating a head-to-head advantage on this slice.

### 2026-12-11 · Additional decision-layer provenance check before measuring its overlap

**All preceding cuts address the writer and upstream sources only.** The [v13 gate](2026-12-04_v13_v8contract-cleanlib.md) used cross-validation, but the Dec 11 archive in `data/tmp/reach_vs_order_20261211/v13_stages.py` scores the exported bundle. At commit 0e76b02e5, `scripts/v13_gate/select_v13_v8contract_champion.py` lines 292–360 and 485–493 fit Arm1 on five W1 train folds and export the arithmetic mean via `_avg_bundle_r3`. The frozen v8 Arm2 is itself the mean of W1 models from `scripts/v8_unify/fit_eval.py` lines 546–605,659–666,738–744. [V8](2026-11-29_v8-unify_v1.md) also flags slot_fill.json development prefitting. Verify the actual binding and training positive sets independently of the writer mask.

Use the original pre-raw-emulation v13 slate with canonical truth. Recover eligible Arm1a same-formula and Arm1b hypothesis competition losses and Arm2 joint channel groups from their original fit definitions. Count every owner made available separately from each loss-active positive. Check the effect of common exclusion at both owner and merged-family levels. Expect most answers entered at least one loss, leaving little direct evaluation support. Distinguish the slot-fill gate's dev set and precomputed v8 OOF export, the latter as a historical control with its own lineage. Include no live outputs or other held data. Budget per job ≤.01 CPU-h, 0 GPU, 2 CPUs / 3 GiB / 38 s. Floor SHA + projected joins .2 CPU-s and ~80 MiB, expected .5–4 CPU-s and <.6 GiB.

### 2026-12-11 · No target-disjoint v13 comparison survives on the 845

**Neither the mixed score nor the masked score of this historical v13 tape can be used as an independent selection criterion.** The [decision ledger](../../data/tmp/historical_exposure_20261211/decision.parquet) is keyed by uid, qid and truth_key and links to the [upstream ledger](../../data/tmp/historical_exposure_20261211/ledger.parquet). [Counts and common exclusions](../../data/tmp/historical_exposure_20261211/decision.json) report no mixed score when support disappears. Both summaries carry `selection_eligible=false`.

| Downstream historical training role | Members | Masked | Of 88 masked writer-only |
|---|---:|---:|---:|
| Slot-fill fit, positive key present | 600 | 224 | 87 |
| Slot-fill fit, null label | 7 | 14 | 1 |
| Exported Arm1a, within-formula competition positive | 599 | 131 | 0 |
| Exported Arm1b, within-hypothesis competition positive | 2 | 219 | 88 |
| Exported v8 Arm2, cross-channel positive | 601 | 219 | 88 |
| Any decision-stage key positive | 601 | 225 | 88 |
| Any decision-stage label including null | 607 | 238 | 88 |

* `casmi.absent.place.fit_weights` takes all 2,750 dev queries. The provenance inside slot_fill.json binds that population, the successful fit and the stage. Each of the 845 matched the bench on qid, molecule ID and answer key and had at least one admissible row. The 21 absent targets also enter the loss through `gate.model.Lists.null_y`. Removing positives alone leaves 5 member and 6 masked controls once families are excluded. Counting null labels leaves zero controls, including on masked writer-only.
* The archived `data/tmp/v13_baselines_20261209/run_v13_baselines.py:227,476–490` and Dec 11 replay load `configs/v13_v8contract_cleanlib_bundle.json`. The selected champion uses the five-fold mean for Arm1. Each eligible positive is present in four contributing training sets. The literal v8 Arm2 learned weights, temperatures and intercept match its archived bundle exactly. That earlier export also averages W1 fits (`d5cc58446:scripts/v8_unify/fit_eval.py:395–444,488,567–572`). The ordered candidate tape from the unmodified ship variant is the retrospective basis for the positive counts. Candidate roles and canonical targets reconstruct the loss group predicates, without claiming individual nonzero parameter gradients. Union64 blanked engine features without removing slots. The original champion Arm1 CV used per-fold predictions. Its later averaged-parameter replay is a different read.
* The contemporaneous v8 held-fold head scores .82438 member, .68417 masked and .80335 mixed under the original mass convention, with upstream slot and writer exposure. This control cannot measure how much training overlap inflated v13 or how much of its lead transfers. The 88 writer-only successes have no identified direct writer-target hits yet every one qualified for the downstream hypothesis and channel objectives. Evidence of genuine generation and biased decision-layer evaluation can coexist.
* No comparator was trained or repaired here. The v32 owner audit does not certify unlogged parent checkpoints, retrieval and auxiliary fitting, unrecorded aliases, repeated adaptive tuning, or non-key spectral near copies. Neither receipt covers prior unknown ws0 exposure. Era-specific calibration, label priors and missing candidates further limit transport. A qualified historical comparison would require new family-disjoint fits of all supervised stages, including upstream answer-appended stores, slot fill and cross-channel calibration, with a raw acquisition route in each held fold. There is no clean residual split to salvage from this pair.

Reproduce from the root with `python -m scripts.discovery.historical_exposure_decision` after the first two modules. Jobs 36412/414 checked recipes and owners. 36423/424 passed eight fixtures and measured the counts. 36431 passed nine including null supervision and malformed offsets. 36432 verified a byte-identical decision ledger at 2.02 CPU-s and .504 GiB RSS. 36434 needed the repository module path and 36435 then verified unchanged paired numbers while adding the downstream warning, .83 CPU-s and .252 GiB RSS. The scripts read only historical dev and training inputs. No embargo rosters, official labels, live inference or GPU. The two Parquets have SHA-256 06e12c1992355c9eef0780d87e976a42fa0fc50c10fd335e7c6a35e650a2641e and c270dd2354e30761ef2a6884afe0a5f07168b5d84bf52b6b741718e4b963a975 respectively. The five linked files occupy 183,413 bytes.

### 2026-12-11 · Grading integration before readback

Bind the 21,489-byte decision ledger to both historical references when grading a new comparison and when reproducing the archive. Require matching uid, key, mask and null eligibility before journaling. Expect 0 remaining owners after family exclusion, and unchanged ranking values on 1,012 historical views. Run the independent historical screen once plus focused tests with no new model scores. Estimate 5–16 CPU-s, ~1 GiB RSS for 572,179 rows and 8,192 family draws vs ~2 CPU-s and .4 GiB minimum, cap 4G, 2 CPUs and 54s. CPU fixtures fit the [integration budget](2026-12-11_v33_joint-forward-pairformer-factorial.md). No reserved data or GPU.

### 2026-12-11 · Verified bindings

36446 reproduced all 1,012 v32 grades in 1.80 CPU-s, .508 GiB RSS. Both v13 controls carry 845/845 decision exposures, 824 positive and 21 null slot labels, zero unexposed after family exclusion, selection_eligible false. A paired read binds this information before publishing a cumulative grade. 36445 passed 64 checks and 36462 passed 25 forecast checks including rejection of a missing or inconsistent v13 exposure record. A historical comparator can still inform failure analysis.
