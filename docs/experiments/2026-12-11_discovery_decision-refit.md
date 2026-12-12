---
date: 2026-12-11
line: discovery
arm: decision-refit
status: completed
result: On 845, pooled−family-held +.00151 mixed RR25 [+.00032,+.00345] flips +.00076 vs c2 release into −.00075, held members +.00886 and masked NP97 −.06679, Enveda141 −.04723. Decision only.
topics: dev-panels, eval-protocol, shortlist, shortcut-leakage, decision-layer-2q
code: scripts/discovery/decision_refit.py
scratch: data/tmp/decision_refit_20261211/
---

## 2026-12-11 · Historical channel refit with leave-one-family-out supervision

The [exposure ledger](2026-12-11_discovery_historical-exposure.md) identified decision training across all 581 merged W1 families. The [loss atlas](2026-12-11_board_loss-atlas.md) found opposite masked behavior on NP and Enveda-180. A [historical slot-fill refit](2026-11-29_c3-order_slotfill-f0-refit.md) regularized toward already deployed coefficients. [Leader pricing](2026-12-11_discovery_leader-channel.md) uses a different offer set. This [single-component ablation](../ideas/historical-channel-holdout.md) asks how much a new interleaving rule benefits from using a question and its family for fitting. No tuning on a public score, no fresh model inference or held reserve. Its input offers, historical raw-window emulation, release order and pretrained scorers retain inherited exposures, including c2 fusion in the release. It cannot establish whole-model transfer or estimate the bias of the original multi-stage implementation.

Pin the historical 845 distinct answers and merged family closure by ledger SHA. Take the original release order from the seven W1 slot-input tapes on the exact raw-window v13 offer set. Join held Stage-2 scores with pinned hashes. Never read slot-fill weights or outputs, Arm1/Arm2 parameters, historical issuer scores, DB popularity, class, owning group or label for the feature matrix. Within each question de-duplicate by canonical key in release order before computing channels. If the same key occurs in both channels, retain only its first release appearance. Keep every question including empty offers, one-channel and unreachable answers. No target insertion. No owner-dependent feature exclusions.

Controls and treatment:

1. Initial Stage-A release on retained keys, scored by negative log global rank. Restrict both sources to their best 25 keys, which preserves any attainable reciprocal rank at 25 under source shifts.
2. Equalize the mass over these two source heads with no fitted weights, retaining within-channel order. A single available source keeps its original ordering in every arm.
3. Add the same correction to every generated key's log score. The log odds are the original generated/member head mass ratio plus one intercept and linear terms. Use the release rank advantage of the two leaders, a written-hypothesis flag, and the generated-minus-member leader differences of F0, A′, q, q−prior and held stage-2 plus their paired availability flags. A missing pair has no contrast. Standardize on eligible training rows within each fit. Minimize mean binary log loss of the reachable answer's channel plus .5 × .02 × sum of squared slopes as in Arm2. Exclude neither source based on labels. Answer misses and one-sided sets have no supervised channel decision and remain in all denominators.
4. Fit (3) once on all eligible rows and once per merged family on all other families. This minimizes fit-size differences between pooled and out-of-family estimates. Prove held predictions invariant to changing answers within that family. Log every fit and a digest of its training roster.

Primary read pooled minus held reciprocal rank at 25 on the 85/15 mixture of 607 members and 238 masked. Show held minus each no-fit alternative, both marginal source-label log loss and fixed-roster reciprocal rank. Report all effects separately on members, masked, masked NP97 and masked Enveda-180 141. Include 8,192 paired family bootstrap draws (pointwise percentile, conditional on fixed outputs) and count any empty subgroup replicate. Expect pooled optimism in log loss and under .01 mixed RR, with more variation between masked subgroups than between pooled and held weights. A near-zero change in this small component cannot certify historical training safety.

CPU only, 0 GPU. Per measurement 2 CPUs, 3 GiB, 38 s cap, floor projected compressed scans, SHA-256, and 582 small low-rank fits ~1.4 CPU-s, ~.2 GiB. Expect 3–10 CPU-s / .003 CPU-h and .8 GiB. Synthetic-only tests 2 CPUs / 2 GiB / 16 s, floor imports .6 CPU-s .15 GiB, expect 1–3 CPU-s .35 GiB. Keep only the final report and per-owner audit.

### 2026-12-11 · Artifact check after the primary measurement

Job 36512 showed opposing changes between members and masked cases. Verify the stored audit against its digest and the family exclusion rosters. Count its already-scored channel labels and paired RR gains, ties and losses for interpretation, with no new fitting or tuning. Check the arithmetic break-even share implied by these fixed group means. These are retrospective summaries only. Expect 776 eligible decisions and 582 logged fits. Reading only the two outputs costs ~.1 CPU-s and .06 GiB minimum, .4 CPU-s / .15 GiB expected with 2 CPUs, 2 GiB and 16 s cap. No GPU.

### 2026-12-11 · Family exclusion flips a small headline gain

**Keep the unfitted release as the stronger control for this decision.** Both fitted versions beat it on members and lose on each masked group. The pooled fit gains .00076 mixed while the family-excluded fit loses .00075. Although the pooled optimism is measurable conditional on these predictions, the held difference versus release crosses zero. This ablation gives no basis for promoting the correction. It measures one new decision rule on a fixed archive. No change to the shipped model.

| RR at 25 | Release | Equal mass | Pooled | Held | Pooled − held [95%] | Held − release [95%] | Held − equal [95%] |
|---|---:|---:|---:|---:|---|---|---|
| 85/15 mixed | .76223 | .75339 | .76300 | .76149 | +.00151 [+.00032,+.00345] | −.00075 [−.00651,+.00426] | +.00809 [−.00004,+.01496] |
| Members 607 | .78462 | .78921 | .79484 | .79349 | +.00136 [+.00004,+.00362] | +.00886 [+.00311,+.01414] | +.00427 [−.00377,+.01055] |
| Masked 238 | .63536 | .55041 | .58253 | .58016 | +.00237 [+.00097,+.00439] | −.05520 [−.07344,−.03895] | +.02975 [−.00202,+.06333] |
| NP 97 | .75292 | .68548 | .68864 | .68613 | +.00251 [+.00082,+.00475] | −.06679 [−.09372,−.04424] | +.00065 [−.05127,+.05717] |
| Enveda 141 | .55448 | .45748 | .50953 | .50725 | +.00228 [+.00037,+.00527] | −.04723 [−.07301,−.02547] | +.04977 [+.01008,+.08971] |

| Conditional source NLL, lower preferred | Hypothesis labels / eligible | Release | Equal mass | Pooled | Held | Pooled − held [95%] | Held − release | Held − equal |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Members | 1 / 561 | .80687 | .69315 | .18424 | .19148 | −.00724 [−.01186,−.00391] | −.61539 | −.50167 |
| Masked | 215 / 215 | .45548 | .69315 | .73700 | .76430 | −.02730 [−.04425,−.01458] | +.30882 | +.07116 |
| NP | 95 / 95 | .64836 | .69315 | .92555 | .96194 | −.03639 [−.06650,−.01595] | +.31358 | +.26879 |
| Enveda | 120 / 120 | .30279 | .69315 | .58774 | .60784 | −.02010 [−.04128,−.00852] | +.30505 | −.08530 |

* The 421,417 retained offers have zero unresolved keys and zero duplicates. 25 queries had zero surviving offers, four one-sided and 816 two-sided. Only 776 have a reachable answer in the two source heads and a meaningful conditional label. A hypothesis means a written structure or any nonmember. All 845 remain in RR. Each fit sees eligible rows at their empirical frequency as registered. One-sided queries keep their release, misses contribute zero.
* The channel label almost exactly reveals the mask among eligible questions. This makes the learned correction vulnerable to how the panel creates its two classes, even with no class feature. On members, held versus release wins / ties / losses are 40 / 563 / 4. On NP they are 1 / 66 / 30 and on Enveda 3 / 110 / 28. Pooling versus holding out changes 27 ranks for the better, zero for the worse, 818 unchanged. With these two group means fixed, mixed gains vanish at 16.21% masked weight in pooled and 13.83% in held. This explains the reversal at 15% by arithmetic alone. It does not estimate the hidden mixture.
* Intervals use the same 8,192 draws over the 581 merged families across cells and controls. No empty draws. These are pointwise intervals for fixed outputs, conditional on overlapping training sets and the archive. Repeated fitting and selection introduce other uncertainty. Historical answers have informed upstream evidence and the [release includes c2](2026-12-11_discovery_edit-transfer.md). The original SlotFill and Arm1/Arm2 models use additional evidence. It would be invalid to subtract .00151 from historical v13 or to call these new estimates independent grades.
* Reproduce the single measurement with `python -m scripts.discovery.decision_refit` via cpujob. Job 36510 passed six fixtures, including whole-family target and eligibility intervention. Job 36512 produced the [fit log, input pins and all paired intervals](../../data/tmp/decision_refit_20261211/report.json) and [per-owner audit](../../data/tmp/decision_refit_20261211/audit.parquet) in 1.88 CPU-s with .680 GiB RSS, .50 GiB anonymous. Job 36516 verified all 582 training-roster SHA-256 values, labels, owner counts and output binding from these two files in .18 CPU-s, .105 GiB RSS. They occupy 294,759 bytes. Audit SHA-256 ada1226292058969e388c1e245c1050f19bc685137531123e13c225a36d46aef. The report includes runtime metadata and its digest for this invocation is 7308f36963dc9fc81ef78be70cb96c0b7d24752f6cc7b2e21140d52ecbf17b33. No live scoring, reserve queries, GPU or official outcomes.
