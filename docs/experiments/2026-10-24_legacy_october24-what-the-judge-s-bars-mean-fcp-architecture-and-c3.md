---
date: 2026-10-24
line: legacy
arm: october24-what-the-judge-s-bars-mean-fcp-architecture-and-c3
status: legacy
result: Judge bars: A3 .472 [.408,.535], paired A3-C +.0134 [.0031,.0273] P .991 (P .80-.68 with per-system error); FCP control-v2 +.0098 [-.033,+.052]; learned C3 generator merge ceiling +.003-.004 judge; plan recorded
topics: eval-protocol, architecture, generation
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6121 at b2b89c7b
---
### October24 (b): what the judge's bars mean, FCP/architecture and C3 status reconciled, contract audit; next-action plan (exploratory, cached, no compute)

Status: read-only audits on saved artifacts, with an independent red-team of the plan. No model run, no queue use.
Packets: `data/tmp/judge_audit_20261024/`, `data/tmp/arch_audit_20261024/`, `data/tmp/c3_audit_20261024/`,
`data/tmp/forward_ranker_gap_20261024/REPORT.md`, `data/tmp/eval_training_audit_20261024/REPORT.md`, plan and red-team
`data/tmp/plan_20261024/plan.md`. The DiffMS comparison is a separate isolated packet (`data/tmp/diffms_compare_20261024/protocol.md`).

**Posterior judge, what each bar is** (`lb_calibration.py`; the re-implementation reproduces `amend/judge_a3.json` exactly).
There are 14 LB scores, not 15. corr(C3, Z) is −0.69 in the current fit; the −0.91 was the v10 fit.

- **Absolute bars:** A3 .472 [.408, .535], W1 .458 [.396, .520]. These are posterior quantiles of the mixture mean, composition only.
  - They are wide because the 14 scores share one 133-molecule public draw (A3 sd .0386, about one draw's sampling sd of .040). The total unfound mass C3+Z drives the width, not its C3/Z split.
  - They are honest: 14/14 leave-one-out and 11/11 submission-order refits land inside 90 %, with MAE .026 and mean error −.014 (over-predicts). So the bars are wide, not misspecified.
- **Paired A3 − C:** +.0134 [.0031, .0273], P .991. The bars are labelled W1 but are against bag C, the 24-thread W1 reproduction, not W1's production fit.
  - It is rank-stable. Leave-one-system-out gives .0126–.0164. Model sd ×.25–×2, n_public 67–400, C3 ≥ .25, Z ≤ .15 or ≥ .35, and the headline tilt all give means .011–.019 with P .975–.999.
  - Per component (composition-free): C3 +.026 (P .9995), C2n +.026, C2 +.031 (P .95), C1 +.003, U (e180 C2) −.011 (P .07). The sign holds for any composition not dominated by U or C1.
- **What the paired interval leaves out:** the per-system model error that the likelihood itself assumes (sd .02). It also leaves out fit variance and adaptive reuse.
  - Every W1-relative LB difference in the top cluster is more negative than predicted: χ² 13.3 / 4 df, p .01. W1's own residual is +.026.
  - With independent per-system error .01–.02, P(A3 > C) ≈ .80–.68 (normal approximation). With fully shared error it is .99.
  - Both ends are biased. W1 was chosen as the best public score (winner's curse), and the cluster was picked after looking. A3 and C share shortlist, stage 2 and features, so independence is the pessimistic end.
  - Read P .991 as a paired query-sampling statement under one composition posterior, not as the probability that A3 wins on test.
- **Next public score of A3** (conditioned on the 14 observed): .470–.479 [.43, .51]; P(> W1's .484) about .30. The public-split sd of A3 − W1 is .0128, so one submission cannot resolve +.013 and must not decide adoption.
- **Adaptive reuse** is mostly forking in model structure: obscurity, cleared variants, U, Z and model sd were added after misfits. The larger reuse risk is the 2,750 eval queries, with tiny np cells (40 C1 / 113 C2 / 97 C3).

**Paired gains versus absolutes.** Rank-stable paired gains are claims about A3 − C per component and pool. They survive every composition and sensitivity above. Absolutes are composition-conditioned means and must not be read as predicted leaderboard scores. Narrower bars would come only from information about composition or from new independent queries, not from more posterior draws or seeds.

**FCP and architecture register** (corrects docs/research.md's "transfer stopped at parity; no quality fits"):
- **Quick FCP 13804, reserved fold0 n246** (after engineering transfer 13761). Heads: v2 .198258, control .216946, query .183433.
  - Control − v2 is +.018687 with the report's weights. With the reserved-cell weights restored it is +.009789 [−.033, +.052].
- **Ranker increment, fold1 reserved243.** .475262 → .480885, +.005622 [−.0206, +.0205], P .62. NP +.060646, Pub −.012202. Dropping the largest-weight query reverses it (−.0048). On all fold1 np/pub (n357) it is +.0064 [−.011, +.018].
- **The two deltas are different contrasts.** Standalone is a fold0 replacement; the ranker increment is a fold1 addition to inverse, library, analog and prior evidence. Their difference is not lost information.
- **Forward complement is real.** In the same fold, blend − v2 is +.0787 [.024, .123] and blend − control +.0301 [.010, .054] (alpha set on fold4). Spearman: control vs v2 .94, control vs full ranker .50.
  - A label-informed per-query selector reaches .583 against .475 (not attainable). Control beats the ranker on 30/243 queries and loses on 148.
  - Missing shortlist truth is .161 of reserved headline weight. All 220 shortlisted truths are supported by both heads.
- **Original matched 2960-step query arm:** +.003077 with better likelihood. The selected-dev comparison is null, with unequal exposure and an early cull.
- **The positive control is not fragment-query attention.** Pooling is off in the control, and query − control was −.0335.
- **Mechanism evidence that exists:** relational vs broken peak–fragment binding +.058 test / +.073 dev (action mechanism). The learned head itself loses .45 to the incumbent.
- **Conclusion:** architecture is not exhausted. The conditional control gain is a real complement lead, but this flexible addition does not extract it robustly.
- **Fragment alternatives (packed_resume_v2), recorded here for the first time:**
  - Development 415: +.003777 [−.023345, +.030313]. NP −.024986, pub +.032541. 33 rescues / 23 losses. Cost 1.196×. Not continued (`continuation_passes=false`).
  - Each arm's checkpoint was selected on the scoring queries: control EMA 7182, alternatives EMA 6156. At the matched final step, alternatives .1771 vs control .1839 (−.0068), so the sign depends on selection.
  - Pub gains also appear at zero ambiguity, against the ambiguity hypothesis.
- **fast_v3 failed its cost gate**, also first recorded here. Production training 1.5008×, while the ledger quoted only the resident 1.2556×. Ranking 3.1577×.

**C3 / learned generator** (B1 stays stopped):
- First-409 numbers reproduce: learned 93, edits 197, union 230, learned-only 33 (all in the pub pool, which is COCONUT/LOTUS structures, not PubChem; np 0/59).
- Learned-only is relative to B1's capped edits, not W1's pool. 24/33 are already W1 guided-pool rows (mean RR .545). 9 are absent from W1, worth .0055 headline weight (444 shards: 11/37, .0071).
- Merge ceiling: about +.003–.004 judge in the W1 world. Realistic net, after displacement: −.004 to +.003 headline. In B1's capped world the 33 would be worth about +.009–.013 headline.
- NEW24 is not independent of B1: 16/24 identities are in the first 409, at 128 draws / beam 32 against 4096 / 512. Its one new truth (qid 1860) is absent from W1.
- **DiffMS:** no head-to-head yet. The user permits an isolated comparison that states its data advantage, run from released weights. It is protocol-ready, not inference-ready. Released weights, data or candidates never enter competition models or submissions.

**Contract audit** (eval/training; none shown to corrupt a current result):
- The judge and stage-2 fit caches bind incomplete dependency closures.
- Folds are positional (`query_folds` on count/order). Verified: C's and A3's stage-1 and stage-2 tables cover the same 2,749 qids, so every qid keeps its fold.
- Initialiser loading accepts wrong split metadata.
- Forward schedules count planned rather than physical steps (1–2 steps in FCP).
- Generator checkpoints are selected without relatives.
- Midrank RR and expected-tie RR differ on ties.
- All corrections are prospective. History keeps its original definitions.

**Plan, ordered by decision value per cost** (revised after red-team):
1. **A3 production artifact** (about 25 CPU-min through short MLQ jobs): stage-1 seed picker on v3_mined8x, boosters `--model-out`, overlay.
   - Label it "judge-cleared against C, gate-incomplete" (C' unbuilt; e180 risk against C' about 50–55 %).
   - It is the default second final-submission slot. Submission needs user approval.
   - Pre-register its conditional public interval above, so the submission becomes a 15th calibration point rather than a verdict.
2. **Second-slot choice by expected improvement.** If the final score is the better of two selected submissions (Kaggle convention, not verified for this competition), a candidate's value is E[max(0, X − W1)], not P(X > W1).
   - Model the error covariance by pipeline distance from W1, with a selection correction for W1.
   - Report it next to the frozen gate, which keeps its definition. It applies to future candidates, never as a retroactive A3 verdict.
   - Optional, needs approval: a few composition probes, i.e. predictable perturbations of W1 whose LB difference depends on C1/C3/Z shares. These would pin down test composition, the judge's largest uncertainty.
3. **Selection-free readout of fragment alternatives:** score the three distinct packed checkpoints (control 7182, alternatives 6156 and 7182) on the fixed 1,248 outer lists (about 1,035 pub), then feed the W1 stacker. Inference only, short GPU block.
4. **DiffMS isolated readout** on truths absent from W1 and their headline weight, as soon as inference qualifies. Coverage holds .14–.16 weight, against +.013 for A3.
5. **Ranker complement discriminator** (forward_ranker_gap plan 1), with the red-team's fixes:
   - Gate trained on fold-4 OOF and read out on fold 1 only; heads verified out-of-fold.
   - Feature list pre-registered before any fit: disagreement, margins, acquisition consistency.
   - Kill if the one-sided 90 % AUC lower bound for "forward right where they disagree" is ≤ .5. Continue at ≥ +.01 with np and pub both ≥ 0. Anything between is inconclusive.
   - Also an observable env-confidence gate for U, since env is anti-informative on e180 near-isomers.
6. **Inverse 8-checkpoint ensemble at stage 2:** the frozen design (October23 (b)), only if 3 or 5 is positive.
7. **Prospective contracts:**
   - persisted qid → fold maps;
   - closure receipts for the judge and fit caches;
   - initialiser split binding;
   - physical-step schedules;
   - canonical expected-tie RR.
   - The proposed 30 % confirmation freeze is dropped: every query was already inspected, so it would cost about 1.2× paired power for no independence. Truly new data would have to come from allowed sources only (PubChem, COCONUT, LOTUS, competition data), so external spectral libraries are out. Novelty, instrument and spectra-count strata on every paired claim remain the practical guard.

