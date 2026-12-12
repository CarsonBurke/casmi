# STATE: the only working memory (advisor and lead)

Read this file on every resume, and nothing else by default. **Rewrite it in place, never append. Keep it under 80 lines.**
- When a queue item is done, delete it. Its trace is the commit.
- When a correction recurs, it becomes a Rule below. Cite the rule's number; don't re-explain it.
- Everything else (records, ideas, the long docs, transcripts, the advisor log) is a cold archive: search it with `casmi.records find`, never read it wholesale.
- Detail for queue items: docs/v13_vs_v30_detail_diff.md (§ numbers below).

## Objective and evidence

- Reference v13 .529 public. [Kaggle 59734098](experiments/2026-12-11_kaggle_v13-no-fwd5.md) accepted, score pending. [Visual guide](reports/solution-2026-12-11.html). [Loss map](solution-loss-map-2026-12-11.md) · [interactive atlas](reports/loss-atlas-2026-12-11.html) · [capability audit](v13-capability-audit-2026-12-11.md) · [release decision](release-audit-2026-12-11.md).
- [Validation](validation.md#working-comparison-for-v33) fixes .85 × 607 members + .15 × 238 masked mean RR@25. All 845 labels reached the historical v13 deployment refit. Both the original .80481 and measured-window .78051 reuse historical features. The [decision audit](experiments/2026-12-11_discovery_historical-exposure.md) is specific to offline evaluation. v32 .77032. [Direct](experiments/2026-12-11_discovery_choice.md) .78721 vs window +.00670 [−.01544,+.02642], .77812 leaving libraries out at the final fit. No independent winner.
- [Blind replay](experiments/2026-12-11_board_blind-replay.md) reproduced 1,012 v32 grades. Across 22 releases, held-family public RMSE .05286. [Odds calibration](experiments/2026-12-11_board_odds-transfer.md) .03431 exploratory. No basis for .01 resolution. [Cumulative screen](experiments/2026-12-11_board_cumulative-screen.md) took 118 contrasts from six nominal positives to zero. Preserve every attempt.
- [Accounting](experiments/2026-12-11_board_loss-atlas.md) assigns .13562/.21279 error to same-formula competition. Direct behind v13 on 141, ahead on 139. 125 losses with truth already retained. Masked NP 97 score .51214 vs fitted .76548. Masked Enveda 141 score .68769 vs .62424. [Widening inference](experiments/2026-12-11_discovery_shortlist.md) adds .00036. [Global source price](experiments/2026-12-11_board_channel-limit.md) oracle +.00078.
- [Blind assembly](experiments/2026-12-11_discovery_far-proposer.md) on 739 separate NP-like fold-1 development cases reaches 122 vs 79 shuffled, including 58/159 vs 29/159 absent from both inventories. GNPS only for those 159. No timsTOF coverage. Judge source transport separately.

## Current work

- [One-model direction and six checks](optimum-2026-12-12.md). Keep **Structure** as the controlled inverse. One network, original observations, 9,216 fingerprint and 1,024 learned coordinates. [Fit 38350](experiments/2026-12-12_discovery_adaptive-fit.md) → [38364](experiments/2026-12-12_discovery_adaptive-grade.md) .576972 RR@25, .456204 first, .868001 paid on 18,038 TRAIN development queries with supplied composition. No standalone inverse has shown a public gain.
- [Validation](validation.md#single-inverse-and-de-novo-search). 70,902 FIT / 18,038 receivers held apart by positive families, 424,020 / 106,004 scans. [5,003 receiver answers](experiments/2026-12-11_discovery_rotation-exposure.md) appeared as sampled negatives. The source roster already conditions on the known mass within 20 ppm. [Raw recovery](reports/opt-reach-2026-12-12.md) must start upstream. The 992-owner 35964 reserve including 215 misses remains ungraded.
- [38420](experiments/2026-12-12_discovery_join-grade.md) reciprocal exchange −.03434 combined. [38468](experiments/2026-12-12_discovery_mass-grade.md) allocation −.00837, local supervision −.01632, both −.01837. None replaces Structure. [Historical 845](experiments/2026-12-12_discovery_mass-live.md) native .18211 vs earlier active bits .30363 on selected lists. [Reweighting](reports/opt-structure-2026-12-12.md) cannot close that gap.
- [38485 depth bound](experiments/2026-12-12_discovery_read-depth.md). At 128 candidates, a perfect conditional reader reaches .93414. To reach .90 it must capture 90.4% of this available gain. [Objective audit](reports/opt-objective-2026-12-12.md) estimates +.31544 by oracle correction of all unlabelled rivals, +.01468 for measured rivals. These opportunities overlap.
- [38424](experiments/2026-12-12_discovery_join-decisions.md) one-checkpoint generation on 446 absent reaches 260, pays 183, first 36. Raw union displaces .37713 indexed RR on 1,024 controls. [38465](reports/opt-decision-2026-12-12.md) even ideal interleaving of existing orders buys .00448 at TRAIN prevalence. [38476](reports/opt-writer-2026-12-12.md) 16 selected attachment hypotheses retain a correct end on 314, including 72 missing from the whole proposed list.
- Proposed replacement keeps [joint ion observations](reports/opt-ions-2026-12-12.md) through sparse site interactions, completes a partial graph, and fits one probability per distinct key plus a miss on live family-disjoint search. [Prior physical reasoning](protenix-review-2026-12-11.md). Code for [root selection](../src/casmi/inverse/terminal_start.py) and [smoothed RR](../src/casmi/inverse/posterior_award.py) is tested separately. Integrated projection .595 supplied, .220 historical fixed rivals. These are hypotheses.
- [Production parity](experiments/2026-12-11_discovery_live-replay.md) restored dropped retrieval calibration, changing 39/375 memberships. 15/16 passed with supplied Forward. One candidate lacked valid evidence. Validate raw input through final ordered CSV, including real Forward and full candidate policy. [V34/V35 historical reproduction](reports/current-replay-2026-12-11.md) and [decision on release](release-audit-2026-12-11.md).

## Rules (each one was a repeated correction)
1. Every result reports paired family-cluster bootstrap CIs on **all** of np250, np_lowlit, np_highlit, heavy550, pub, e180 and c3, never a chosen subset.
2. Register the prediction before the result.
3. Channel inputs are OOF at the model's fold; the in-sample/OOS margin ratio must be ≤ 1.2.
4. Serve == eval: top-25 overlap ≥ .99 on every slice.
5. A new feature must pass an AUC check (truth vs decoy, seeds masked vs unmasked) + permuted/same-precursor swap AUROC ≤ .52 before use.
6. Judge against v13 per cell (`BoardClassMix_v13cond` + `v13_C2(zp)` primary). H1/H2 never decide.
7. No final-selection talk, no LB hacks, no fusion with public notebooks.
8. No marginal-first sequencing: build the full version, then ablate. A ~.007 gain is not news.
9. Never hardcode thresholds/windows/gates when a learned function or continuous input works; cover true hyperparameters in the Rule-8 ablation batch.
