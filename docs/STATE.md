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

- Target .65–.70 **public** with one model. No conversion from supplied-composition or historical RR. [Optimum and six falsifiers](optimum-2026-12-12.md). [Validation](validation.md#single-inverse-and-de-novo-search) takes precedence. The 992-owner 35964 reserve including 215 misses remains unopened.
- [Structure](experiments/2026-12-12_discovery_adaptive-grade.md) is the cheap indexable projection. 70,902 FIT / 18,038 held-family development owners. [38539](experiments/2026-12-12_discovery_rel-issue.md) real family-excluded retrieval for every FIT owner. Supplied-composition receiver .576972 RR, 16,850/18,038 correct in 128, 446 absent, 742 pruned. [5,003 receiver structures](experiments/2026-12-11_discovery_rotation-exposure.md) were unlabelled search negatives. Current answers are development data.
- [38684](experiments/2026-12-12_discovery_transfer-grade.md) calibrated site errors on independent families, .64148 [+ .05718,+.07184 vs Structure] supplied, .59111 without catalogue attributes. On 845 exposed historical menus .45932 vs .18211, driven by attributes, masked C3 .26400→.19016. 449 matched disjoint isomer exchanges favor the right direction 84.86%. [Current model and open risks](experiments/2026-12-12_discovery_transfer-residual.md).
- [38852/3](experiments/2026-12-12_discovery_cleavage-reader.md) single-model point process on physical bond cuts, .70374 vs transfer .59111 (+.11263 [.10551,.11975]) supplied, joint .74570, historical joint .51083 vs .45932. 2,375/2,490 recovered firsts evict different-coverage rivals, equal-support historical AUC .638→.644. [38813](experiments/2026-12-12_discovery_observed-bundle.md) portable raw transfer predecessor matched 10,000/10,000 positions on local rehearsal. No hosted test yet.
- [38570](experiments/2026-12-12_discovery_rel-reader.md) flexible neural site reader .46965, displaced 3,148 correct leaders. [38590](experiments/2026-12-12_discovery_rel-switch.md) site disruption changes graph preferences without establishing specific ion pairing. [38579](experiments/2026-12-12_discovery_rel-collision.md) exact codes force only one tie. Learn from [physical cut events](experiments/2026-12-12_discovery_ion-bridge.md).
- [38553](experiments/2026-12-12_discovery_rel-completion.md) reaches 279/446 vs 260, missing RR .12474 vs .15334. [38595](experiments/2026-12-12_discovery_rel-completion-density.md) likelihood of joined endpoints .18659 on original writer, but raw union displaces indexed answers. [38801](experiments/2026-12-12_discovery_rel-source-calibration.md) cross-family calibrated odds +.00068 [.00021,.00116] net at 446/18,038, +.00861 at illustrative .15. Transport to raw unverified.
- [Precursor selection](reports/opt-reach-2026-12-12.md). The 18,038 condition on known mass within 20 ppm, so use upstream raw acquisitions. [38739](experiments/2026-12-12_discovery_observed-issue.md) raw evidence .37719 vs .29096 on 1,438. [38771/2](experiments/2026-12-12_discovery_observed-transfer.md) joint cross .52844 [.12385,.17865 gain], .6508 E180 and .5022 on 38 NP, only 1,072/1,438 retained in 128. Visible 400 are a rehearsal set with markedly different catalogue attributes. [Prior raw risks](release-audit-2026-12-11.md). Never use historical mixed menus as production gains.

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
