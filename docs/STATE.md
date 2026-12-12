# STATE: the only working memory (advisor and lead)

Read this file on every resume, and nothing else by default. **Rewrite it in place, never append. Keep it under 80 lines.**
- When a queue item is done, delete it. Its trace is the commit.
- When a correction recurs, it becomes a Rule below. Cite the rule's number; don't re-explain it.
- Everything else (records, ideas, the long docs, transcripts, the advisor log) is a cold archive: search it with `casmi.records find`, never read it wholesale.
- Detail for queue items: docs/v13_vs_v30_detail_diff.md (§ numbers below).

## Objective and evidence

- Keep v13 .529 public as the reference. No new submission. [Loss map](solution-loss-map-2026-12-11.md) · [interactive atlas](reports/loss-atlas-2026-12-11.html) · [capability audit](v13-capability-audit-2026-12-11.md) · [release decision](release-audit-2026-12-11.md).
- [Validation](validation.md#working-comparison-for-v33) fixes .85 × 607 members + .15 × 238 masked mean RR@25. All 845 labels reached the historical v13 deployment refit. Both the original .80481 and measured-window .78051 reuse historical features. The [decision audit](experiments/2026-12-11_discovery_historical-exposure.md) is specific to offline evaluation. v32 .77032. [Direct](experiments/2026-12-11_discovery_choice.md) .78721 vs window +.00670 [−.01544,+.02642], .77812 leaving libraries out at the final fit. No independent winner.
- [Blind replay](experiments/2026-12-11_board_blind-replay.md) reproduced 1,012 v32 grades. Across 22 releases, held-family public RMSE .05286. [Odds calibration](experiments/2026-12-11_board_odds-transfer.md) .03431 exploratory. No basis for .01 resolution. [Cumulative screen](experiments/2026-12-11_board_cumulative-screen.md) took 118 contrasts from six nominal positives to zero. Preserve every attempt.
- [Accounting](experiments/2026-12-11_board_loss-atlas.md) assigns .13562/.21279 error to same-formula competition. Direct behind v13 on 141, ahead on 139. 125 losses with truth already retained. Masked NP 97 score .51214 vs fitted .76548. Masked Enveda 141 score .68769 vs .62424. [Widening inference](experiments/2026-12-11_discovery_shortlist.md) adds .00036. [Global source price](experiments/2026-12-11_board_channel-limit.md) oracle +.00078.
- [Blind assembly](experiments/2026-12-11_discovery_far-proposer.md) on 739 separate NP-like fold-1 development cases reaches 122 vs 79 shuffled, including 58/159 vs 29/159 absent from both inventories. GNPS only for those 159. No timsTOF coverage. Judge source transport separately.

## Current work

- [Arm A](experiments/2026-12-11_v33_joint-forward-pairformer-factorial.md) ended. 35964 step 3350 EMA .6978 on 2,951 retained K128 development owners. Failed numerical parity, swap .545/.623, rival bias −.1571 nats. No best.pt. Follow-ons 36240/36241 cancelled unstarted. The 992-owner reserve including 215 misses remains ungraded. Never repurpose the original pair declaration. Pinned tree 15e36b13b and 35964 last.pt are diagnostic references.
- [Staging](experiments/2026-12-11_v33_release-gates.md) rejected the actual checkpoint without writing. [Matched K-grad](experiments/2026-12-11_v33_matched-k-grad-numerics.md) removed all observed forward differences on two bags. No evidence this fixes the other gates. [Reciprocal test](experiments/2026-12-11_v33_reciprocal-score.md) physical direction 31/35 but 22/35 both winners. Catalogue source alone .6569 under historical swaps.
- [Raw masked inputs](experiments/2026-12-11_v33_masked-policy.md) verified 845 queries, 2,053 scans. Global removal of 264 catalogue rows, 104 prior rows and 6,274 spectra leaves 46/48 C1 references. Keep all owners. 35895 epoch zero top-25 overlap .9853 same-slate, .540 raw under differing proposal policies. v32 .687. Trained raw replay on each group still required.
- Priority comparisons are decision quality at changed edit sites, catalogue vs generated under independent fit, structurally separate generation, and a fresh common full-slate policy. [A1 counts](experiments/2026-12-11_v33_a1-context.md), [fresh observations](experiments/2026-12-11_v33_fresh-observations.md), [augmentation](experiments/2026-12-11_v33_augment-acquisitions.md), [peak allocation](experiments/2026-12-11_v33_measured-first.md), [outside](experiments/2026-12-11_v33_outside-mass.md), [exchange](experiments/2026-12-11_v33_paired-exchange.md) and source odds are explicit interventions. No joint gain claimed.
- The [old training export](experiments/2026-12-11_v33_training-slates.md) sampled 4.57% GPU busy. Isolated improvements include 5.72× Pass-1 pack and 2.56× database retrieval. Measure combined cost before full training. Frozen state must include the whole slate and unchanged Forward.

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
