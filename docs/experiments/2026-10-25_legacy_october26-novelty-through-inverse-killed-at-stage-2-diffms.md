---
date: 2026-10-25
line: legacy
arm: october26-novelty-through-inverse-killed-at-stage-2-diffms
status: legacy
result: novelty-through-inverse (sim pretrain then mined8x) killed at stage 2: P -.0097 [-.0246,+.0034], judge -.008; released DiffMS on W1-absent pub truths 0/26 top-10 (capped and uncapped); gated fusion closed -.0055 [-.0152,+.0012]
topics: inverse, generation, c3-absent-truth
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6338 at b2b89c7b
---
### October26: novelty-through-inverse KILLED at stage 2; DiffMS W1-absent low value; gated fusion closed (MLQ, measured)

**Novelty inverse (sim-only pretrain → mined8x fine-tune, ARM): KILL by K1** (`data/tmp/novelty_inverse_20261025/RESULT.md`).
- Stage-2 novel np+pub contribution P, ARM − A3r (control inverse rescored, same rows, folds and seeds) = −.0097 [−.0246, +.0034]. K1 needs P > +.003.
- Headline −.0090 [−.0230, +.0045]; judge −.008 (P(>0) .11). np C2 did not fall (K2 not fired). The prediction was P +.004 [80 %: −.004, +.013].
- The standalone inverse did improve on novel truths, as predicted. Across all same-formula rows: np+pub novel +.027 [−.006, +.058], pub novel +.040 [+.011, +.069]. Stage 2 did not pass it through:
  - pub novel −.026 (contribution −.012); pub C2 −.030 [−.061, −.003].
  - pub C2 unweighted is +.003, with 140 queries up and 114 down, so the weighted loss sits in a few heavy queries.
- Reading (inference): the simulator already reaches stage 2 through FWD_U and READOUT, so a sim-derived inverse gain is largely redundant there.
- Shortlist selection sensitivity: best.pt +.036, last.pt −.015.
- Reproducibility of the reference: s2_bag's internal mean-of-8 headline for A3r vs A3's stored bag is .5679 vs .5649, about .003. That is well inside the .013 gap to the K1 line.
- Recovery and execution:
  - Fine-tune 14934 was lost to an mlqd restart (21:34:08 UTC); it was rerun once from the completed pretraining checkpoint.
  - Stage B was split into bounded MLQ CPU jobs (readouts; one bag per job; judge + stage 2 + decision). Measured peaks: bags 17.3 and 18.0 GB, judge 7.4 GB, stage-2 readout 5.9 GB.
  - GPU: 27 + 31 + 15 min. The ctl' reproduction arm was not run; it is only needed for CONTINUE.
- The refreshed-mining follow-up does not run.

**DiffMS (released, data-advantaged, quarantined) on a preregistered W1-absent sample: LOW VALUE** (`data/tmp/diffms_compare_20261024/w1absent/RESULT.md`).
- Decision set (pub truths not in NPLIB1 train/val): 0 top-10 and 0 any-of-100 hits, 0/26 preregistered (24 runnable plus 2 charged precursors counted as unsupported, AMENDMENT_3). The 90 % upper bound is .109.
- Full pub set: 1 top-10 hit out of 30, and its truth is in DiffMS's own NPLIB1 and MSG training data (memorisation, inferred). e180 0/32.
- Six parts took about 52 GPU-min. The red-team found no blocker; the MSG constants' positive control was marginal, so that probe is uninformative.
- Action: deprioritise allowed-data DiffMS retraining; no further blocks. The earlier block16 diagnostic (12/16 supported, MRR@25 .0625 vs W1 .3552, its single W1-absent query not rescued) also stopped there by its prospective rule.
- **Correction (independent audit, same day): this applies to the capped sampler only, and the action is suspended.**
  - The runtime used the pinned config's `max_peaks: 10`. Upstream added that cap in 247f1c2 (2026-10-21, for ScaledMIST). Paper-era configs had none, and the featurizer default is `None`.
  - The cap clipped 54/63 runnable W1-absent trees. The training-era NPLIB1 test trees have a median of 42.5 peaks; the cap keeps 38 %.
  - Our tree builder reproduces the export's training-era trees exactly (40/40; `fidelity_20261026/preproc_parity.json`).
  - The instrument string is not a confound: the encoder runs with `embed_instrument=False`.
  - Next is a frozen paired positive control (`fidelity_20261026/DESIGN.md`): 24 NPLIB1 test spectra, uncapped vs capped, same seeds. It passes if uncapped top-10 ≥ 2/24; the paper reports 15.44 %.
  - Only on a pass does an uncapped rerun of the decision set follow, under the same thresholds.
  - Red-team blocker fixed before submission: truth keys are now `metric_key`, as the scorer uses (1/24 differed from the raw InChIKey14). Also still open: until 2026-03 upstream added the boolean padding mask to the attention logits, so batch-1 inference is not the training-era encoder computation even with identical inputs. Submitted as MLQ 15026 (~45 GPU-min); nothing is chained after it.
  - **Positive control result: PASS, cap effect not shown** (`fidelity_20261026/RESULT.md`).
    - Uncapped top-10 3/24 (paper 15.44 %; 90 % CI 3.5–29 %), with 1 top-1. Capped scored the same 3 queries at ranks 1/1, 4/3, 10/10, although 19/24 trees were clipped.
    - Valid samples ~60/100 in both arms, close to W1-absent pub's 0.56.
    - So the runtime reproduces released DiffMS within this resolution. On in-distribution spectra the cap loses little (inferred, n = 24).
    - The direct test, the decision set uncapped with the same thresholds, is `w1absent/AMENDMENT_4.md`, MLQ 15038, prediction LOW VALUE (P ~.8). 31.7 min wall.
  - **AMENDMENT_4 result (MLQ 15038, 39.7 min): LOW VALUE uncapped.**
    - 0/26 top-10 and 0 any-of-100. Valid .55, exact-formula .17.
    - All 8 cap-unclipped queries reproduced their capped samples bit for bit; uncapped − capped is 0.
    - The capped-only qualifier is lifted. The verdict holds for released DiffMS at 100 draws, and deprioritising allowed-data DiffMS retraining is reinstated.
    - Open: larger budgets, the pre-2026-03 attention mask.
  - A3 release (`data/tmp/a3_artifact_20261025/RELEASE_ASSESSMENT_20261026.md`): A3 has never been submitted. 14787 stays held. Remaining cost is ~20–30 CPU-min plus 15–60 GPU-min. A fail-closed parity patch has been proposed but not applied, because 14788 runs the swallowing checks by path.
  - No fair v13 comparison exists either way: v13 uses 4096 draws + a 512 beam with context, against 100 context-free draws.

**Novelty-gated fusion of the inverse/forward scores into A3: CLOSE** (`data/tmp/gated_fusion_20261025/REPORT.md`, CPU on cached tables).
- Preregistered cross-fitted gated arm: −.0055 [−.0152, +.0012]; gated − ungated −.0047. One query (252) alone accounts for −.0054.
- The query-novelty proxy works (AUC .86), but in-sample no gate gains more than +.0009, label-oracle gates included.
- Exploratory, not decision-bearing: a slightly larger joint_mean weight moves more queries up than any of 30 within-query permutations. On the headline, though, 2 of 30 permutations reach it, so it is not distinguishable from selection.

**Repair round (`data/tmp/repair_top_20261025`): pre-data amendment RA1** (`amendment_RA1.json`).
- A3's fit 0 refit with all LightGBM row seeds changed (1–3) scored .5538 / .5527 / .5587, against .5624 for the stored seed-0 fit, so the seed-0 reference looked about .0055 high.
- The red-team then found that R's fit 0 is not a fully fresh draw. Every fit passes seed 0, and the feature_fraction subset stream derived from it is independent of the data (checked on LightGBM 4.7.0 toys), so R shares A3 fit 0's feature subsets. Only the row-indexed draws are fresh for R.
- Stage A's reference is therefore the mean of A3's stored fit 0 and three matched refits that change only bagging_seed and data_random_seed. That reference was fixed before those refits ran. Thresholds are unchanged, and the full-reseed and seed-0 contrasts are reported as descriptive.
- The bag contrast is specified as per-fit seeds k in both arms (reference A3'); it is implemented and reviewed only if Stage A continues.
- Every job re-verifies 236 hashed inputs when it starts and waits for host memory headroom before large scopes.
- Submitted 03:24 UTC as 01–05 (MLQ 15013–15017) plus the matched control 15018, then Stage A (15019) after both. Nothing after Stage A is queued.


