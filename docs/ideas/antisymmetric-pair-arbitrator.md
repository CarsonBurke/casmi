---
idea: antisymmetric-pair-arbitrator
title: Antisymmetric pairwise arbitrator between finalists
status: building
since: 2026-11-27
pitch: judge two same-formula finalists jointly on what differs between them, the atoms unique to each against the peaks neither cut tree explains, a pair interaction that no pointwise scorer can express
topics: neural-ranker, architecture, shortcut-leakage
---

# Antisymmetric pairwise arbitrator between finalists

## Claim

The shortlist losses concentrate in the top 5. In the frozen-frontier autopsy, all four heads missed the top 5 on
120 shared queries, and 117 of them had a same-formula consensus blocker ([record](../experiments/2026-11-26_codex-frontier-autopsy_frozen-frontier.md),
NP500 29/29, W1 55/57, H1 33/34). A pointwise scorer compares each candidate with the spectrum separately. The
question that decides those queries is which of two finalists the spectrum prefers, and the answer lives in their
difference: the atoms and neighbourhoods unique to each, read against the peaks one explains and the other does not.
A pairwise head reads exactly that, with cross-attention between the pair's difference masks and the spectrum's
unexplained and differential peaks. It expresses interactions a pointwise score f(i) - f(j) cannot.

Antisymmetry, A(i, j, S) = -A(j, i, S), makes the pair's order irrelevant, but it does not by itself exclude a
structure prior: f(i) - f(j) is antisymmetric for any pointwise prior f. Keeping the prior out takes the spectrum
gating the difference, e.g. A built from terms that vanish when S is replaced by an uninformative spectrum, checked
by the table-permutation gate.

## Attempts

### 2026-11-27: IsoDiff (codex worker cf589904, `.worktrees/e2e-v10-4`)

Assigned; nothing committed. The work now continues as SpecWorld module 3 (ComplexJudge).

Failure locus: pending

### 2026-11-27: ComplexJudge v1 IsoDiff head (codex worker 3c2ff9b2, 22f59711, mlq 28030/28044)

Exact antisymmetry `A = -A^T` and Top-16 WL subgraph-diff cross-attention ran cleanly at `9.43 ms` CUDA and held
`table_perm = .0649`, lifting overall `ComplexJudge` over frozen `physics-v1` on all three panels (`NP500 .3163 ->
.3206`, `W1 .0631 -> .0658`, `H1 .0487 -> .0533`), but `IsoDiff` itself stayed dormant (`median_max_isodiff .004-.011`
vs Stage-A span `1.88-4.07`; `isodiff_delta` ~`0.0000`, [record](../experiments/2026-11-27_specworld_judge-v1.md)).

Failure locus: objective (no direct auxiliary pairwise ranking loss on `diff_matrix`, plus frozen weak `physics-v1`
inputs starved the pairwise residual gradient)


### 2026-12-03: `IsoDiff-v2` Differential Top-8 Finalist Arbitrator + Dual-Polarity / Multi-CE Self-Consistency (`.worktrees/isodiff-v2-finalist`, `mlq 31977/32013/32085/32091/32149/32150`)

Solved ComplexJudge v1's dormant-logit failure by replacing weak `physics-v1` inputs and absent pairwise supervision with frozen `Forward-v5-10xData-ZeroCE` (`SpecDenoise ABC` + `LatentCEEstimator`), exact GPU pairwise multiset WL structural difference masks (`r = 0..3`, zero RDKit) cross-attending to consensus-subtracted differential observed peaks and multiplicity-normalized predicted-but-absent ions, explicit dual-polarity (`+` vs `-` balanced z-margins & concordance) and multi-CE (`low/mid/high`) consistency, exact algebraic antisymmetry (`A = g_spec * C * tanh((f_ij - f_ji)/C)`, zero-spectrum vanishing `0.0`), and direct RR-weighted pairwise BCE/margin + Top-8 listwise CE + reciprocal measured-partner flips + adversarial same-formula foreign-spectrum null controls on strictly V4-clean `WIDTH=8` slates (`228,428` trainable params, `914 KB` checkpoints in `runs/isodiff_v2/epoch{1,2,3}_v4clean.pt`; [record](../experiments/2026-12-03_isodiff_v2-top8-arbitrator.md)).

- **Standalone Top-8 vs frozen `Forward-v5-10xData-ZeroCE`:** `H1 +0.0390 AUC / +0.0299 MRR@8` (`0.7005 -> 0.7395`), `NP500 +0.0482 MRR@8` (`NP500` dual-polarity `+0.0764..+0.0958 MRR@8`, `[M+Na]+ +0.0278 AUC`), `W1 EnvNP +0.0276 AUC / +0.0469 MRR@8`, `W1 C3 +0.0200 AUC / +0.0400 MRR@8`.
- **1-DOF `gate_weighted` Top-8 arbitration on `v11-Unify` (`alpha = 0.50` unanimous in 5-fold family-grouped OOF on `W1`, zero-shot on `H1`/`NP500`):**
  - `epoch1_v4clean.pt` (peak held V4 `delta` MRR `0.97829`): `W1 ALL +0.00403* SIG`, `W1 C3 +0.01259* SIG (+2.51 pp T5->T1, 31:9)`, `H1 +0.01311 (+2.78 pp T5->T1, 4:1; alpha=0.25 raw +0.01389* SIG 11:1)`, `W1 EnvNP +0.00000`, `W1 C2 -0.00148`, `NP500 -0.00283`; SwapGuard `0.09309 / rho 0.1300` PASS (standalone `med_rho = 0.0000`, `H1` mass-matched foreign retention `1.18%`).
  - `epoch3_v4clean.pt` (lowest held V4 list loss `0.10947`): `W1 ALL +0.00504* SIG`, `W1 C3 +0.01580* SIG (+3.20 pp T5->T1, 38:10)`, `W1 C2 -0.00182`, `H1 +0.00640`, `NP500 -0.00460`; SwapGuard `0.09309 / rho 0.1251` PASS.
- **Serving contract:** Micro-batched `IsoDiffV2Scorer.score_bags` runs `500q` (`13,901` unordered pairs) in `25.32 s` on RTX 5090 (`0.422 min` projected on `2×T4` for `400q <= 1.0 min`) at `1.822 GiB` peak FP16 VRAM (`+0.462 GiB` over `Forward-v5 <= 0.50 GiB`).

Failure locus: comparison (post-hoc additive injection onto `v11_score` slightly drags high-analog-base-rate `NP500` `-0.0028` Ep1 / `-0.0046` Ep3 because `v11` already weights `Forward-v5` and `SpecUni v29 RAG`; epochs 2–3 also slightly overfit V4 in-distribution `W1 C3` at the expense of OOD `H1`/`NP500`, `SG med_rho 0.000 -> 0.107`; ready for direct integration as a first-class feature inside `v12-Unify`'s regime-aware ranker)

### 2026-12-04: `IsoDiff-v3` Anchored Latent-CE + Dual-Backbone (`Forward-v5 + Forward-v4.5`) + 50% Bag-Level CE-Dropout + Hard-Rival Curriculum (`.worktrees/isodiff-v3-latentce`, `mlq 32297/32300/32326/32355/32362`)

Directly fixed `IsoDiff-v2`'s three diagnosed failure modes without touching `isodiff_v2` or its checkpoints: (1) trunk-once 4-grid Anchored Latent-CE (`(15, 30, 45, 65) eV`, exact FP64 permutation-invariant `q_s(e)` on GPU) driving `22-d` Zero-CE-safe scan & multi-CE consistency features plus 50% bag-level CE-dropout before both backbones; (2) frozen `Forward-v4.5-Hybrid-DAG` reusing `Forward-v5`'s `compact_match` (`pre_match`) for dual-backbone peak/scan consensus and disagreement; (3) hard-rival V4 slates (`above_truth` blockers + up to 4 `writer`/`edit` near-isomers dropping starting held `Forward-v5 LCE` MRR from `0.973 -> 0.8815` / `0.8740` under `0%-CE`), `231,023` trainable params, promoted `epoch1.pt` (`best.pt` on V4 held) to `runs/isodiff_v3/v3-latentce/best.pt` (`925 KB`; [record](../experiments/2026-12-04_isodiff_v3-latentce.md)).

- **Standalone Top-8 vs `Forward-v5` and `IsoDiff-v2 Ep1`:** `W1 ALL 0.6483` (`+0.0455` vs v2, `+0.0709` vs Fwd5), `W1 EnvNP 0.5403` (`+0.0393` vs v2, `+0.0862` vs Fwd5), `W1 C3 0.6649` (`+0.0426` vs v2, `+0.0799` vs Fwd5), `W1 0%-CE 0.5976` (`+0.0655` vs Fwd5; Ep2 `0.6074`), `NP500 ALL 0.4995` (`+0.0153` vs v2; Ep2 `0.5172`, `0%-CE 0.4893`, `Dual-Pol 0.5674`), `NP500 [M+Na]+ 0.4832` (`+0.0284` vs v2; Ep2 `0.4888`), `H1 iso_score 0.5702` (vs v2 `0.5691`; `iso_delta 0.5501` trailed v2 because `Forward-v4.5` drops to `0.4855` on `0%-CE` Orbitrap).
- **Within-channel (`channel_factored=True`) on exported `v12-Grand` (`configs/v12_grand_bundle.json`, strict 5-fold family OOF W1 + zero-shot H1/NP500/SG):** First IsoDiff model accepted unanimously in `v12-Grand` OOF (`fold_alphas = [0.35]*5` vs `IsoDiff-v2 Ep1` rejected `full_a=0.00`, `BMG -0.00062`): **`BMG 0.77681 (+0.00053, p=0.888, +0.00115 vs v2)`**, **`W1 ALL +0.00180* SIG (49:26)`**, **`W1 C3 +0.00403* SIG (38:13, hd 3:0)`**, **`W1 C2 +0.00075`**, **`W1 0%-CE +0.00108 (11:7; a=0.15 +0.00127* SIG 6:0)`**, **`W1 EnvNP -0.00010 (0:1)`**, **`H1 +0.00280* SIG (6:0, 0 losses)`**, `NP500 -0.00105 (1:3)`, **SwapGuard PASS (`0.0950 / 0.1414`, Ep2 standalone `med_rho = 0.0000`, `0.0%` mass-matched foreign retention across H1/NP500/EnvNP)**, **`1.713–1.875 GiB` FP16 VRAM (`<= 2.5 GiB` T4-safe)**.

Failure locus: inputs & integration (`Forward-v4.5` lacks Zero-CE training and drops `-0.0695` behind `Forward-v5 LCE` on `0%-CE` Orbitrap `H1`, limiting standalone `H1 iso_delta`; post-hoc `c1_min_prob=0.80` leaves `84%` of `W1 C1` library-match queries unprotected, causing `W1 C1 -0.00429 (0:3)` and `NP500 -0.00105 (1:3)` drag — wiring `IsoDiff-v3` directly into `Arm1WithinFormulaModel` / gating `v4.5` on `0%-CE` Orbitrap addresses both)
