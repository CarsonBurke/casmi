---
date: 2026-12-11
line: v33
arm: joint-forward-pairformer-factorial
status: stopped
topics: architecture, forward-model, neural-ranker, analogs, shortcut-leakage, training-recipe
result: "35964 final EMA .6978 MRR@25 on 2,951 retained K128 dev owners. Failed hybrid numerics, swap .545/.623 and rival bias −.1571. No qualified pair or confirmation."
---

## 2026-12-11: joint-forward-pairformer-factorial (v33)

### Question & Motivation
Does removing the frozen hand-off between `Forward-v10` and `BilateralPairformerV33` — running `Forward-v10` LIVE inside `BilateralPairformerV33` with end-to-end gradients through differentiable `(peak_ll, p_pred, 6-ch attrib)` AND posterior-weighted fragment states `h_post(c,p) = sum_f P(f|c,p) * proj(h_frag(c,f))` — break the same-formula positional-isomer ceiling on `eval_1012_v13cond`?

### Exact 3-Arm Factorial + Detached Baseline (All Evaluated on Common Held-Out `eval_1012_v13cond` with Paired Family-Cluster 95% CIs)
1. **Arm D (Detached Baseline):** Frozen `Forward-v10` 2-fold OOF (`35758` + `35812`) + `BilateralPairformerV33` (`E-v33-v1`, `P_obs ∪ P_pred_absent`, `M=8` pure-similarity `reflib_v2` `q_unif` templates, dual-stream context-gated head, NorMuon/WSD/EMA).
2. **Arm A (Strictly OOS-Pretrained Joint):** Initialized from `runs/forward_v10_oof2fold/full/foldA/stage1/ema_best.pt` (trained strictly on folds `{2, 3}`, `0` overlap with `{0, 1}`), trained end-to-end strictly on **fold-1** `JointBagSpec` bags (100% OOS for Forward, NO `--allow-in-sample-forward-train`), validated on **fold-0** + `eval_1012_v13cond`.
3. **Arm B' (Full-Data Pretrained Joint, Matched Fold-1 Data & Steps):** Initialized from `35815` (`runs/forward_v10_alldata/stage1/ema_best.pt`, 100% clean spectra, `eval_1012` + `extra_2148` + H2 explicitly excluded), trained end-to-end on the **EXACT SAME fold-1 bags and steps** as Arm A (`--allow-in-sample-forward-train`). **Arm A vs Arm B'** isolates whether in-sample Forward pretraining causes over-trust!
4. **Arm B (Full-Data Pretrained Joint, Full Folds `{1, 2, 3}`):** Same `35815` init, trained on all folds `{1, 2, 3}` (3x joint data; plus scaling to `105k` with `pt80k` if positive). **Arm B vs Arm B'** isolates joint data scaling.
5. **Ablation Axes (Rule 8 / Rule 9):** `w_l2sp ∈ {1.0, 2.0, 10.0}` (decoupled decay toward pretrain anchor), `w_aux_nll ∈ {0.0, 0.1}`, `K_grad ∈ {16, 32}`, `frag_post_dim ∈ {0, 32}`, `context_mode ∈ {dual_stream, context_in_trunk, posthoc_pi_only}`, `--freeze-forward` (exact apples-to-apples detached comparison).

### Pre-Registered Predictions (Rule 2, Anchored to `v31_anchor (35660) = 0.7336 BCM_v13cond <-> LB 0.494`, `v32_zeroshot = 0.7590 BCM_v13cond <-> LB ~0.515`)
- **Arm D (Detached `E-v33-v1` with `Forward-v10` + `P_pred_absent` + `M=8` `q_unif` templates):**
  - Predicted `BoardClassMix_v13cond`: **`0.785–0.805`** (`+0.026–0.046` vs `v32_zeroshot`), `v13_C2(zp)`: **`+0.030–0.050`**, projected LB **`0.535–0.555`**.
- **Arm A / B' / B (`JointForwardPairformerV33` with live `h_post(c,p)` + end-to-end Forward gradients):**
  - Predicted `BoardClassMix_v13cond`: **`0.810–0.840`** (`+0.020–0.035` over Detached Arm D), `v13_C2(zp)`: **`+0.025–0.045`** over Detached Arm D, projected LB **`0.560–0.595`** on 25.5k bags (scaling toward **`0.62–0.70+`** with 105k union bags + context tokens + 1-step recycling).
- **Mandatory Gates (Fail-Closed, Block `best.pt` & Panel Eval Exit 2 on Failure/Vacuous):**
  - `k_grad_numerics_parity`: `max_abs_diff == 0.0`, `hybrid_max_abs_diff == 0.0`, `pre_sub_max_rel_diff <= 1e-3`, `k_grad_probe_auroc <= 0.52`.
  - `joint_same_formula_swap` (`ll_phys` AND `ll_total` with DB priors cleared & `c1_*` permuted): AUROC `<= 0.52` (bootstrap 95% CI reported).
  - `train_truth_rival_bias` (merging Forward pretrain truths + joint train truths): `|bias| <= 0.15` nats, non-vacuous.
  - All 7 Rule-1 cells (`np250, np_lowlit, np_highlit, heavy550_notwin, pub, e180, c3`) + `cho_only` + `v13_C2(zp)` + per-route C3-truth MRR reported with paired family-cluster bootstrap 95% CIs.

### Analytic Compute & Memory Budget (RTX 5090, 32 GiB VRAM)
- **Code:** `.worktrees/v33-joint-e2e` (`feat/v33-joint-e2e`, `8db1b0bb` + `34d6704f` + A/B/C patch; `43/43` unit tests).
- **Pre-launch GPU BF16 smoke check:** 200 steps on fold-1 real `JointBagSpec` bags (`~1 min` GPU, verifies scale-aware pre-sub parity under real BF16 + `K_grad=32 / K_total=128` VRAM).
- **Predicted Training Cost (`B=2, accum=4, K_grad=32, K_total=128`):**
  - Analytic VRAM: `~4–10 GiB` peak (`--vram 18`, `--mem 12G`), `~28–42 ms/bag` -> fold-1 (`~5.5k` retained bags) = **`~3–4 min/epoch` (`~15–20 min` for 5 epochs)**; folds `{1,2,3}` (`~16.5k` bags) = **`~10–12 min/epoch` (`~30–36 min` for 3 epochs)**.
- **Predicted Serve Cost (`eval()`, `no_grad`, `K_total=128`):** `~12–18 ms/bag` on RTX 5090, `~30–45 ms/bag` on `2xT4` (`< 1 min` for 1,000 test bags).

### 2026-12-11 Addendum (Independent Reviews `docs/solution-review-2026-12-11.md` & `docs/protenix-review-2026-12-11.md`)
Adopted five experimental sharpenings (code committed in `.worktrees/v33-joint-e2e` `a712f05b` + `e35da79a`):
1. **Primary Gradient-Attribution Contrast:** **Arm A-live** vs **Arm A-frozen** (`--freeze-forward`, identical `foldA/s1` init, fold-1 bags, `h_post(c,p)`, templates, steps, scoring path). Separate **Arm A-no-hpost** (`--frag-post-dim 0`) isolates `h_post(c,p)` information value. Detached Arm D stays as the 2-fold OOF reference.
2. **Equal-Volume Overlap Contrast (Zero Extra Pretrain GPU):** **Arm A (`foldA/s1`, 50% = folds `{2,3}`, OOS on fold-1)** vs **Arm A-is50 (`foldB/s1`, 50% = folds `{0,1}`, IN-SAMPLE on fold-1)** on identical fold-1 bags & steps, both evaluated on common clean `eval_1012_v13cond` (excluded from both). **Arm B vs Arm B'** reports both fixed-update (`--max-steps` matched) and fixed-epoch contrasts.
3. **Hybrid-vs-All-Candidate Gradient Parity Audit:** Wired `audit_hybrid_vs_full_gradient_parity` (`--audit-hybrid-grad-parity 16 --audit-hybrid-grad-max-k 64`) directly into `35848` (`v33-joint-bf16-smoke`) to measure Forward GNN/head/Pairformer gradient cosine and missed-gradient share on high-scoring generated (`is_c3`) rivals before concluding on joint gradient value.
4. **Template Localization Control:** Wired `--shuffle-template-correspondence` (permutes per-peak fragment sketches within each template while holding whole-molecule similarity `sim_m`, `dpmz`, peak m/z, and intensities fixed) for **Arm A-shuf-tpl**.
5. **Post-Arm-A v33-v2 Priority Arms:** (a) **Paired-exchange loss** `s_phys(x,A) + s_phys(y,B) - s_phys(x,B) - s_phys(y,A)` on acquisition-matched close measured positional isomers (exact cancellation of graph popularity & query difficulty); (b) **Top-k fragment-alternative co-occurrence** vs posterior mean `h_post(c,p)` (with marginal-preserving shuffle control); (c) **Nested-slate posterior** (`docs/ideas/nested-slate-posterior.md`) outside-event logit + fixed-budget adaptive C3 search allocation (paired with recovering `v13`'s `c2-served` C3 writer reach on the 43 C3 truths `v32` missed). Note: SpecProtenix M1a is not used anywhere in `v33`.

### 2026-12-11 · Blind confirmation split and validation repair

Job 35914 reached its 100 inherited timing steps. Cancelled its obsolete validation pass. No training inference from that run. At 4d4c138e5 validation recomputed Forward repeatedly, used midrank and conditioned on scored truths. The full panel could pair truncated scores with unrelated candidate keys. Six extra physics channels and two context channels were dead throughout fold-1 but active on the panel. Fix and test before comparing arms.

Before fitting, subdivide fold-0. Quarantine unresolved keys, overlaps with training candidates or Forward exposures and dev rivals of confirmation truths. Reserve resolved unseen formulas plus one quarter by hash of remaining eligible formula groups unseen by the ranker. Require disjoint identity and skeleton components on readback. Predict fewer than 1,500 confirmation owners. This asks about distinct chemistry on top-128 retained questions, with the number of missing owners explicit. Prior exposure to the old validation labels is possible. Keep confirmation outcomes outside checkpoint selection and published tuning diagnostics.

Split budget 0 GPU-s. One scan of owner IDs, MolStore skeleton index and shard metadata (~1.9 GiB mmap plus one shard, ~10 CPU-s minimum). Predict 20–40 CPU-s and ~3 GiB RSS including Numba, cap 6G/2 CPUs. Unit fixtures <5 CPU-s beyond imports and <2 GiB. Scratch data/tmp/v33_blind_20261211.

### 2026-12-11 · Coverage test

On common retained cases forecast full minus matched builder top-128 RR of −.025 to −.045 C2 and −.040 to −.070 C3 per Gemini handoff, uncertain all-query sign with recovered truths. Score both policies independently, including rebuilding absent peaks. Binding audit 0 GPU, .004 CPU-h, ~1.8 GiB peak versus one projected scan .002 CPU-h, ~1 GiB.

### 2026-12-11 · Owner split, training implementation and cost check

35927 froze split 6a15a883…2a368 under [manifest](../../data/tmp/v33_blind_20261211/manifest.json) before fitting, 11 CPU-s, .68 GiB anon, 2.73 GiB incl page cache. Fold-0 has 6,950 owners, 5,332 retained. 2,951 retained dev bags. Confirmation includes all 992 selected, 777 retained (53/60 C1, 618/689 C2 and 106/243 C3), including 594 unseen formulas among the 992. No outcomes read. Spec2FP training-slate retriever exposure to fold-0 limits this to a conditional ranking comparison. No whole-system blindness claim. 35925 bound 572,179 raw panel slots and 129,536 truncated slots, 11,355 raw/canonical disagreements, 139 excess aliases and one additional question with a truth. Corrections d8cc2d9e and 560cba56 include full-slate reassessment, detaching context, trainable posterior projection even with frozen Forward, and split verification. 35944 passed 84 CPU tests, excluding the prior run's short training fixture.

Merged async CPU prepack and serving in the active v33 tree. 35945 CPU cost on 32 bags per condition, 2.67 GiB anon. Cold disjoint K128 sequential vs async4 102.0 vs 29.7 ms/bag, warm interleaved 2.61 vs 2.83. Full slate K≈568 warm 687 vs 195 ms/bag. Repeated heavy-molecule upgrades across the small LRU still dominate. CPU-only figures, no GPU throughput inference.

Next measure gradient attribution in the exact untrained Arm A initialization on 16 paired training queries at K64 (full and hybrid Kgrad32) with identical candidates, RNG and absence normalization, and K128 BF16 inference on four dev questions. Predict cosine >.95 Pairformer and .70–.98 Forward, ≥10% of absolute forward logit gradient omitted and >20 ms/bag latency. This is an implementation audit, no training or claim of score. Floor ~3 GPU-s (32 paired forward/backward calls plus 7 inference calls), one pass over 2.2 GiB of shards/spectra and 215 MiB dev bags. Expected 35–120 GPU-s incl compilation, ~0.04 CPU-h, peak anon 5–7 GiB versus ~2 GiB resident data and runtime, VRAM ~7–12 GiB versus ~3 GiB minimum state and tensors. Cap 10G host / 18 GiB VRAM, 4 CPUs, 197s. Outputs data/tmp/v33_attribution_20261211.

### 2026-12-11 · Gradient attribution and matched Arm A lock

Job 35954 @7693a11a4 verified 5,355 vs 2,951 owners, no identity overlap and Forward excluded both folds. [Hybrid audit](../../data/tmp/v33_attribution_20261211/hybrid_grad_parity.json) on the first 16 eligible training bags at initialization, K64 Kgrad32. GNN cosine .98882, Forward head .97489, overall Forward .97617 (relative L2 difference .22875), Pairformer .999999. Max total logit difference 3.81e−6. Missed 4.76% absolute logit gradient with 54.8% of that on generated keys and 0/88 generated top-eight rivals missed. [Cost](../../data/tmp/v33_attribution_20261211/serve_latency.json) 139.295 ms/bag at K128 batch 4, 2.86 GiB allocated during BF16 inference, 75.45s whole job incl compilation, 73 CPU-s, 3.1 GiB anon. Do not extrapolate gradient alignment to a trained full slate.

Lock Arm A live and frozen for 5 complete epochs at K128, Kgrad32. Use the same 5,355 owners, foldA/stage1, label-blind selection, seed, 8 questions/update (1 × 8 to bound outliers after 35913), Normuon, BF16, 2 pack workers and depth 2, heavy three-cut overlay, fresh initialization, no warm starts, 3,350 steps. Use final EMA only and run the full dev gates once on that EMA. No validation trajectory selection. Declare the two directories before fitting. Require matching final epochs and gates before any confirmation. Predict live − frozen +.004 to +.025 dev MRR, uncertain transfer. Registered paths runs/v33_joint_e2e/arm_a_20261211_{live,frozen}. No Kaggle submission. No other comparisons or release decisions on the 992.

Estimate each from 35914 and 35954 plus measured 35945 packing, 26,775 training bags and 2,951 dev plus matched swaps. Approximate compute floor 3,100 GPU-s live and 1,700 frozen from warm no-grad and gradient scoring plus backward, one last validation read, no extra dev epochs. Project ~7,700 live and ~4,900 frozen GPU-s with current launches, gradient checkpointing, clipping and I/O, ~2.5/1.6 CPU-h. Headroom for heavy tails after pair chunking and sparse heavy cache generation, 11,420/8,480s limits. Memory floor 2 GiB resident mappings, shards, runtime and model state. Expected 5–7 GiB host, VRAM 8–18 GiB including outliers. Cap 10G host/24 GiB VRAM live, 9G host/16 GiB VRAM frozen, 4 CPUs each. Rank confirmation only if the final checkpoints qualify, 0 extra training. Expected 777 × 2 × .14 ≈ 218 GPU-s, 0.08 CPU-h, floor 90 GPU-s excluding data loading and compilation, 3–5 GiB host, VRAM ~8 GiB peak, cap 7G/16 GiB, 4 CPUs, limit 465s. Keep aggregate results only.

### 2026-12-11 · Execution

154 focused CPU tests passed at 15e36b13b. 35963 created [declaration](../../data/tmp/v33_blind_20261211/pair.declaration.json) sha256 fc1bb5a6…a8556. 35964 live, 35965 frozen after live, 35966 aggregate confirmation only on successful matched checkpoints with gates, from the same detached tree `.worktrees/v33-attribution`. The screen's ranker confirmation is conditional on archived retrieval and the 992-owner split. It does not settle the v8 versus v10 pass-2 issue. 35964 entered epoch 1 and passed the initial split audit. No model-quality inference yet.

The current BF16 implementation differs from the original numerical target above. It enforces exact zero after hybrid replacement, a same-size absolute limit of 1e−4 and a pre-replacement relative diagnostic ≤.05, plus the per-field numerical guard. The [35954 attribution](../../data/tmp/v33_attribution_20261211/hybrid_grad_parity.json) is a different comparison. Keep these distinctions in any release decision. The independent [training exposure check](2026-12-11_board_blind-replay.md) supersedes the assumption of full alias-skeleton disjointness on the development archive.

### 2026-12-11 · Development rival audit prediction

The locked bias audit uses raw candidate identities vs retained joint positives and the Forward key file. The split additionally enumerates alternate names and external positives. Evaluate the number of same-formula rivals reclassified when using those aliases on the 2,951 retained development questions alone. Predict at least one extra rival but <5% of questions affected. This measures exposure, not a likelihood bias. Keep the predeclared comparison and all of its numeric gates unchanged. One pass through the registered positive, training and dev metadata plus the shared skeleton index, floor ~7 CPU-s, peak memory ~.7 GiB plus mmap. Forecast 12–35 CPU-s and ~3 GiB RSS, cap 6G/2 CPUs and 92s, 0 GPU. Output data/tmp/blind_replay_20261211/dev_bias_aliases.json.

### 2026-12-11 · Rival coverage and swap semantics

36001 [dev aliases](../../data/tmp/blind_replay_20261211/dev_bias_aliases.json) 8.99 CPU-s, 2.86 GiB peak RSS. 3,600 registered seen rival slots of 351,471 same-formula negatives vs 3,643 under expanded positives, 3,644 with both candidate spellings. 36/2,951 questions changed. 1,739 common comparisons. No bias estimate without fresh forward scores. Raw trainer bias only certifies the registered spelling rule. Keep the comparator fixed. 35999 synthetic controls include a perfectly label-blind mass scorer with .8333 pooled swap AUROC and .5 same-formula AUROC. Pooled failure could reflect legitimate formula discrimination. Read the three columns separately, keep all declared gates on the current comparison. Frozen training bypasses gradient selection, so its zero hybrid error cannot validate the live implementation. The lock grades the pinned training-slate metric keys, without a fresh canonical rendering of every SMILES.

### 2026-12-11 · Training cost, late audits and matched comparison

An [expanded acquisition audit](2026-12-11_v33_augment-acquisitions.md) identified one alias of a Forward positive among the 5,355 retained training owners, shared by both arms. Confirmation screened aliases independently. The ranking trial cannot justify treating all upstream supervision as disjoint. The later training export filters 121/6,810 before fitting. Never retrofit these exclusions to just one arm.

35964 completed four epochs in 4,313.78s with 1.46s per warm eight-owner update in the fourth. gpulog observed 67% busy, ~277 W alone, 96–99% during the blind V5 writer run. Frozen training can share a whole unchanged physical pass across epochs. Live training cannot do so across weight updates. Held and replaced unstarted 35965/35966. [36239](2026-12-11_v33_frozen-reuse.md) must pass the stored-value, downstream, rank and cost checks before 36240 uses the replay optimization in c4ec4253. The five-epoch declaration, arguments, final EMA, inputs and trainer settings are unchanged. 36241 uses the original confirmation code and checks both summaries before access. No reserved outcomes examined.

The new defaults on main include correct weights for uneven batches, clipping only active gradient paths, rejection of empty swaps and tie gradients excluding the target itself. 36196 on an enumerated toy case reduced mean Forward-gradient relative error from .5168 to about 2.1e−7 with importance_cv and variance 8.2-fold vs inverse weighting alone. Active clipping on 299/300 logged updates limits the inference from the unclipped fixture. Keep it opt-in. Neither that estimator nor [activation retention](2026-12-11_v33_gradient-cost.md) changes the locked pair.

Integration verification on main, no GPU. Reuse the 36144 import and test baseline (547 passes in 49s). Project .03–.06 CPU-h with ~2 GiB resident, 5G/2 CPUs cap, 239s, minimum .014 CPU-h and ~1 GiB for torch, fixtures and staged script imports. Recheck 845 masked inputs using 4G/2 CPUs cap 58s, .005 CPU-h and .9 GiB vs one policy read and imports, ~.002 CPU-h. No inference, holdout or score read.

### 2026-12-11 · Final live EMA and disposition

35964 completed five epochs, 3,350 updates. [Final EMA diagnostics](../../runs/v33_joint_e2e/arm_a_20261211_live/summary.json) on all 2,951 retained dev owners with K128 gave MRR@25 .5572 Forward, .6047 physical judge, .6481 total with priors cleared and .6978 full total (.5337 top one). The changes are within-checkpoint readouts with jointly trained inputs. Their differences cannot estimate fresh board gains. Number of predicted ions vs penalty Spearman −.8281, −.8111 on swaps. 5,310.12s training excluding final validation. mlq reported 7.1 GiB resident, 5.3 GiB anonymous, MemoryHigh reclaims and 25.9 GiB VRAM against 24 requested. Avoid another large allocation with these defaults.

All three checks failed. On 1,232 bags, 3,696 swaps and 491 formula groups, same-formula AUROC .5450 [.5291,.5618] physical and .6230 [.6090,.6376] total, both above .52. Seen rivals scored .1571 nats **lower** on average within the 1,739 eligible bags (limit on absolute value .15), pooled −.3779. This is an association. The 3,600 seen and 206,049 unseen positions differ beyond membership. Gradient probe AUROC .5, max hybrid discrepancy 1.90735e−6, pre-substitution .09714 absolute and .14971 relative, failing numerical parity. The final parameter file is diagnostic only. No best.pt. With no qualifying live arm the matched confirmation was impossible. Cancelled 36241 and 36240 unstarted. [36239](2026-12-11_v33_frozen-reuse.md) separately measures reuse. No access to the reserved questions and no comparison of joint vs frozen accuracy.

### 2026-12-11 · Swap attribution prediction

The pinned implementation swaps spectra and permutes some observations while holding candidate identities, generation lineage and selected sets. Test the exact swap procedure using only already declared development inputs. Predict at least one route indicator or seed similarity alone exceeds .52 same-formula AUROC against the original destination labels. Test whether source distinguishes the two streams before attributing the entire effect to the spectral computation. Keep all gate limits fixed. One pass over 215 MiB dev shards and imports, ~2 CPU-s/.8 GiB minimum. Forecast 5–14 CPU-s, 1.3 GiB RSS, cpujob 3G, 2 threads, 45s, zero GPU.

### 2026-12-11 · Destination source survives every swap

36442 passed [four directed fixtures](../../tests/test_v33_swap_decomposition.py). 36443 ran the [metadata recorder](../../scripts/v33/swap_decomposition.py) through the actual [15e36b13b swap](../../.worktrees/v33-attribution/src/casmi/v33/joint_forward_pairformer.py#L4234) with the final epoch seed 2111 and all 2,951 development bags. 3.87 CPU-s, 1.16 GiB RSS, .74 GB anon, zero GPU, no model inference. All 3,696 swaps changed acquisition and answer. Templates, raw and suppressed peaks and instrument IDs travelled with the donor. No pair had identical candidate sets. Only 248 swaps retained both answers on both slates. The destination retained its candidate identities, labels, source flag and generation context columns 19–22. The [pinned input mask](../../.worktrees/v33-attribution/src/casmi/v33/joint_forward_pairformer.py#L3531) removes C1, IsoRefine and alternative prior, leaving these origin signals in Stream B. Stream A gets only mass and isotope from the permuted static features.

| Probe on the swapped bag | Same-formula AUROC, 491 formula clusters | Also restrict competitors to target source |
|---|---:|---:|
| Catalogue flag alone, 1 − context[0] | .6569 [.6457,.6665] | .5000 |
| Analog delta mass | .4518 | .5013 |
| BRICS | .4474 | .5184 |
| Other route count | .4510 | .4900 |
| Seed similarity | .4028 | .4927 |
| Permuted ppm / isotope | .4982 / .4992 | .4984 / .4992 |
| Also selected on donor slate | .5236 [.5169,.5312] | .5161 [.5092,.5238] |

All columns use the same 3,696 directed swaps, 504 with generated targets. Only the catalogue indicator cleared .52 in its stated direction among the direct inputs. It alone exceeds the trained total's .623 without any spectral information. That proves the null is confounded by source, without identifying the contribution learned by Stream B. Donor membership is a diagnostic of selection dependence unavailable directly to Stream A. The .545 physical excess remains unexplained. The bias fixture obtains −.3 from fixed candidate scores independent of membership, so the observed −.1571 association also needs composition controls. Keep all failures. For attribution, compare matched candidate sets under both acquisitions, split by source and recompute acquisition-dependent proposal evidence. Require reversal of the true pair's order, with a control that keeps the destination proposal evidence fixed.

### 2026-12-11 · Reciprocal diagnostic prediction

Extend 36443 and the [training exchange controls](2026-12-11_v33_paired-exchange.md) to the recorded development derangements. Before consulting either target, put exactly the shared keys with matching graph rows and formulas in the same order for both acquisitions. Keep each acquisition's own scans, templates, mass, isotope and spectral extras. Cross only the destination source and proposal context as a control. Count both-answer support after construction, collapse duplicate directions, and take a deterministic greedy owner-disjoint subset. Predict 248 directed both-answer occurrences but fewer than 125 distinct supported pairs and fewer again without owner reuse. A candidate prior can have above-chance original and swapped same-formula AUROC together, but cannot reverse the same two candidates or give a nonzero within-pair exchange contrast. Test that and asymmetric, tied, misaligned and pure context fixtures. Report only support and fixed metadata controls on real data, with no learned scores, confirmation access or changed gate.

One CPU test file plus one development metadata replay. Minimum imports twice and the 215 MiB registered shard pass, ~4 CPU-s and .8 GiB RSS. Predict 8–19 CPU-s combined, 1.4 GiB peak RSS, cpujob 3G, 2 CPUs and 48s per process. No GPU.

### 2026-12-11 · Exact support, reciprocal controls and follow-up

36469 passed five [fixtures](../../tests/test_v33_reciprocal_swap.py) with .45 GB anon. 36471 ran the [development audit](../../scripts/v33/reciprocal_swap.py) using the pinned swap, 3.67 CPU-s and 1.18 GiB peak RSS (.71 GB anon). The 3,696 directions represented 1,065 unordered pairs. Both answer keys survived on both sides for 248 directions but only 64 distinct pairs. 46 pairs aligned also by MolStore row and formula. Lexical greedy matching retained 35 owner-disjoint pairs of 35 formulas with median 54 common candidates. All had templates on both sides. Generation inputs changed in 31. These are selected, supported pairs without matching on collision energy or instrument.

Using the same mean log-literature value for each candidate under either acquisition gave .71086 original and .71086 swapped AUROC against common same-formula rivals. Absolute intercept .79076, no exchange and no correct reversals. This column is a deliberate positive control outside the cleared model. The catalogue flag gave .60887 original, .61608 swapped, .60887 swapped with destination route fixed. Seed similarity gave .43147, .42419 and .43147. Neither reversed both answers correctly on any pair. With dA and dB the score difference of key A minus key B under each acquisition, intercept is (dA+dB)/2 and exchange (dA−dB)/2. Correct reversal needs dA > 0 > dB. The two additional crossed rows split exchange into changes in acquisition and changes in retained route, averaging over the two orders. No model run, no release inference.

Check why 18 of the 64 pairs failed representation alignment. Predict disagreement in the stored drawing or graph row accounts for more than half. Also count source transitions of the answer rows and the share of common candidates retained by exact alignment. No change to matching or score definitions. One more metadata pass and targeted fixture checks, floor 4 CPU-s and .8 GiB peak RSS, predict 7–14 CPU-s, 1.3 GiB RSS and no GPU, cpujob 3G/2 CPUs and 48s per process.

### 2026-12-11 · Alignment and selection limits

36475 passed six fixtures. 36476 repeated the identical scores in 3.88 CPU-s and 1.17 GiB peak RSS (.71 GB anon). Of 3,815 shared key occurrences over 64 pairs, 3,753 matched exactly by formula and graph row. All 18 rejected pairs had a different MolStore row for at least one answer. There were 18 pairs with different answer SMILES and zero with missing or disagreeing answer formulas. Different stored drawings need not be different chemical identities. Avoid swapping a drawing without recomputing its graph-dependent observations. Both answers were catalogue candidates on both sides for **34/35** retained pairs, and one pair changed answer source. Generation context changed on some common row for 31/35. This is a useful conditional catalogue-isomer check with weak coverage of generated answers. It cannot validate the deployment mix or explain the trained .545 physical failure by itself.

### 2026-12-11 · Implementation and verification after stopping

The opt-in [cleavage comparison](../../src/casmi/v33/cleavage.py) in aa53f3601 compares shared atom identities across peaks with independent peak identities using the same network. The default is off. The control retains per-peak endpoint distributions. It cannot distinguish two assignments sharing every single-peak marginal. The additional 8,776 parameters and roughly 4% cost on one CPU fixture establish implementation scale only. No rank comparison has run. [Updated launch arithmetic](2026-12-11_v33_live-launches.md) and [shared validation](2026-12-11_v33_release-gates.md) are separate. Changes to the default trainer cannot modify the original declaration or turn a failed frozen artifact into an eligible model.

36474 at 4308d18c1 passed 957 targeted tests in 111.08s, 1.66 GB peak anonymous. The [matched replay](2026-12-11_v33_matched-k-grad-numerics.md) gave exact forward equality on both tested bags, with no weight change. 3687d7bee now preserves the matched option through checkpoint audit and default serving. The [35-pair intervention](2026-12-11_v33_reciprocal-score.md) found 31 physical assignments in the correct direction but only 22 pairs solved on both acquisitions.

Integration plan after joining production and diagnostic changes. Use the existing fixture budget and all test files touched since 6995c9d07. Estimate 120–165 CPU-s and 2.2 GiB RSS at c9e018d8d from 36474, .05 CPU-h max expected, zero GPU. Minimum ~100 CPU-s including the earlier coverage, ~1 GiB for imports. Allow another pass on the final integrated tree including the remaining branches, ~150–185 CPU-s. Both via cpujob 5G and two CPUs, 239s cap. Keep production replay tests distinct from diagnostic-only checks.

### 2026-12-11 · Cross-line integration

36603 at c9e018d8d passed all 1,165 targeted tests on 127 files in 133.14s, 1.67 GB peak anonymous. Repeat after the current development integration for all changed tests relative to 6995c9d07, including new unstaged test files. Roughly 260 files. The import and test floor includes the earlier ~110 CPU-s plus >100 new fixtures. Expect 165–300 CPU-s (.084 CPU-h), minimum ~1 GiB for loaded implementations, prediction 2.2–3.2 GiB. CPUjob 5G, 2 CPUs, 428s upper limit from the earlier run and doubling of files. Zero GPU. Incremental checks on late files or failures share this budget.

### 2026-12-11 · Cumulative verification

37256 passed 2,215 tests and exposed two integration errors across 261 files. The evaluator digest in the release verifier predates the new precursor physics mismatch rejection. The test double omitted the evaluator, publication and registry fields. Updated the digest after comparing the three-line change and checked mixed evaluators explicitly. 37405 passed all 24 affected tests. Repeat the same CPU protocol on the wider V34/V35, discovery and evaluator changes, about 320 files. Expected 195–340 CPU-s (.095 CPU-h), .06 CPU-h lower estimate including the added fixtures, peak RSS 2.7 GiB vs import and loaded test floor ~1.3 GiB. Same cpujob 5G, two CPUs, 428s, no GPU. Incremental test and style checks for newly added files in the same allocation.

### 2026-12-11 · Integrated test result

37497 passed 2,778 tests in 322 files relative to 6995c9d07, 168.41 s pytest, 1.73 GB peak anonymous. The existing BF16 RMSNorm reference warned that its fused path cannot dispatch mixed dtypes. Six staging fixtures exceeded the 300 MB per-test guidance, largest 1,061 MB in isolated package loading. The run covers the integration surface as of collection. Verify late additions separately under the same CPU protocol. This does not measure GPU parity.

### 2026-12-11 · Final integrated verification plan

Exercise all changed test modules from the same base after the live reader, adapters, blind comparisons and discovery diagnostics land. Reuse the earlier estimate for late fixture additions, ~160 CPU-s minimum from the previous test set, expected 185–300 CPU-s (.084 CPU-h), peak RSS 2.7 GiB versus a loaded floor around 1.4 GiB. CPUjob 5G, two CPUs, 428s including admission variability, zero GPU. Verify any fixtures added after collection separately. Measurement code and release gates keep their own protocols.

### 2026-12-11 · Integrated verification after live reader

37589 passed 3,121 tests in all 356 changed test files at collection, 167.41s pytest, 1.81 GB peak anonymous. Six memory advisories for isolated package tests and the same RMSNorm fused dispatch warning. Separate measured GPU checks and later de novo experiments have their own protocols.

### 2026-12-11 · Cumulative checks for evaluation and supply

Repeat collection among changed test files at 6995c9d07 versus the working tree after the de novo draws, neural likelihood issue, panel input guards and live-reader integrations. Approximately 425 files including unstaged changes. Import and fixture floor ~165 CPU-s with 1.4 GiB loaded RSS from 37589. Predict 185–330 CPU-s (.092 CPU-h upper end), peak process RSS 2.7 GiB, CPUjob 5G two CPUs up to 428s. Incremental checks on remaining modules and any failing fixtures share the estimate. No evaluation or GPU.

### 2026-12-11 · Integration through the first density study

37747 passed 3,718 tests across 412 changed files, pytest 180.03s, peak anonymous 1.81 GB. Existing RMSNorm mixed-dtype warning, six staging memory advisories and one matched-replay fixture at 2.07 CPU-s. Test file list SHA-256 116865c2446da11e38cce5f0820c3ed901468eb0935a11b73b563de7a8457903. Check remaining file digests once after the independent graders close. Reuse the registered incremental budget.

### 2026-12-11 · Incremental integration scope

Between 37747 and canonical issue the 412 files became 439, with 27 additions and four checksums changed (panel pipeline, bundle emission, packed RNG, wide roster). Run those 31 together, plus the original two teacher-forcing fixtures and optimum arithmetic checks. Collection is from 6995c9d07 and all untracked test modules in this tree. Reuse the 37747 budget above. 14–42 CPU-s projected vs ~8s imports and small fixtures, peak RSS 1.55 GiB vs .8 GiB loaded, CPUjob 4G two CPUs 86s, no GPU.

### 2026-12-11 · Late checks through canonical grading

37821 passed 371 tests in 30.48s, 1.30 GB peak anonymous. Included all 31 changed modules and three original fixtures named above, checksum of the 34 ordered SHA-256 lines 395592de6c8aa6c4cb28cc1261cfd38fa06baa584fbb1f14652280eb03ebea1e. The isolated bundle-emission fixture reported 1,053 MB against the 300 MB advisory. The old and new test counts overlap. 439 distinct test modules relative to 6995c9d07 at collection.

### 2026-12-11 · Cross-track verification with the new interventions

The new nested splits, CPU evidence adapter, three-way traversal, family forecast check, graph frontier and rankers share many old test imports. Verify every changed module against 6995c9d07 now in a single process to catch order-dependent import and replay failures. Use a test digest manifest to check late arrivals separately. 450–465 modules, import and fixture floor ~177 CPU-s and 1.4 GiB RSS from 37747 and 37821. Expected 195–345 CPU-s (.096 CPU-h), peak RSS 2.8 GiB, CPUjob 5G two CPUs with 428s cap, 0 GPU. Includes targeted additions and repair of failed fixtures if necessary. No further grades.

### 2026-12-11 · Cross-track verification through the likelihood test

37855 passed 4,134 tests in 202.48s, peak anonymous 1.87 GB and resident 1.90 GB. The 448 changed test modules had path-list SHA-256 c1362731e04cfc44225b1b1f1fb945c823c1cf2a1032da4149155513895b410d. Seven isolated package checks exceeded the per-test memory advisory, largest 1,703 MB, with one existing RMSNorm fused dispatch warning. 37875 passed 126 tests in 6.16s with peak anonymous .55 GB including eight additions or revisions, plus seven related modules. SHA-256 of those 15 ordered checksum lines 9c3262798f8e07e0875445be39cad51ddbe112d0714f34491a4af47c2f2e682e. At that point 453 distinct test modules across both checks. The counts overlap. Final nested feature hardening remains under the registered incremental budget. No model grade.

### 2026-12-11 · Final nested routing and caller regressions

37881 passed 297 tests across the panel modules and late arrivals, 10.78s with .57 GB peak anonymous. Six notices came from intentionally attempting the deprecated NumPy shape assignment. [The final nested regression](2026-12-11_board_panel-nested.md) scopes that warning to its header-mutation fixture. 37884 repeated all 297 with the final files, 10.66s, no warnings and .57 GB peak anonymous. The 21 ordered checksum lines hash to c4d7c6bb61584c289f0cc4a2480ea3230640124077d9893168a2e0e74ea6fbec. This covers all eight changed or added files since 37855, and repeats thirteen associated panel modules. Final changed test path list across the series is 453 files, SHA-256 ba0d7eef707cb561fbf7f9bc5e471fb0077d1e3126cdb9f0066978278cf92f41. No changes to the release decision.
