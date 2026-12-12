---
date: 2026-12-11
line: v33
arm: weight-physics
status: completed
result: "35964 EMA verified from 3,840 exact controls. Synthetic K128 unique-ion wins 64/64 centered, 60/64 at 2σ. Equalizing intensity residual rescues 4 losses. Same-formula absent .02→.10 costs 2.50–2.59 nats."
topics: forward-model, architecture, checkpoints-ema, neural-ranker
code: scripts/v33/weight_physics.py
---

## 2026-12-11 · Can the physical head distinguish same-formula rivals independently of the Forward score?

[Arm A](2026-12-11_v33_joint-forward-pairformer-factorial.md) job 35964 ended at step 3350 with no qualified checkpoint. Within the final EMA on the retained 2,951 development owners at K128, MRR@25 rose .5572 → .6047 between Forward and the physical head. The swap AUROC .545 and negative seen-rival gap −.1571 raise questions about what changed. [Rival balance](2026-12-11_v33_rival-balance.md) and the swap decomposition show confounding from candidate source. The [November audit](../history/weight-reading-2026-11-07.md) found a candidate-relative readout in an older Forward model. This audit targets the physical residual and its underlying Forward, using only source, saved weights, optimizer state and synthetic inputs. No owners, spectra, labels, confirmation, retraining or changes to the model. The [final file](../../runs/v33_joint_e2e/arm_a_20261211_live/last.pt) remains diagnostic only.

Rebuild the actual constructor from 15e36b13b with recorded seed, training arguments and SHA-bound foldA stage 1 weights. Check the reconstruction against the logged Forward drifts and the initialization fingerprint of 30 zero-padded post-pool input columns under decoupled AdamW decay. Compare EMA and last weights with the start by block, separating signed radial scaling from orthogonal movement. Inspect optimizer state coverage and second-moment support by channel, including unexpected zero columns. Within a projection sum the stored Adam second moment over output rows. This measures a decayed history of clipped parameter gradients conditional on optimizer updates. It cannot estimate feature importance or resolve redundant inputs. Use the six channels built in the [joint implementation](../../.worktrees/v33-attribution/src/casmi/v33/joint_forward_pairformer.py#L1958), since the separate packer names differ.

Exercise the isolated CPU physical head on matched artificial same-formula candidates with one stream of evidence changed at a time. Compare signs, magnitudes and dependence on rival composition. Include exact duplicates, context only, shared query changes, the anchored Forward scalar, coupled observed evidence, absent-intensity response, fragment attribution and projected state changes holding Forward scalar fixed. Test whether template cross-attention and candidate interaction alter these responses. Check the initialized head is the unit bypass and all physical nulls stay null. These are interventions at the model input interface. They need not be reachable simultaneously from a real molecular graph. They can demonstrate capacity, sensitivity and non-identifiability. They cannot establish real prevalence, attribution to development scores or causes of the failed gates.

Predictions before opening weights. The .019591 Forward head drift will mask much larger relative movement in the physical residual, with more than one trainable physical input receiving zero gradient beyond the explicit padding. The trained physical score should reward a unique observed match, suppress a higher predicted absent intensity on a majority of probes and vary under projected posterior-only perturbations. Expect context-only contrast below 1e−5, and a larger median absolute contrast from gains in observed likelihood than from shifting predicted absent probability .02 → .10. Check for sign reversals as rival count changes and distinguish occupancy-head responses from final rank responses.

CPU only under cpujob with two CPUs and 4G cap, budget 65s, predicted 6–19 CPU-s (.0053 CPU-h), 1.7 GiB RSS, zero GPU. Minimum ~3 CPU-s and ~.9 GiB for library import, streamed verification, one parameter pass across 23.85M values plus endpoint states and small batched synthetic attention. Tests under 3G and 39s expected 4–9 CPU-s, .8 GiB against ~2 CPU-s and .45 GiB import floor. No persistent data product.

### 2026-12-11 · Predeclared decomposition of synthetic pair margins

Keep the joint input intervention and add an exact five-way readout decomposition. Substitute candidate 0's blocks for candidate 1's blocks in each of the 32 coalitions and score the frozen post-pooling map. Average marginal contributions across all orders (Shapley), checking that the sum matches the measured physical residual margin. Use observed, absent and learned pools, comparative peak summaries, and scalar physics as the five groups. Allocation describes this readout on constructed pairs and includes normalization interactions. Separately account for the unit Forward bypass. Use an eight-context synthetic grid, varying shared conditions, at K2 and K128 with a smaller intermediate template contrast. Measure absent intensity transfers both within unmatched mass at fixed score and coupled to total matched mass.

### 2026-12-11 · First read and support correction before the next run

CPUjob 36590 completed in 7.55 CPU-s, peak RSS 1.28 GiB, .58 GB anonymous memory. It reproduced all six logged drifts. The Adam input supports reveal a problem with my first probe. It used adduct row 0, which had zero second moment, and survival .10, whose column also had zero second moment. On that artificial input, a unique observed match with LLR +3 yielded a negative physical margin in four of eight settings, improving an existing weak match −1 → +3 yielded eight positives, and moving a predicted absent probability .02 → .10 yielded eight negatives. Those signs only describe the unsupported conditioning. The instrument, adduct and static-channel supports below motivate a follow-up under observed conditioning.

Repeat paired probes using supported adducts [M+H]+ and [M−H]− (IDs 6 and 19 per the stage 1 config and serving vocabulary), instrument 0, zero precursor survival. Hold the Forward input fixed at the chosen evidence level and equalize one group of features between candidates at the first projection. Separately bypass all four candidate attention residuals. Measure the change in pair margin from the untouched EMA. For unique matches, sweep LLR −1, 1, 3, 6, 9, 12. I expect the weak-match and unique-match contrast to persist among supported inputs and expect stronger unique evidence to erase reversals. Predict a smaller response to equalizing the detector channels than to equalizing the intensity residual in the absence intervention. Candidate-axis bypasses can create off-distribution hidden states. None of these interventions estimate a retrained ablation. Budget 4G, two CPUs, 55s, 11–24 CPU-s and 1.4 GiB RSS expected with ~6 CPU-s and .9 GiB minimum from the first read. No GPU.

### 2026-12-11 · Supported read and likelihood controls before final pass

CPUjob 36628 used 28.79 CPU-s, 1.30 GiB peak RSS and .60 GB anonymous memory. The added projection interventions required 61 head calls per adduct on K128 and smaller grids, exceeding the CPU estimate. The supported result for a unique observed ion at LLR +3 and p=.05 was positive in eight settings with w=.10 and negative in all eight w=.40 settings, despite a Forward gain in each. Equalizing only the intensity residual with its unmatched value zero restored all eight. At LLR +6 the sixteen preferred the match. For absent p=.02 → .10, equalizing that channel softened the median penalty by 1.57/1.59 nats on the two adducts versus .14/.14 for equalizing the three detector features.

Check the extent of this result with the actual learned timsTOF mass-error Gaussian. Construct a single-edge likelihood by taking a standardized mass residual of 0, 2 or 4 and p in {.001,.01,.05,.20}. Choose the in-window sign closest to zero raw error and exclude out-of-window cases. Keep the noise log likelihood at −8 as a controlled assumption. Set remaining observed ions to Gaussian centers. A centered Gaussian with p=.05 should yield stronger likelihood than +6, so I predict fewer reversals at center, with most losses in the tails or at small p. Check whether removing the intensity residual rescues any losses at center. This addresses only the likelihood algebra and match tolerance, leaving physical graph realization and distributional frequency untested.

Fix two probe details before this read. The forward grid uses log(precursor+2), whereas the first two probes approximated this with log(precursor) in the attribution normalizer. Use the exact expression. Tighten the independent initialization check by replaying FP32 AdamW decay and EMA on the zero columns. Keep all prior cases for reproduction with the corrected normalizer. Budget 65s under cpujob, 3G and two CPUs. Expected 32–50 CPU-s (.014 CPU-h), 1.4 GiB RSS vs ~16 CPU-s and .95 GiB minimum for the observed workload. Tests extended to cover the shared six-channel contract and existing packer. Budget 54s, 3G, two CPUs, 6–20 CPU-s expected vs ~3 CPU-s and .5 GiB minimum, 1.1 GiB RSS expected. No GPU.

### 2026-12-11 · Verified initialization and endpoint motion

CPUjob 36655 used 27.43 CPU-s, 1.285 GiB peak RSS and .59 GB anonymous memory. [Reader](../../scripts/v33/weight_physics.py) verified the checkpoint, initializer, trainer and core model hashes, configurations, optimizer grouping and six logged drifts. FP32 decay and EMA replay recovered all 3,840 padded coordinates **bitwise at both endpoints**. [Probe code](../../scripts/v33/weight_physics_probe.py) used no example data. Reproduce from main with the clean 15e36b13b tree available.

```sh
t="$PWD/.worktrees/v33-attribution"
scripts/host/cpujob --mem 3G --threads 2 --time-limit 65s --name v33-weight-physics -- \
  env CUDA_VISIBLE_DEVICES="" CASMI_SRC="$t/src" PYTHONPATH="$t:$t/src:$PWD" \
  .venv/bin/python scripts/v33/weight_physics.py
```

For each trainable block the denominator is the initial L2 norm. The orthogonal column measures the part of the EMA displacement perpendicular to the initial weights. Rows overlap hierarchically.

| Block | Parameters | EMA displacement | Orthogonal | Last displacement |
|---|---:|---:|---:|---:|
| Pretrained Forward | 22,506,391 | .013837 | .01384 | .013909 |
| GNN and observation | 14,220,756 | .007762 | .00776 | .007800 |
| Other Forward | 8,285,635 | .019591 | .01959 | .019693 |
| Fragment MLP | 2,361,216 | .05064 | .05064 | .05090 |
| Fragment set | 3,220,224 | .02047 | .02047 | .02058 |
| Physical residual including posterior projection | 1,336,475 | 1.18590 | 1.17215 | 1.19276 |
| Posterior projection | 8,480 | .23285 | .22827 | .23437 |
| Peak / candidate / template attention | 262,656 / 262,656 / 280,064 | 1.379 / 1.396 / .971 | 1.346 / 1.371 / .949 | 1.387 / 1.404 / .976 |
| Feed-forward | 393,728 | 1.690 | 1.678 | 1.700 |
| Physical readout | 57,017 | .512 | .511 | .515 |
| Detached context | 6,888 | .450 | .449 | .453 |

The fragment MLP and set account for 23.50% and 35.95% of Forward squared displacement. All four axial blocks moved (1.306, 1.348, 1.372, 1.375). These scales mix different starts, learning rates, optimizers and penalties. Their use is to locate adaptation. They supply no relative importance or causal attribution of score gains.

### 2026-12-11 · What training could reach

All 363 Adam tensors had 3,350 steps. Only `forward_model.obs.step_pi_w` had an entirely zero second moment. The known-CE mixture is replaced by [the enabled stepped-weight MLP](../../.worktrees/v33-attribution/src/casmi/forward/physics_v5.py#L1761). Unknown CE uses a separate path. NorMuon stacks are outside this Adam count.

* At the cell projection the 32 posterior coordinates took 63.81% of the summed Adam second moment, six attribution coordinates 27.38% **including 23.45% for log intensity residual alone**, query 4.04%, comparative evidence 4.01% and detector .76%. All six attribution and all 32 posterior coordinates had nonzero support. The three readout pools took 35.64%, 28.51% and 35.71% versus .006% peak summaries and .133% scalar physics. Scale, redundancy, clipping, width and the recent gradient history all affect these shares.
* The 30 padded scalar inputs and same-formula isotope margin had zero second moment. The latter is expected when same-formula alternatives share isotope evidence. Precursor survival, noise floor and suppressed-peak columns also had zero second moment. The old joint path writes no noise-floor estimate and the bag builder supplies no suppressed list. Survival is computed, so zero observed support alone cannot establish that it is unreachable on other acquisitions. Avoid populating these columns at inference without matched training.
* Both instrument embeddings had support on IDs 0–3 only. CE conditioning adduct IDs with support were 2, 3, 5–10, 14–16, 19 and 20. The [stage 1 vocabulary](../../runs/forward_v10_oof2fold/full/foldA/stage1/config.json) and [serving vocabulary](../../src/casmi/v33/serve_pipeline.py#L124) agree for the tested adducts. No inference about test coverage follows.
* The template residual gates started at zero. Their final tanh RMS values were .0390, .0433, .0416, .0444. Adding one aligned shared template at K16 moved physical pair margins by −.546 to +.385 nats on this grid. The 16 same-formula attention biases multiply same-versus-other odds by 1.002–1.482. On an all-isomer slate the additive bias is constant across keys, so softmax cancels it. Relative evidence and candidate attention can still change with the slate.

### 2026-12-11 · Which features can move a same-formula comparison

Each probe compares candidate 0 against K−1 copies of the same control on four observed and two absent cells. The common query has precursor 300 or 480, normalized CE .15 or .40, observed weights (.1,.2,.3,.4) or reversed, instrument 0, no survival. Each adduct therefore has eight contexts. These are deterministic contrasts on artificial inputs. Subtract candidate 1 from candidate 0. Positive means the changed candidate wins. The physical score is exactly Forward + centered clipped residual. Direct scalar, prior-only and duplicate controls verified the unit bypass and physical isolation. Changing context column 2 alone shifted total by +.554 with zero physical change.

| Intervention | Median Forward margin | Median physical margin at K128, [M+H]+ / [M−H]− | Positive of 16 |
|---|---:|---:|---:|
| Improve existing match LLR −1 → +3 | +.684 | +5.851 / +6.113 | 16 |
| Unique match LLR +3, p=.05, absent from rivals | +.781 | +1.718 / +2.238 | 8 |
| Predicted absent .02 → .10 at fixed matched mass | 0 | −2.588 / −2.501 | 0 |
| Same, reducing matched mass by .08 | −.031 | −2.622 / −2.536 | 0 |
| H₂O attribution 0 → 1 | 0 | +1.569 / +1.459 | 16 |
| NL64 attribution 0 → 1 | 0 | +.521 / +.391 | 8 |
| Expected cuts / 3 from ⅓ to 1 | 0 | +.321 / +.374 | 16 |
| Edge entropy 0 → log 2 | 0 | −1.725 / −1.771 | 0 |
| Projected posterior only, observed / absent | 0 | +.168 / +.186 and +.291 / +.188 | 8 / 10 |

The posterior interventions used eight orthogonal directions of RMS .25 at a single cell, one per setting, relative to zero state. Both signs occurred for both types of cells. These vectors test whether the trained map can respond to that information. No learned molecular-state distribution is assumed.

* Duplicating identical controls from K2 to K128 moved the existing-match margin from +3.707/+3.999 to +5.851/+6.113. No intervention reversed sign solely from duplicating controls. Bypassing all four candidate attention residuals at K128 changed these margins by a median +3.146/+2.959. Equalizing the 15 comparative features instead reduced them by 4.654/4.772. Full-slate calibration and handling of repeated near-equivalents deserve measurement.
* At fixed Forward the absent perturbation increased occupancy probability by median .0747. The logged decoy correlation −.8281 uses a diagnostic sum of log(1−occupancy). Scoring feeds the three detector features through the trunk. No direct penalty sum appears in the score. Equalizing only these features softened the physical penalty by .140/.136 nats. Equalizing only log intensity residual softened it by 1.570/1.589. These are conditional interventions with interactions.
* Five-block Shapley contributions summed to the residual within 2.39e−7. At [M+H]+ the fixed-Forward absent contrast allocated mean −1.377, −1.009, −.273, −.0014, 0 across observed pool, absent pool, learned pool, comparative summaries, scalar physics. The strongest contribution **read out of the observed pool** even though only an absent cell changed. Similarly, improving observed LLR allocated +3.041, +1.114, +.962, −.005, −.005. Cross-peak mixing makes the pool name an unreliable indicator of evidence provenance.

### 2026-12-11 · Where the reversals survive

With a unique match and LLR +3 all w=.10 probes favored the match, while all w=.40 probes favored the unmatched control by .93–2.42 physical nats despite the Forward gain. The observed residual is log(w)−log(p) when matched and zero when unmatched. Equalizing just that column with the rival's zero restored all eight losses. Match flags remain available separately. At LLR +6 all sixteen favored the match.

The stronger check uses the [learned Gaussian](../../.worktrees/v33-attribution/src/casmi/forward/likelihood.py#L27) with timsTOF σ=9.011 ppm plus an absolute .000231 Da in quadrature, offsets −.981/+1.921 ppm, noise log likelihood −8 and p=.001,.01,.05,.20. At p=.05 the centered single-edge LLR is +10.61 to +11.12. The earlier +3 comparison is a stress case. Both adducts pooled gave **64/64** centered wins and **60/64** wins at two standard deviations. Four standard deviations was outside the implemented match window for every probe. All four in-window reversals occurred at p=.001 on [M+H]+ at two standard deviations, with minimum physical margin −.446, despite positive Forward differences. Equalizing intensity rescued all four.

A useful next contrast measures these cells on naturally occurring weak, high-observed-weight isomer matches at fixed slates, stratified by mass error, detection and source. Check both directions against incorrect matches as well as lost truths. An implausible intensity can legitimately downweight an accidental mass match. The synthetic interventions do not identify how often this happens or which policy improves leaderboard score. The failed release gates stand.

### 2026-12-11 · Schema and tests

The old packer exported six unrelated attribution names. [Packer](../../src/casmi/v33/bilateral_packer.py) now reuses [the producer's order](../../src/casmi/forward/serve_scorer.py#L673) without changing any tensor. The [older sparse absent export](../../src/casmi/v33/forward_scoring.py#L961) fills only slots 2–4 with lane flags and row cuts. The [joint absent path](../../.worktrees/v33-attribution/src/casmi/v33/joint_forward_pairformer.py#L1482) also fills normalized log(1−p), clipped −log p and edge entropy and uses posterior averages. Equal width alone is insufficient for exchanging those caches.

CPUjob 36659 passed 35 tests in 7.60s, .61 GB anonymous peak, including [weight and probe controls](../../tests/test_v33_weight_physics.py), [attribution order](../../tests/test_v33_attribution_contract.py), bilateral Pairformer and scoring pipeline. New files pass Ruff. The packer retains three pre-existing findings (SIM300, SIM108 and F841).
