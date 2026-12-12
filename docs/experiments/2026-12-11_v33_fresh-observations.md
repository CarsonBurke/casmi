---
date: 2026-12-11
line: v33
arm: fresh-observations
status: completed
topics: architecture, inverse, analogs, training-recipe, shortcut-leakage
result: On 96 raw queries and 587 visible rows the shared scorer reproduced all 269 omitted logits exactly. All seven inverse and four enabled context gradients respond in isolated CPU fixtures. No fit.
---

## 2026-12-11: fresh-observations (v33)

[Joint factorial](2026-12-11_v33_joint-forward-pairformer-factorial.md) found inverse and context columns missing or incompatible in the legacy training inputs. Removing them was correct there. The same unconditional masking reaches fresh shared exports, including the first three C1 observations in the source odds head. [Training slates](2026-12-11_v33_training-slates.md) bind the actual fold-1 scorer and [acquisition augmentation](2026-12-11_v33_augment-acquisitions.md) excludes 121 possible exposures before fitting and applies a global copy mask to both arms. [Masked replay](2026-12-11_v33_masked-policy.md) binds a separate global exclusion to raw development. No current record verifies the post-mask gradients of this combination.

Implement [observation parity](../ideas/fresh-observation-parity.md) as an opt-in shared stage-6 and training policy, inherited by scored runs. Preserve existing behavior on legacy configurations. Bind the training predictor and global input masks to the signed plans, require the quarantined full support and reject old or unsupported observations. Verify the corresponding inference assets and fresh query policy. Enable the six Spec2FP comparisons and slate-relative inverse score after completing missing scores on injected rows. C1 measurements enter only detached context. Keep the duplicate physical C1 copies zeroed. No release or score claim.

Check all asset fingerprints with a CPU read of reference and inverse assets. Then test anonymous probes on the first 32 raw queries of each paired training input and the masked development input. Use candidates from visible reference retrieval with stored fingerprints. Deliberately omit half the retrieval values, require their reconstruction to agree with the full scorer, and measure rank-independent feature support and the change due to copy masks. No training answers or ranking results. Predict nonzero physical agreement for all exercised candidates, strict separation of context and physical gradients, direct library measurements active after exclusions and stale or reordered inputs rejected. Use synthetic perturbed heads for gradient sentinels and test the exact legacy default. No GPU or confirmation data. Expect ~2–4 CPU-s for streaming hashes, 8–25 CPU-s for three projected probe batches and 6–25 CPU-s for tests. Floors one read per store, one inverse evaluation per batch, an independent missing-score check and two joint fixture forwards. Minimum .65 GiB imports, ~1 GiB with reference arrays, predicted 1.0–2.6 GiB RSS, 4G cap and two CPUs per job. Keep measured digests in this record only.

### 2026-12-11 · Raw measurements

36377 did no work because the queue did not forward stdin. 36383 hashed the two inverse assets and visible reference files in 1.35 CPU-s, .019 GiB peak anonymous. The train and serve Spec2FP SHA-256 values are `2452db5be85373324a692ae71cc788ea10ec91e28557dea600ccdc72896af95f` and `a602b816e79ea2bdfee2b03e4d7af2331ad67fdd062c1b425e644ab7b4eede6c`. The sorted reference file digest map hashes to `63c3858e74e3d31f1113f78da06537cc88247782e4504d54e232a1697492154a`. The registered training and serving roles use different inverse weights. The shared contract binds each separately.

36407 ran `scripts/v33/observation_probe.py` with 21.10 CPU-s and 3.06 GiB peak RSS. Touched file-backed reference arrays account for the excess over forecast, with 1.13 GB anonymous and 3.61 GB including page cache. The first 32 raw queries per input retrieved up to eight distinct visible reference structures with stored fingerprints. Excluded counts are forbidden entries in the unfiltered results. They include the whole mask and need not all be copies. No excluded rows survived.

| Raw input | Rows | Omitted | Max logit error | Excluded | Transformed observations SHA-256 |
| --- | ---: | ---: | ---: | ---: | --- |
| Control | 198 | 92 | 0 | 103 | `0c17b1e2c7f4af27a881f0310413948b73cd7b5d756e718bec4e6b6cac2cac93` |
| Augmented | 199 | 91 | 0 | 111 | `61733e544ba10ad9eead0cf29ba6c046c52a408bd6b1c0a1a6fe1f7b7705c7d3` |
| Masked dev | 190 | 86 | 0 | 108 | `2ddf6dd9d2d7a53c31f06227db025ab179b27093c9fa4a19e1835fcce5b27c1e` |

Five of six inverse comparisons and raw retrieval were nonzero for all 587 rows. The remaining comparison had 182, 180 and 178 nonzeros. Direct C1 similarity, fragment similarity and matched-peak counts were respectively nonzero on 191/189/191, 192/186/192 and 181/172/181 rows. These projected probes have no alternate hypotheses. The fit reader checks full eligible support for all enabled channels, including centered retrieval and the alternate prior when enabled. This is still a prerequisite for any real fit.

### 2026-12-11 · Isolation and fit lineage

Only anonymous stage-6 shared training exports on the registered paired plans may opt in with `--fresh-observations`. Request the same flag on a quarantined full-slate training run. Checkpoints carry the export binding, support report, guard, reach manifest and state marker. Scoring uses this provenance automatically. Raw unmasked inference removes query acquisition copies before reference reads. The masked path requires the pinned global roster and exclusions. Candidate order and observations are sealed before labels attach. Missing inverse scores on C1 injections are recomputed on existing fingerprint arrays, and candidate scores are centered before the physics contrast clamp.

36416 caught an argument order error. After correction 36417 passed seven sentinels, 36427 passed 98 tests (.63 GB peak anonymous), and 36437 passed 43 including the fresh raw copy test and isolated package tests (1.24 GB). With synthetic perturbed readouts and source odds enabled, absolute physical gradients were .03894, .06537, .05097, .08256, .01399, .02413 and .04329. Context gradients were .05696, .11962, .04569 and .11168. The respective ranges without source odds were .03801–.11285 and .06921–.14081. Neither branch backpropagated into the other's observations. C1 perturbation preserved physical outputs bitwise and changed the contextual output.

The mirror fit and IsoRefine origin lack a verified exposure audit. Reference counts and neighbor density would evade prior clearing. Those columns and the duplicate physical C1 channels remain disabled. This protects the new inputs within the signed scope. Existing proposal generation, pretrained exposure and final-model transfer need their own audits. No held evaluation, fit or gain claim.

### 2026-12-11 · Integration prediction

Rebase onto A1 context at 6cc60286e, including compact host packing and the Rule 4 trace. Require equality of all fresh static columns with sealed observations, a failed check after perturbation, unchanged gradient sentinels and matching warm-start policies for both A1 and fresh. Expected 15–45 CPU-s on new and overlapping tests, 1–2 GiB resident, two CPUs and 4G cap. Minimum one fresh and one altered trace plus a single round trip of each checkpoint path and import overhead. No new raw measurement or fit.

### 2026-12-11 · Integration check

36457 and 36459 caught the declared-only fixture's missing precursor plan and its incorrect import. With the synthetic plan, 36461 passed 107 tests including A1, cleavage, precursor policy, raw replay traces and compact packing with the same gradients, .67 GB anonymous. Trace checks compare every context and inverse value entering the model with the sealed transformation. Altering a single column fails the trace.

The original signed training roster in the training-slates record uses the same OOF inverse and a separate mask of 30,519 reference exclusions including 617 acquisition exclusions. Its four provenance fields hash to `d5dc0b00caba327c6b0b5c6feb4a3e30c389fc8cba7862ee6fc73050f7b2f091`. Coverage and declared-only variants reuse those inputs, with the registered scan policy and precursor policy checked separately. Extend eligibility to this digest on guarded pack paths only. Predict all combinations preserve the requested profile under the shared CLI and reject mismatched receipts. Recheck combined A1 and fresh training readback with a fixture. Expected 8–20 CPU-s and .6–1.3 GiB resident, minimum one synthetic export plus the four argument checks. Use two CPUs and 4G cap.

### 2026-12-11 · Guarded base export

36468 passed 68 tests in 9.12 s (.62 GB peak anonymous), including the four original-roster policy combinations, combined A1 and fresh readback and missing or changed receipt failures. Apply `--fresh-observations` and optional `--a1-context a1-counts-v1` at the export step of either `training_slates.py` or `augment_acquisitions.py`. The trainer requires the explicit fresh flag and reads A1 automatically. Legacy exports do not satisfy the fresh flag. Both scoring modes inherit their policies from the checkpoint.
