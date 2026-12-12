---
date: 2026-12-11
line: v33
arm: response-energies
status: completed
result: "Measured energy averaging Δ+.02116 [.00572,.03660] on 319 near fold-4 pairs, −.00287 [−.02262,.01687] on 261 near local-0 pairs. Linked changes vs dose Δ−.00575 [−.01936,.00787] on local 0."
topics: forward-model, neural-ranker, training-recipe, compute-infra
---

## 2026-12-11 · Measured collision-energy response

[Original FoldA projection](2026-12-11_v33_response-physics.md) ran 67,400 graph acquisitions in 45.53 scoring seconds. [Physical correction](2026-12-11_v33_physical-correction.md) improved single-acquisition scores on close paired isomers. Its useful shared-intensity residuals suggest a stronger test. Ion intensities shift with energy, while some molecule-specific errors in predicted intensity should cancel across settings. Does a model of those changes improve over averaging calibrated per-acquisition predictions? [Latent collision energy](../ideas/latent-collision-energy.md) warns that nominal energies are instrument dependent. Restrict trajectory comparisons to the same library, domain, adduct and charge. Restrict the primary comparison to the anchor's channel. Report separately the contributions of acquiring additional scans, training on additional conditions, and fitting trajectory evidence.

[Energy roles](2026-12-11_v33_energy-roles.md) supplies copy-guarded role-specific tables. Fit eligible local folds 1–3, check local fold 4, then freeze the complete procedure and refit eligible folds 1–4 before any role-0 projection or scores. These are internal development partitions within the global training fold 1. No reserved owners or model selection on local fold 0. Only one owner's measurements enter a query, with no measured counterpart, no graph identifiers or acquisition order features. Verify candidate exchange negates scores. Freeze x,y graph order, s,t interleaving, and the signed FoldA checkpoint, code, store and peak slots. Access original physical rows only by eligible pair index. Compute only new scans, sharing chemistry across conditions and repeating neither molstore fragmentation nor graph-scan scoring.

### 2026-12-11 · Predictions before computation

Job 36783 reports 33,392 additional fit conditions before quarantine, 28,157 same-channel, covering 12,852 pairs. Predict more than 24,000 eligible same-channel additions and at least 900 near pairs with two eligible energies. On near fold 4 pairs, predict the calibrated mean over same-channel measurements beats the anchor-only score by at least .01 single and improves strict both. Expanded training with balanced weight per molecular pair should reduce single-scan log loss. Predict positive incremental single score for trajectory features versus a matched multi-acquisition fit. Count ties at half on each independent direction, track strict both and exchange, and pair differences by connected component. Neither benchmark predicts a leaderboard point value.

CPU alignment and shape study through cpujob, 4G cap, 2 CPUs, 53 s. Minimum one ordered scan pass and sparse molecule-count reads, ~3 CPU-s/.65 GiB runtime. Forecast 5–18 CPU-s, .9 GiB anonymous and 2.7 GiB RSS. Targeted CPU fixtures via cpujob 3G/2 CPUs/54 s, .55 GiB import floor and 3 CPU-s, forecast 6–20 CPU-s, 1.35 GiB RSS. GPU forecast from 36695 scales to at most 133,568 additional single-graph instances. Floor one pass, ~25–38 busy GPU-s, host runtime plus ~.4 GiB outputs. Forecast 54–105 GPU lease seconds, 36–80 CPU-s (.023 CPU-h), ~2.6–3.3 GiB host anonymous, 4–5 GiB RSS and 4–7 GiB VRAM. Lead launch only after filtered geometry. Same-channel trajectory and physical ablations train on CPU.

### 2026-12-11 · Signed fit geometry and fixtures

36811 and 36852 passed all seven CPU projection and model fixtures. .55 GB peak anonymous, .86 GB including page cache. Exact toy parity of grouped versus independent Forward calls. Eligibility cannot reinsert a quarantined training anchor. Graph swaps, different energy settings, missing predictions, peak duplicates, empty series and conditional calibration parity covered.

36860 audited fit 1ad91f7f from [guard 36837](2026-12-11_v33_energy-roles.md). 46,807 eligible rows, 13,639 original anchors and 33,168 new conditions. 28,066 extra same-channel, including 2,493 across 1,087 near pairs. Reading and checking 66,336 scans, 6,731,299 packed peaks and 2,844,909 selected peaks took 3.66 process CPU-s, .68 GiB peak anonymous and 2.24 GiB peak RSS. Grouping identical molecule pairs across doses reduces 32,654,608 repeated fragments to 12,770,057 gathered, 274 batches to 130. Expanded work up to 255,892 fragments with 124,671 distinct and 582 instances. Keep the top-48 local measurement axis and full-scan global evidence unchanged. Lead launch request for 132,672 new likelihoods is 6G host, 3 CPUs, 9 GiB VRAM, 129s, allowing for warmup and contention.

```bash
mlq submit --json --name casmi-v34-energies-fit --cwd "$PWD" --priority 2 --memory 6G --cpus 3 --vram 9G --time-limit 129s --env XDG_RUNTIME_DIR=/run/user/$(id -u) --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus -- "$PWD/scripts/host/gpuscope" --mem 6G --vram 9 --time-limit 129s -- env CASMI_SRC="$PWD/.worktrees/v34-physics-bound/src" PYTHONPATH="$PWD/.worktrees/v34-physics-bound/src:$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PWD/.venv/bin/python" -m scripts.v33.response_energies_projection --role fit --cohort 1ad91f7ff24f8cc4afd88d4b4dcd3523cacb791686eada841cbcb977e67cacf0 --export
```

### 2026-12-11 · Projected training data and locked comparisons

36877 generated [fit projection](../../data/tmp/v34_energies_20261211/fit/receipt.json) SHA 565b7be2b1dae1bd7aabac934e1e054e6cab246c4663859906c3b0d9eff1528a. 32.81 scoring seconds plus 2.06 loading, 33.32 process CPU-s, 2.71 GiB CUDA allocated, 3.54 reserved, 2.61 GiB host anonymous, 4.99 GiB peak RSS. This is a throughput measurement on the energy expansion, without any controlled contention comparison to the original.

Grade the copy-guarded role with fixed fit/held digests 1ad91f7f and c61b7333. Issue conditional single-scan anchor calibration, calibrated only on eligible anchors. Expanded calibration sees all eligible scans at balanced pair weight, separately score original and average signed margins per same-channel series for both calibrations. Retrain on the group mean, then add collision-dose interactions, then linked intensity changes for shared ions with common support, error centering, and persistent support under each graph. Match adjacent energies and endpoints by mutual closest mass under the existing 30 ppm/.003 criterion. A missing prediction cannot count as correct intensity. Never link across channels. Distinct acquisitions remain a single owner-pair vote. All calibrations use the same prior relative likelihood, correction penalty and 4x vs 1x close-pair weighting as [the original calibration](2026-12-11_v33_physical-correction.md). Primary estimand is near-pair single difference for trajectory versus dose, plus measurement effect of base mean versus single anchor. Track group-average calibration separately. Report cluster-robust linearized 95% paired intervals by connected component, descriptive under multiple comparisons. No alternative selection in the final fit. Run both fits before inspecting any fold-4 results. Sign source hashes, training projection, role digests and complete models before role-0 projection or grading.

CPU fixtures 3G/2 CPUs/54s as before. Through cpujob 5G cap, 2 CPUs, 143s, analytic minimum one 4M-peak pass plus optimizer matrix iterations, ~7 CPU-s at memory bandwidth and .8 GiB runtime including outputs. Forecast 23–78 CPU-s (.022 CPU-h), 1.6 GiB anonymous and 2.7 GiB RSS. No GPU work in fitting. Retain signed margin and model files, no per-epoch copies of projected evidence.

### 2026-12-11 · Internal fold 4 read and freeze

36920 passed all nine fixtures, including replacing internal validation inputs with adversarial values without any change in learned weights. 36924 produced [internal report](../../data/tmp/v34_energies_20261211/internal.json) d78ff43b, per-pair margins 27748685 and [sealed fit](../../data/tmp/v34_energies_20261211/frozen.json) e69e02ea5be4e34792b1bb5063928f3be6a12169866bee5833d7b810e59333ce. 93,614 independent acquisitions, 31,538 series across both owners. Reused 1,194,730 original eligible peak rows and read 2,844,909 new ones. Read 2.30 s, 100 single-scan and 164 series features in 3.08 s, both fits in 2.03 s, grade .14 s. Process 9.57 CPU-s and 2.08 GiB RSS, .76 GB anonymous.

| Internal close pairs | Single | Both | Exchange | NLL |
|---|---:|---:|---:|---:|
| Raw anchor | .86285 | .73041 | .93103 | .48568 |
| Raw mean | .87304 | .75235 | .95611 | .48103 |
| Calibrated anchor | .85502 | .72727 | .91536 | .27459 |
| Calibrated mean | .87618 | .76176 | .95611 | .25459 |
| Expanded, anchor | .85658 | .73041 | .91223 | .27428 |
| Expanded, mean | .87774 | .76176 | .95298 | .25372 |
| Group mean fit | .87931 | .76489 | .94357 | .25022 |
| Group plus dose | .87461 | .75862 | .93730 | .24621 |
| Group plus dose and trajectories | .87147 | .75549 | .93103 | .24800 |

319 near pairs, 227 components, 293 pairs with additional same-channel settings. Calibrated mean minus anchor +.02116 [.00572,.03660], gains/losses 17/5. Trajectory minus dose −.00313 [−.01385,.00758], gains/losses 5/7. Calibrated mean minus anchor for all 3,511 internal pairs +.00299 [.00109,.00489]. The result supports additional measurements. The error reduction from linked intensity changes is unresolved. No changes to the frozen arms.

Local role 0 is a separate component split within the development pairs. Once the lead authorizes, project held digest c61b7333 under that exact fit seal, then grade once on CPU. No global confirmation data. Budget from 36877 scaled to at most 31,500 new likelihoods. Minimum ~6 GPU-s and 1 GiB plus model, forecast ~11–23 GPU-s, 10–23 CPU-s, 2.4 GiB anonymous and 3.8 GiB RSS, 3.6–5 GiB VRAM. Request 5G host/3 CPUs/6 GiB VRAM/62s for launch variance. Grade via cpujob 4G cap/2 CPUs/39s, ~3 CPU-s/.6 GiB imports and I/O minimum, forecast 5–13 CPU-s, .9 GiB anonymous, 2 GiB RSS.

```bash
mlq submit --json --name casmi-v34-energies-held --cwd "$PWD" --priority 2 --memory 5G --cpus 3 --vram 6G --time-limit 62s --env XDG_RUNTIME_DIR=/run/user/$(id -u) --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus -- "$PWD/scripts/host/gpuscope" --mem 5G --vram 6 --time-limit 62s -- env CASMI_SRC="$PWD/.worktrees/v34-physics-bound/src" PYTHONPATH="$PWD/.worktrees/v34-physics-bound/src:$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PWD/.venv/bin/python" -m scripts.v33.response_energies_projection --role held --cohort c61b733316f7a6f5d563b503ec908af22b6a5674200ec3e3706088a6986ade82 --seal e69e02ea5be4e34792b1bb5063928f3be6a12169866bee5833d7b810e59333ce --export
```

### 2026-12-11 · Deployment feasibility preregistration

[Physical transfer](2026-12-11_v33_physical-transfer.md) found full physical overrides costly on Direct comparisons. [Portable issuer](2026-12-11_v33_issue-physical.md) achieved .140 CPU-s for 9,212 independent calibrated votes. For the frozen energy reader determine how often those votes support two distinct settings sharing a recorded source, domain, adduct and charge. Treat unavailable source fields or CE as unknown, record a separate count with adduct and polarity alone, and never infer a repeated source from missing fields. Respect the one-owner and one-candidate-pair boundary, prohibit links between channels. Count same-dose repeats separately. Verify sign equivariance and measure CPU overhead reading existing FoldA arrays. No transfer labels, judge, fitting or margin exports. Predict less than two CPU-s warm for the full reduction and zero sign changes after candidate exchange. CPU compatibility is not a runtime measurement on native Kaggle T4. Check under cpujob 4G/2 CPUs/47s, one read and .6 GiB runtime/~3 CPU-s imports minimum, forecast ~6–17 CPU-s, 1.6 GiB RSS. Fixture coverage under the existing targeted budget.

### 2026-12-11 · Signed local role 0 read

36948 produced [held projection](../../data/tmp/v34_energies_20261211/held/receipt.json) edf78599 over 7,829 new conditions, 31,316 graph acquisitions, 30 batches and 668,698 selected peaks. 13.39 scoring seconds, 15.41 CPU-s, 2.66 GiB allocated, 3.81 GiB reserved, 2.30 GiB host anonymous, 3.84 GiB peak RSS. 36956 verified seal and projections and produced [held report](../../data/tmp/v34_energies_20261211/held.json) 00e11271 with [paired margins](../../data/tmp/v34_energies_20261211/held.npz) c22deae9. 4.18 CPU-s, 1.56 GiB RSS. No refit. Unchanged denominator of 261 close pairs, 214 components, 243 with same-channel additional measurements.

| Local 0 close pairs | Single | Both | Exchange | NLL |
|---|---:|---:|---:|---:|
| Raw anchor | .84004 | .69732 | .90421 | .51732 |
| Raw mean | .86782 | .74330 | .94253 | .51002 |
| Calibrated anchor | .86494 | .74330 | .90421 | .31293 |
| Calibrated mean | .86207 | .73946 | .92720 | .29419 |
| Expanded, anchor | .85920 | .73563 | .90038 | .31214 |
| Expanded, mean | .86398 | .74330 | .92720 | .29388 |
| Group mean fit | .86207 | .73946 | .93103 | .28989 |
| Group plus dose | .86973 | .75862 | .92337 | .28244 |
| Group plus dose and trajectories | .86398 | .74713 | .92337 | .28443 |

The fold-4 single gain of calibrated averaging did not replicate. Local role 0 difference −.00287 [−.02262,.01687], gains/losses 13/15. Both partitions improved exchange ordering and NLL with the additional measurements. Dose interactions improve NLL on both folds, but the near sign gain over grouped features here is .00766 [−.00154,.01686] and reverses on fold 4. Linked trajectories versus dose −.00575 [−.01936,.00787], gains/losses 5/8. The match-only top-48 design omits changing ions that fall outside the selection. No evidence for promoting that complexity. All 3,204 independent local pairs, calibrated mean Δ+.00140 [−.00056,.00337]. No global confirmation read.

The deployment input inspection found the signed Direct adapter does not preserve measured instrument IDs. The physical training and paired reads above are unaffected. [Source correction](2026-12-11_v33_response-domains.md) records the instrument audit before any downstream interpretation.

### 2026-12-11 · CPU deployment cost

37129 passed 12 fixtures. 37131 [readout](../../scripts/v33/response_energies_deploy.py) used [the corrected tape](2026-12-11_v33_response-domains.md) with no judge. Raw transfer exposes instrument, adduct and charge, but no library identity. Exact training-channel support is consequently unknown. Under the observable proxy, 2,211/3,499 duels have two distinct doses within one instrument, charge and adduct. Ignoring instrument raises the count to 2,293. All 9,212 votes have known CE, 164 are repeats, and 6,394 occupy the 2,454 multi-dose groups. Only the timing probe uses this weaker grouping. Grouped, dose and trajectory readouts together took .267 s, .237 s in reverse order with different batch boundaries, worst discrepancy 8.88e−16, zero sign failures. 3.87 CPU-s and 1.07 GiB RSS including input reads. No new scores issued. Timing excludes Forward and is local host cost, without a native T4 test.

Keep [the projection](../../scripts/v33/response_energies_projection.py), [series reader](../../scripts/v33/response_energies_series.py), [model](../../scripts/v33/response_energies_model.py) and [fit](../../scripts/v33/response_energies_fit.py) with 461 MiB in data/tmp/v34_energies_20261211. The first extension to test in a future fit is response of ions that cross the visibility threshold. The current common-ion trajectory restricts its training gradient to ions detected at both energies and cannot learn disappearance.
