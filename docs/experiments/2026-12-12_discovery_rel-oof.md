---
date: 2026-12-12
line: discovery
arm: rel-oof
status: completed
result: "38515, 38521 and 38524. Two 840-update Structure fits route all 70,902 FIT queries to the opposite family complement. No crossing positives. All 18,432 prior counts verified."
topics: training-recipe, inverse, dev-panels, eval-protocol
code: scripts/discovery/rel_oof.py, scripts/discovery/rel_oof_train.py
scratch: data/tmp/discovery_rel_oof_20261212/
---

## 2026-12-12 · Family complements for self-selected FIT menus

[38350](2026-12-12_discovery_adaptive-fit.md) reached .576972 supplied-formula RR@25 on family-held TRAIN development with Structure. [38467](2026-12-12_discovery_objective-audit.md) located +.31544 oracle gain in correcting unmeasured rivals. [38206](2026-12-11_discovery_rotation-support.md) supplies 24 draws over 9,808,756 distinct unlabelled alternatives, omitting all FIT positive identities. Training a reader on the full-data projection's FIT leaders would teach the confidence of a model which had seen the answer. Refit that same projection twice on complementary preclosed families.

Use [the physical projection](2026-12-11_discovery_fit-projection.md) of 70,902 FIT owners, 424,020 scans, with no receiver measurements, reserve, evaluation labels or warm start. Models are alternative routes, one per query. Route 0 scores inner folds 1,2 from a model trained on folds 3,4. Route 1 reverses the assignment. Both exclude fold 0. Expect exactly one eligible model per owner, no crossing positive family or acquisition, about 35,450 fitting positives per model with 840 updates at batch size 1024 and 24 complete passes. Use the native nested plan to authenticate each physical role, projected before computing prior, minibatches or gradients. Preserve global formula indexing and the original 32-way rotated draws on retained groups. The shared negative bank is conditional on excluding all FIT identities and hence is not a fresh sample blind to which molecules have spectra. The only shared device arrays are fixed unlabelled alternatives, addressing metadata and correction factors.

Predict final training sampled NLL .025–.065 per owner and downstream OOF RR .535 on FIT supplied formulas versus .576972 from the larger fit on different owners. No reader score or promotion decision here. Judge all resulting menus separately on the correct route.

### Admission forecast

- CPU fixture validation, source/plan sealing and role checks. One or two CPUs via cpujob, 3 GiB cap, 30s per invocation including import variance. Combined .003 CPU-h and 1.1 GiB RSS versus import and roster checks .001 CPU-h / .48 GiB.
- Profile the actual two physical schedules, two complete passes apiece solely for graph costs, validate all projected-address widths, never save partial weights. Use mlq gpuscope 2 CPUs, 5 GiB host, 25 GiB device, limit 41s. Predict 12–21 GPU-s, .006 CPU-h, RSS 3 GiB, anonymous 2.2 GiB and 17–22 GiB device. Minimum about 5s authenticated shared transfer from 38347 and 2.2s replay, 11.3 GB negative bank, 1.6 GB parameter, gradient and optimizer, plus activations. Full forecast 25–34s replay, ~45s including role authentication and publishing, .014 CPU-h, 3.1 GiB RSS vs 2.6 GiB for staged data and model runtime. Revisit from measured profile before full issuance.

### 2026-12-12 · Sealed training roles and profile

38499 made the two immutable role files. A prelaunch code review found numeric parent names rejected by the ancestry reader. 38500 resealed the source with alphabetic parent names before any fit, pin `ed54acaaa6b4e22cc2abcb337f9864e1816fb31f518fcd00b74f3cd2329b8d3e`. Plan generation used 1.39 CPU-s / .789 GiB RSS. 38503 passed all eight [adversarial fixtures](../../tests/test_discovery_rel_oof.py) in 2.48 pytest seconds, .45 GiB sampled anonymous. The physical projector checks every assignment, family and scan before training. Tests perturb excluded positive bits and group membership, break scan completeness and routes, and verify global negative positions and the owner-local prior.

38506 profiled both roles through the real optimizer and four CUDA graph widths each. Route 0 fits 35,626 owners on 212,010 scans over 12,631 compositions. Route 1 fits 35,276 on 212,010 scans over 12,493 compositions. Each of 24 projected epochs contains every local owner exactly once. Total projected alternatives after grouped sharing are 18,981,096 vs 54,002,784 unshared. Bucket padding 4.78% and 5.75% vs 20.14% and 20.10% fixed. Both draw maps match [38214](2026-12-11_discovery_rotation-support.md) SHA `6be220c52d91adb6e553250fa92af2f69de9332055be6f6f9fae66a7a92b70e2`. Worker setup 5.304s and 1.159s from sharing one device upload. Warm epochs .608s and .610s. Elapsed 13.799s, 12.870 scope CPU-s, 2.558 GiB process RSS, 2.130 GiB sampled anonymous, 14.475 GiB device allocated and 19.242 GiB reserved.

Full estimate 29.2s optimization floor plus ~10.4s measured setup, source verification, independent role traversal and 797 MB serialized weights. Forecast 45–54 GPU-s elapsed, .015 CPU-h, 3.1 GiB worker RSS and 3 GiB anonymous. Use mlq gpuscope 5 GiB host, 23 GiB device, 2 CPUs, 66s to allow physical I/O variance. Verify the complete mirrored chain and finite weights in a separate 2 CPU, 4 GiB host, 3 GiB device, 19s call. Forecast 4–8 GPU-s, .002 CPU-h, 1.8 GiB RSS, 1.1 GiB anonymous vs process imports and model check minimum 1.5s /.8 GiB.

### 2026-12-12 · Independent prior read

Prior isolation is important because the positive fingerprints specify 9,216 supervised Bernoulli rates. Before the numerical read, predict exactly 9,216/9,216 coordinates per route recovering the corresponding complement's integer bit counts from the saved smoothed log odds. Rounding the inverse in FP64 should leave less than .02 count maximum error. Compare to the opposite role and report both. Check the owner-to-physical-role map independently of the optimizer and compare with the release digest. No neural inference. CPU via cpujob 1 CPU 3 GiB 23s, forecast .0015 CPU-h 1.6 GiB RSS against physical package authentication and an 82 MB MSB-first bit unpack in chunks, ~2s and 1.1 GiB minimum with imports.

### 2026-12-12 · Two physical receipts and one scoring route per query

38515 trained both complete 99,640,320-parameter Structure replicas. Checkpoint registry [fit.json](../../data/tmp/discovery_rel_oof_20261212/fit.json) SHA-256 `b79804b49111dd485c4960a86c0fdc8a4e547fa35b2930ac7b3ccc2097e1f94f`. The [loader](../../scripts/discovery/rel_oof.py) returns physical owner order, the route vector and both frozen CUDA models. Route SHA-256 `d86e28843d4639a606292461a260bc593f47f35d93eed466d4e0cb74429dd949`. Total release size 800,632,994 bytes.

| Route | Positive folds | Scored folds | Training owners | Scored owners | Updates | Training sampled NLL | Optimizer seconds |
|---|---|---|---:|---:|---:|---:|---:|
| 0 | 3, 4 | 1, 2 | 35,626 | 35,276 | 840 | .02062 | 15.750 |
| 1 | 1, 2 | 3, 4 | 35,276 | 35,626 | 840 | .01899 | 14.780 |

Both training losses were below the forecast interval. These measurements include the expected benefit of fitting fewer examples per network. They do not measure generalization or posterior calibration. 38521 verified all 70,902 assignments, no positive family crossing, both complete physical role chains, strict checkpoint restoration, unchanged prior hashes and all tensor values finite. 38524 [independently reconstructed](../../scripts/discovery/rel_oof_prior.py) the same routes from physical owners and recovered every stored prior count. All 18,432 coordinates rounded to the correct integer, maxima .00149 and .00164 count before rounding. Opposite-role counts differ on 9,030 of 9,216. This validates the aggregate used in training. The shared negative exclusions above remain relevant when interpreting OOF performance.

The full call lasted 47.91s, scope CPU 43.46s, worker RSS 2.50 GiB, controller RSS 3.75 GiB, sampled anonymous 2.13 GiB, device allocated/reserved 14.47/19.24 GiB. The controller's mapped physical acquisition verification raises its RSS above the worker. 38521 used 2.71 CPU-s / 1.48 GiB RSS / .55 GiB anonymous, and 38524 used 1.99 CPU-s / 1.18 GiB RSS / .77 GiB anonymous. CPU peak in profile and verification was one core. Use one CPU and 2 GiB host for a standalone verification. Four files passed Ruff checks and formatting. [Menu issuance](2026-12-12_discovery_rel-issue.md) owns the scoring stage.
