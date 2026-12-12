---
date: 2026-12-12
line: discovery
arm: fit-structure
status: completed
result: "39573 trained two 840-update Structure models, 70,902 FIT owners. 39546 verified all 54,003,408 donor-only comparisons, 15,885 recipient witnesses now sampled, unchanged priors and batches in both fits."
topics: training-recipe, inverse, dev-panels, eval-protocol
code: scripts/discovery/fit_structure_bank.py, scripts/discovery/fit_structure_train.py, scripts/discovery/fit_structure.py, tests/test_discovery_fit_structure.py
scratch: data/tmp/discovery_fit_structure_20261212/
---

## 2026-12-12 · Does a matched FIT producer still learn with the opposite family's catalogue rows available?

Search for 38515 and 39469 found [the original matched Structure producer](2026-12-12_discovery_rel-oof.md) and [the selection dependency](2026-12-12_discovery_fit-prior-exposure.md). The two donor pools were disjoint in positive families. Their common catalogue sampler removed positives of the recipient family too. Correct the training input to synthetic menus. Neither this dependency nor the refit measures leakage in external evaluation or the public score.

Hold fixed 38515's TRAIN FIT roles, model initialization, physical spectra, composition grouping, owner permutation, optimizer, width partition algorithm, 24 complete passes, PCG64 domains and population weighting rule. A sampler per route receives the complete public catalogue intervals at the supplied formulas plus only its own donor witness slots. Remove just those slots. Preserve the 32-way first draw, then the disjoint rotated draw with explicit wraps. Unsupported formulas emit zero draws. Bind donor identities, support, population weights, all 24 address maps, source digests, nested roles, weights and priors. No held labels in the proposal, no receiver measurements, no protected evaluation data, no prior-model initialization. Score each owner with the replica trained on the opposite fold pair. Independent exact reconstruction and FIT menu generation are separate records.

Predict the 39469 counterfactual exactly, including 54,003,408 unshared comparisons and 15,885 opposite-family contacts. Predict identical ordered physical draws on every unaffected donor formula, identical positive batches and priors, and final sampled training NLL .017–.027 compared with .02062 and .01899. Prediction for independent downstream supplied-formula FIT RR@25 is .469 ± .007 vs .471986. The observed .987 best-wrong exposure ratio offers limited evidence for actual memorization of exclusions. This prediction concerns internal training menus only.

### Admission and floor

CPU through cpujob with two threads. Fixtures 3 GiB and 22s, forecast .001 CPU-h, .9 GiB peak RSS vs .5 GiB imports. Issue both schedules from existing complete FIT catalogue, 4 GiB and 36s, forecast 8–16 CPU-s, 1.5 GiB RSS, 1.2 GiB anonymous. A minimum of one import, 25,124 composition samples and roughly 19M signed ordinal writes, .8 GiB RSS and 3s. Nested source plan forecast .001 CPU-h and 1 GiB RSS vs 1.4s and .8 GiB in 38500. No duplicated structure features. Use the existing packed catalogue, compact ordinals and bounded DMA buffers.

Profile real optimizer, both complete physical roles, two epochs per role, no checkpoint. Verify gathered addresses including boundaries above 2³² bytes. Priority 2 mlq and gpuscope with 2 CPUs, 5 GiB host, 25 GiB device and 40s limit. Forecast 18–30 GPU-s, .007 CPU-h, 3.2 GiB RSS, 2.7 GiB anonymous and 17–24 GiB reserved vs 38506's 13.8s. Minimum includes 36.7 GB physical catalogue stream at ~5 GB/s, 2.4s replay, two roster and projection checks, .4 GB parameters plus optimizer, gradients and 1,152 bytes per distinct drawn row. Forecast full 49–61 GPU-s, .016 CPU-h, 3.8 GiB RSS (controller physical role verification), 2.7 GiB anonymous vs ~30s optimization and one bank read. Revisit after profile.

### 2026-12-12 · Signed proposals and independent reconstruction

39537 passed 14 tests including physical parity on unchanged groups, wraps, exhausted groups, missing witnesses, a changed held group, invalid direct positives and swapped roles. 39539 issued [the support receipt](../../data/tmp/discovery_fit_structure_20261212/bank/receipt.json) SHA-256 `472c449a0ba29a8c94e01712fc39e4bdd4a569e979028f946c0453ad789cbb3b` at 3.989 process CPU-s, 1.198 GiB peak RSS and .734 GiB sampled anonymous. The release holds only ordinal maps and metadata for 7,070,358 and 7,001,748 sampled catalogue slots. 39546 [independently reconstructed](2026-12-12_discovery_fit-structure-audit.md) the exact order of all 25,124 active route/formula schedules. Both predictions held exactly. Zero direct witnesses sampled, 15,885 contacts with recipient answers, 54,003,408 training comparisons. Exposure is conditional on formula and assignment.

39558 authenticated the physical roles and sealed training pin `c4aa87c492410d6ff8ab4edb1a839c9001b64198148c8cc72d36b0b3a9539e0d` at 1.388 process CPU-s, .809 GiB peak RSS and .367 GiB sampled anonymous. 39559 passed all 16 tests including wrong draw maps, priors, private support masking, swapped positive schedules and changed shared-cache contents. Both fixture calls had .43 GB peak sampled anonymous, 2.28 and 2.55 pytest seconds. The only persistent device copy across routes is the packed public feature cache. Per-route maps restrict accessible rows. Unused cached addresses have family -1 and weight zero. The trainer binds 38524's independently reconstructed prior digests and 38515's exact owner permutations. No old weights or predictions enter either fit.

### 2026-12-12 · Profile and transfer correction

39561 passed both route scopes and all sampled 64-bit packed-address checks. The union covered 11,288,858 distinct public slots. Graph padding 4.78% and 5.75%, projected comparisons 9,531,808 and 9,449,840. Warm epochs .609 and .610s, allocated 16.03 GiB and reserved 21.03. Elapsed 29.034s, scope CPU 25.343s with peak .99 CPU, sampled anonymous 2.424 GiB, worker RSS 2.808 GiB. Cache setup 16.984s for 8.327s direct feature reads. The Python-int boundary in a repeated searchsorted on 11.29M int32 slots risks 486 whole-array promotions to int64. Compute all cuts by one vector search before the final fit.

Predict exact output parity and >100x faster cut calculation. Compare old and new on a representative 1M-row span with 44 tiles, validate the final source on synthetic edge cases including the final short tile. Use cpujob one thread 3 GiB 22s each for the measured cuts, fixtures and rebind. Forecast 1–5 CPU-s per call, .9 GiB RSS versus .48 GiB minimum import. Full run forecast 51–62 GPU-s, .016 CPU-h, 3.8 GiB controller RSS, 2.8 GiB worker RSS, 2.5 GiB anonymous, 21–23 GiB device. Measured minimum ~29.3s replay plus ~8.3s descriptor read, ~3.8s paired setup, process initialization, physical stream authentication and 797 MB serialization. Use priority 2 mlq and gpuscope, 2 CPUs, 5 GiB host, 25 GiB VRAM, 75s covering observed setup variability. Verify via the subsequent FIT issuer's load of both complete nested parents.

### 2026-12-12 · Remove repeated promotion of the slot vector

39568 passed 21 fixtures with .44 GB peak sampled anonymous. 39569 sealed final training pin `367bfa98a7980feae9f071dbe12868815b0830044f408fe60c632a2c66d1139c` in 1.309 CPU-s with .812 GiB peak RSS. 39570 interleaved scalar and vectorized boundary calculations at 961,188 occupied slots, 44 tiles. Exact parity. Scalar 7.470 and 4.088 ms versus 31.53 and 12.63 microseconds for one vector search. Process 1.111 CPU-s, .814 GiB peak RSS. 39573's cache setup took 8.827s including 7.705s descriptor reads. The profile used 16.984s including 8.327s reads, so the non-read portion fell by 7.535s. Host contention can change that difference between processes.

### 2026-12-12 · Two matched donor-only Structure releases

39573 trained both 99,640,320-parameter models. [Checkpoint receipt](../../data/tmp/discovery_fit_structure_20261212/fit.json) SHA-256 `663d21efae0d06751a1f62ccc42fa5ad76a365e9cb4dd5277105d10b4039e4f6`. Complete release 989,929,593 bytes including 189,294,415 for both proposals. The [consumer](../../scripts/discovery/fit_structure.py) returns the same FIT owner order and route vector as 38515. All signed source, role, owner, group, prior, proposal, parameter-count, training-step and permutation checks passed. Both fits' second-epoch vectors exactly equal the profile outputs after the transfer change.

| Route | Donor folds | Owners | Scans | Formulas | Steps | Final sampled training NLL | 38515 NLL | Training GPU-s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3,4 | 35,626 | 212,010 | 12,631 | 840 | .020095 | .020623 | 16.131 |
| 1 | 1,2 | 35,276 | 212,010 | 12,493 | 840 | .020905 | .018995 | 14.807 |

Both values were inside forecast. The denominator populations and sampled rival identities changed, so a loss difference cannot measure leakage or generalization. [FIT issuance](2026-12-12_discovery_fit-structure-issue.md) owns nested restoration and the held-family score. No external development or public labels were accessed.

Elapsed 56.150s, 48.462 scope CPU-s, 3.663 GiB controller RSS and 2.680 GiB worker RSS, 2.383 GiB peak sampled anonymous, 16.026 GiB device allocated and 21.025 GiB reserved. Peak one CPU. File-backed pages at anonymous peak 2.299 GiB brought the scope to its high watermark and mlq counted 11,524 reclaims. Physical role verification and serialization account for most elapsed time outside optimizer and bank setup. Prefer one CPU for the same synchronous schedule, and retire the parent's sequential file mappings in a future physical validator. Correction to the 39570 sample size above, range(0, 44 × 65,536 − 23, 3) has 961,187 occupied slots.

### 2026-12-12 · Independent consumption and score

[39580 and 39600](2026-12-12_discovery_fit-structure-issue.md) verified both complete nested roles, restored finite weights and matched both exact scoring paths over 360,990,403 positions. Supplied-formula FIT RR@25 moved from .471986 to .471485, simultaneous difference −.000501 [−.002579,+.001578]. The absolute result was within forecast. This corrects the proposal dependency while leaving the aggregate score closely matched. The two models agreed on only 61.2% of first choices. Refresh downstream training ranks rather than mixing the menus.
