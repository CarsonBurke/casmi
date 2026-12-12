---
date: 2026-12-11
line: board
arm: refit-spectra
status: completed
result: "88,940 TRAIN owners from 530,024 scans produce 48,222,498 sparse entries in 389,680,110 bytes. Mean fragment and loss squared-norm share 83.44%, zero byte-identical vectors. No model grades."
topics: inverse, eval-protocol, training-recipe, shortcut-leakage
code: scripts/discovery/refit_spectra.py
scratch: data/tmp/refit_spectra_20261211/
---

## 2026-12-11: refit-spectra (board)

### 2026-12-11 · Before projection

Records search for 37883, panel-spectra, panel-allowlist, sparse encoders and neutral losses found the [nested split](2026-12-11_board_panel-nested.md), [signed physical reader](2026-12-11_board_panel-spectra.md), [training guard](2026-12-11_board_panel-allowlist.md), [denoising](2026-12-01_spec-denoise_v1.md) and [rich-losses diagnostics](2026-12-01_forward-v6_richlosses-phase0.md). The [store registry](../data.md) and 37681 support taking all 87,000,214 measurements without historical models or pack labels. Aim for a compact, shared inverse-model input which combines owner-local recurrence with sharp fragment and loss masses, tolerant nominal evidence, isotope spacing, precursor and adduct context. Use only approved measurements. No global estimates, fitting, new labels, selection, protected inputs, outer assessment or prediction.

Represent each of 88,940 complete approved owners by one sparse, unit-L2 weighted vector with at most 640 tokens in 65,536 bins. Retain physical scans explicitly. Give high- and low-resolution mass evidence separate budgets. Weight each scan by its own total signal before grouping, suppress intact precursor dominance and preserve measured adduct and collision-energy conditions. Avoid sample counts, instrument, library or owner identity as input features. Predict 350–500 active tokens per typical owner, no empty owners, ≤455.4 MB for sparse indices and values. Determine the actual footprint, norm bounds and numerical validity, confirm canonical pair alignment and verify a complete serialized release. No claims on model quality. This input cache permits no access to labels or training outside a declared teacher role.

One mandatory read of the signed TRAIN projection costs about 1.5 CPU-s with .20 GiB anonymous and 3.2 GiB RSS by 37681. Metadata/array validity and representative kernel profile expected 2–7 CPU-s and .45 GiB anonymous. Allow 2 CPUs 6G 30s. Encoding requires one pass over 87M measured peaks, ≤5 token updates per peak plus per-scan context, bounded top-k, a streaming write and SHA-256. Estimate 6–25 CPU-s (.007 CPU-h) including compilation, floor 3 CPU-s, ~.5 GiB anonymous, 4.3 GiB RSS including maps. cpujob 2 CPUs 6G 54s. Independent consumer verification ~.4–2 CPU-s/.7 GiB vs ~.2 CPU-s/.4 GiB floor, cpujob 1 CPU 2G 16s. Synthetic fixtures ~1–7 CPU-s/.5 GiB vs .3 CPU-s/.12 GiB import floor, cpujob 1 CPU 2G 25s. Zero GPU.

### 2026-12-11 · Before release

37887 checked all 87,000,214 approved measurements in 1.50 CPU-s, 3.03 GiB RSS and .170 GiB anonymous. All positive finite ordered masses, intensities and precursors, positive scan totals and no infinite energy. 37891 rejected an untyped empty heap at compile time. With typed entries, 37892 used 3.18 CPU-s, .434 GiB RSS and .240 GiB anonymous. The four complete profiled blocks averaged 539–559 active tokens, more than forecast. Largest row 625. Worst squared norm error below 2e-7. Warm cost .036–.040 CPU-s per 256 owners; full forecast about 16 CPU-s. Replace the dynamically keyed sort by equivalent ascending token tuples to preserve Numba disk caching. The eight budgets are 128 high-resolution fragments, 128 high-resolution losses, 100 nominal each, 16 precursor masses, 48 isotope-pair bins, 96 polarity-specific fragments and 24 adduct and energy conditions. Keep the 640 cap. Use 2 CPUs 6G 54s for the full projection, staging verified immutable blobs before publication. A top-k weight tie favors the lower bin.

### 2026-12-11 · Measured release and planned label-free diagnostic

37896 streamed all measured owners and verified the staged sparse arrays against the physical allowlist. 16.37 CPU-s, 3.26 GiB RSS and .562 GiB anonymous. 88,940 owners, 530,024 scans and 48,222,498 active features. Mean 542.19 per owner, minimum 10, quartiles 561/606/608, maximum 626. This is denser than the prediction while inside budget. [Receipt](../../data/tmp/refit_spectra_20261211/receipt.json) SHA-256 `1749ccdc3289b2d3fb28036f78e7ce365a465101e45be1805e0aa1fc659ef611`. Pin the digest before allowing consumer loads or rebuilds. 37899 independently loaded the pinned release and checked exact alignment of a 2,048-owner complete-role subset including unchanged CSR values in .565 CPU-s, .492 GiB RSS. 37914 passed all 27 [synthetic fixtures](../../tests/test_discovery_refit_spectra.py). Replaced a deprecated dtype mutation in the fresh-header test with identity checks. 37915 passed all 27 without warnings, .570 CPU-s and .270 GiB RSS.

Before any further read, check for exact owner-vector collisions and precursor/context domination using only the signed sparse inputs. No labels or downstream outcomes. Predict <1% overlaps on exact index and float bytes, average fragment + loss squared norm share >60% and a nonzero subset dominated by the precursor and acquisition context. These quantities describe numerical distinguishability only. Compute SHA-256 once per owner on its two aligned CSR slices. Sum squared weights by the eight fixed ranges. Minimum one verified load and linear pass ~.8 CPU-s / .43 GiB, forecast 1–4 CPU-s / .65 GiB, cpujob 1 CPU 2G 17s. Zero GPU, no artifacts or encoder changes.

### 2026-12-11 · Numerical checks and consumer contract

37920 read the signed sparse observations in 1.35 CPU-s, .603 GiB RSS. Zero exact index-plus-value byte collisions among 88,940 approved owners. Largest absolute squared-norm error 1.06e−7. Mean squared-norm shares were 33.57% and 24.72% fine fragments and losses, 15.05% and 10.11% nominal fragments and losses, 5.47% neutral precursor, .69% isotope spacing, 9.60% polarity-specific fragments, .80% adduct and energy conditions. Only 13 owners placed over half the squared norm on precursor and acquisition context. Spacing indicators appeared in 85,216 owners. Their frequency alone cannot identify isotopes. Exact vector uniqueness cannot establish discrimination on new chemistry or among competing structures.

The [encoder](../../scripts/discovery/refit_spectra_features.py) takes the square root of the within-scan intensity share. It attenuates the intact-ion region for singly charged measurements and encodes losses conditional on preserved charge. The fixed 65,536-bin dictionary shares fragment and loss evidence across adducts and adds separate polarity interaction terms. Each owner sums all scans before deterministic channel caps and final normalization. No class frequencies, fold-dependent statistics or training keys contribute to the feature vectors.

[Issuer](../../scripts/discovery/refit_spectra_issue.py) writes only `data/tmp/refit_spectra_20261211/` (389,680,110 bytes total). The [loader](../../scripts/discovery/refit_spectra.py) authenticates every file, encoder and measurement pins, physical scan pairing, strict sparse ordering, nonempty rows and unit norms. Rebuilds must reproduce the pinned receipt and leave existing verified data intact.

```sh
scripts/host/cpujob --mem 6G --threads 2 --time-limit 54s --name refit-spectra -- env CUDA_VISIBLE_DEVICES= .venv/bin/python -m scripts.discovery.refit_spectra_issue
```

```python
from scripts.discovery import refit_spectra

all_train = refit_spectra.load()
pairs = plan.fit_rows(teacher)
physical_owner_rows = all_train.row_ids(pairs)
fit = all_train.for_fit(pairs)
```

Supply the applicable verified 37883 plan and omitted-fold teacher tuple. Each role must contain complete owners and unique physical pairs sorted by scan. The loader checks exact physical membership. A trainer must also verify that the selected role is the declared teacher complement and that target owners agree exactly. The role subset retains the original release digest. Bind its precise role separately. The CSR arrays are `indptr` int64, `indices` int32, `values` float32. The physical axes are ascending `owners` uint32, `owner_offsets` int64 and per-owner ascending `scan` uint32. No training, label join, grade or held projection occurred in this experiment.
