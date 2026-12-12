---
date: 2026-12-11
line: board
arm: refit-spectra
status: running
result: unknown
topics: inverse, eval-protocol, training-recipe, shortcut-leakage
code: scripts/discovery/refit_spectra.py
scratch: data/tmp/refit_spectra_20261211/
---

## 2026-12-11: refit-spectra (board)

### 2026-12-11 · Before projection

Records search for 37883, panel-spectra, panel-allowlist, sparse encoders and neutral losses found the [nested split](2026-12-11_board_panel-nested.md), [signed physical reader](2026-12-11_board_panel-spectra.md), [training guard](2026-12-11_board_panel-allowlist.md), [denoising](2026-12-01_spec-denoise_v1.md) and [rich-losses diagnostics](2026-12-01_forward-v6_richlosses-phase0.md). The [store registry](../data.md) and 37681 support taking all 87,000,214 measurements without historical models or pack labels. Aim for a compact, shared inverse-model input which combines owner-local recurrence with sharp fragment and loss masses, tolerant nominal evidence, isotope spacing, precursor and adduct context. Use only approved measurements. No global estimates, fitting, new labels, selection, protected inputs, outer assessment or prediction.

Represent each of 88,940 complete approved owners by one sparse, unit-L2 weighted vector with at most 640 tokens in 65,536 bins. Retain physical scans explicitly. Give high- and low-resolution mass evidence separate budgets. Weight each scan by its own total signal before grouping, suppress intact precursor dominance and preserve measured adduct and collision-energy conditions. Avoid sample counts, instrument, library or owner identity as input features. Predict 350–500 active tokens per typical owner, no empty owners, ≤455.4 MB for sparse indices and values. Determine the actual footprint, norm bounds and numerical validity, confirm canonical pair alignment and verify a complete serialized release. No claims on model quality. This input cache permits no access to labels or training outside a declared teacher role.

One mandatory read of the signed TRAIN projection costs about 1.5 CPU-s with .20 GiB anonymous and 3.2 GiB RSS by 37681. Metadata/array validity and representative kernel profile expected 2–7 CPU-s and .45 GiB anonymous. Allow 2 CPUs 6G 30s. Encoding requires one pass over 87M measured peaks, ≤5 token updates per peak plus per-scan context, bounded top-k, a streaming write and SHA-256. Estimate 6–25 CPU-s (.007 CPU-h) including compilation, floor 3 CPU-s, ~.5 GiB anonymous, 4.3 GiB RSS including maps. cpujob 2 CPUs 6G 54s. Independent consumer verification ~.4–2 CPU-s/.7 GiB vs ~.2 CPU-s/.4 GiB floor, cpujob 1 CPU 2G 16s. Synthetic fixtures ~1–7 CPU-s/.5 GiB vs .3 CPU-s/.12 GiB import floor, cpujob 1 CPU 2G 25s. Zero GPU.
