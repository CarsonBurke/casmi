---
date: 2026-12-11
line: board
arm: panel-spectra
status: planned
result: unknown
topics: eval-protocol, dev-panels, shortcut-leakage, data-sources
code: scripts/discovery/panel_spectra.py
scratch: data/tmp/panel_spectra_20261211/
---

## 2026-12-11: panel-spectra (board)

### 2026-12-11 · Before any physical measurement

Records search for panel-allowlist, prospective-refit, raw queries and panel-feasibility found [37611](2026-12-11_board_panel-allowlist.md), [37422](2026-12-11_board_panel-feasibility.md), the [prospective refit](../reports/prospective-refit-2026-12-11.md) and [raw reader](2026-12-11_v34_raw-reader.md). [Data registry](../data.md) documents the corpus SpectrumStore and its open-library extension. Can an upstream producer receive only the approved physical observations, without owner expansion, and detect altered peak arrays or metadata before consuming any block? Predict 88,940 complete owner bags with 530,024 approved scans, identical selected masses, intensities and collision energies across the common corpus and open-library prefix. Expect all registered adducts because the approved set is inside historical writer admission. Verify counts and exact typed block content. Compare the approved projection to the native writer Acquired preprocessing without loading historical packs, training or scoring.

Read only the immutable training allowlist and selected physical rows in the corresponding SpectrumStores. Hash registered source metadata and namespace files as whole opaque bytes for authentication. Use only the approved scan positions for metadata projection, peak offsets, masses, intensities and energy values. Validate the source and pair mapping before peak reads. Avoid opening any protected inputs, exposure rows, previous packs, cohorts, training labels, prior outputs or held mapping. Synthetic negative fixtures must reject changed offsets, rows, owner labels, content, namespace and block substitutions. Publish at most a small aggregate receipt of digests for complete owner blocks. No stored copies of measured data, no evaluation, model execution, weights or promotion.

Metadata verification minimum ~.15 CPU-s/.09 GiB, forecast .4–2 CPU-s and .5 GiB, cpujob 2 CPUs 2G 17s. Pairwise content proof minimum one indexed pass per store, about 2 CPU-s/.25 GiB anonymous plus mapped pages, forecast 3–13 CPU-s (.0037 CPU-h) per full issue, under .9 GiB anonymous and 4.4 GiB RSS with one store mapped at a time. cpujob 2 CPUs 6G 38s. Consumer verification minimum one such pass plus native Writer top-peak preprocessing of a representative complete block. Expect 2–10 CPU-s (.0028 CPU-h), .75 GiB anonymous and 4.4 GiB mapped RSS under the same admission. Fixtures minimum .3 CPU-s/.15 GiB imports, forecast 1–5 CPU-s/.6 GiB, cpujob 1 CPU 2G 23s. Zero GPU.
