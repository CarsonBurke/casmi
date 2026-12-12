---
date: 2026-12-11
line: board
arm: panel-spectra
status: completed
result: "530,024 approved acquisitions and 87,000,214 peaks agree across both stores in 348 complete-owner blocks. Metadata spec_id would recover zero correct positions. Native Writer verified on first block. No training."
topics: eval-protocol, dev-panels, shortcut-leakage, data-sources
code: scripts/discovery/panel_spectra.py
scratch: data/tmp/panel_spectra_20261211/
---

## 2026-12-11: panel-spectra (board)

### 2026-12-11 · Before any physical measurement

Records search for panel-allowlist, prospective-refit, raw queries and panel-feasibility found [37611](2026-12-11_board_panel-allowlist.md), [37422](2026-12-11_board_panel-feasibility.md), the [prospective refit](../reports/prospective-refit-2026-12-11.md) and [raw reader](2026-12-11_v34_raw-reader.md). [Data registry](../data.md) documents the corpus SpectrumStore and its open-library extension. Can an upstream producer receive only the approved physical observations, without owner expansion, and detect altered peak arrays or metadata before consuming any block? Predict 88,940 complete owner bags with 530,024 approved scans, identical selected masses, intensities and collision energies across the common corpus and open-library prefix. Expect all registered adducts because the approved set is inside historical writer admission. Verify counts and exact typed block content. Compare the approved projection to the native writer Acquired preprocessing without loading historical packs, training or scoring.

Read only the immutable training allowlist and selected physical rows in the corresponding SpectrumStores. Hash registered source metadata and namespace files as whole opaque bytes for authentication. Use only the approved scan positions for metadata projection, peak offsets, masses, intensities and energy values. Validate the source and pair mapping before peak reads. Avoid opening any protected inputs, exposure rows, previous packs, cohorts, training labels, prior outputs or held mapping. Synthetic negative fixtures must reject changed offsets, rows, owner labels, content, namespace and block substitutions. Publish at most a small aggregate receipt of digests for complete owner blocks. No stored copies of measured data, no evaluation, model execution, weights or promotion.

Metadata verification minimum ~.15 CPU-s/.09 GiB, forecast .4–2 CPU-s and .5 GiB, cpujob 2 CPUs 2G 17s. Pairwise content proof minimum one indexed pass per store, about 2 CPU-s/.25 GiB anonymous plus mapped pages, forecast 3–13 CPU-s (.0037 CPU-h) per full issue, under .9 GiB anonymous and 4.4 GiB RSS with one store mapped at a time. cpujob 2 CPUs 6G 38s. Consumer verification minimum one such pass plus native Writer top-peak preprocessing of a representative complete block. Expect 2–10 CPU-s (.0028 CPU-h), .75 GiB anonymous and 4.4 GiB mapped RSS under the same admission. Fixtures minimum .3 CPU-s/.15 GiB imports, forecast 1–5 CPU-s/.6 GiB, cpujob 1 CPU 2G 23s. Zero GPU.

### 2026-12-11 · Physical identity before content lock

37647 and 37650 authenticated both source namespaces, identical approved metadata and adduct vocabulary `154a3879e57401fd0c7229edbfcfa232cbde5903c299003a767072d74b0eadb6`. .72 CPU-s each, .256/.258 GiB RSS. All approved adduct IDs are in [0,21]. Expect 87,000,214 peaks with 3–512 per scan. **Every approved metadata spec_id differs from its physical scan index.** 37651 (.45 CPU-s, .184 GiB RSS) checked only against the approved pair array. Interpreting those names as positions would point 407,388 outside the allowlist and 122,636 to a different approved owner, zero to the correct one. This is a consumer hazard without a finding of historical misuse.

37660 measured .67 CPU-s, .290 GiB RSS and .219 GiB anonymous for both coordinate projections and a representative owner-complete block of 1,660 approved scans and 270,419 peaks. Freeze `35c2be9c744494e13e6d96ec91065b8e6acdde0645654888ab919903fd34db4a` for typed approved starts and ends before either content pass. The leading block agreed exactly. Compare 348 blocks of up to 256 complete owners, preserving all approved scans and every peak. One digest-only pass, then repeat on publication. Same 6G/38s bound per pass. Receipt includes aggregate digests only.

### 2026-12-11 · Before signed publication

37661 compared every block in both stores. The 25,780-byte receipt SHA-256 is `b2397ccc64e99ae2811cda7d70a36a61c1ca3d51da3e4f2722431062cd97ebdb`. Pin this before writing. 2.57 CPU-s, 3.04 GiB RSS and .190 GiB anonymous. Both mapped stores populated 5.70 GiB of file-backed scope memory, with first-pass mappings released before the second content pass. 37670 passed 13 synthetic fixtures in .348 CPU-s, .106 GiB RSS. Tests include an unapproved recording from an approved owner, same-length span reassignment, owner substitution, changes to raw arrays after opening and worker serialization without source arrays.

### 2026-12-11 · Sealed measurements and consumer verification

37679 repeated the entire cross-store comparison and wrote [receipt.json](../../data/tmp/panel_spectra_20261211/receipt.json) with the predeclared digest. 2.64 CPU-s, 3.04 GiB RSS and .196 GiB anonymous. No copies of spectra persisted. 37681 read and verified all 348 blocks through the [training adapter](../../scripts/discovery/panel_spectra.py). Exactly 88,940 owners, 530,024 approved scans and 87,000,214 raw peaks. 1.98 CPU-s, 3.22 GiB RSS with read-only mapped pages, .207 GiB anonymous. The first 1,660 scans preserved all precursor m/z, adduct and collision-energy values through [Acquired.of](../../src/casmi/aligned/pack.py). The native per-scan 128-peak restriction kept 124,362 of 270,419 peaks. Raw block values remain available. Final [15 fixtures](../../tests/test_discovery_panel_spectra.py) in 37696 include a separately authentic block substituted at another position and changes in owner, scan, peak segmentation and dtype. .385 CPU-s and .106 GiB RSS. Zero GPU.

```sh
scripts/host/cpujob --mem 6G --threads 2 --time-limit 38s --name panel-spectra-issue -- env CUDA_VISIBLE_DEVICES= .venv/bin/python -m scripts.discovery.panel_spectra_issue
scripts/host/cpujob --mem 6G --threads 2 --time-limit 38s --name panel-spectra-read -- env CUDA_VISIBLE_DEVICES= .venv/bin/python -m scripts.discovery.panel_spectra --writer-check
```

### Producer boundary

[Issue](../../scripts/discovery/panel_spectra_issue.py) verifies both corresponding open stores before writing the digest receipt. The [consumer](../../scripts/discovery/panel_spectra.py) authenticates corpus metadata, the structure namespace, the original [positive pairs](2026-12-11_board_panel-allowlist.md), approved peak intervals and the adduct vocabulary at construction. Each requested block is copied into detached immutable arrays and verified before returning. Assign worker subsets by block position. Worker serialization reopens and verifies the source instead of copying unfiltered arrays. No arbitrary physical scan or owner list is accepted.

```python
from scripts.discovery.panel_spectra import TrainingSpectra

data = TrainingSpectra()
for block in data:
    scans, physical_owners = block.scan, block.mol_id
    writer_inputs = block.writer(vocab)
    # Local row i in writer_inputs corresponds to scans[i].
    # Owner j occupies rows block.owner_offsets[j]:block.owner_offsets[j + 1].
```

Supply a separately approved vocabulary for Writer. Use `block.peak_off` for untrimmed m/z and intensity ranges. Never substitute a metadata spec_id for the physical scan position. No builder is automatically migrated. This guard certifies selected physical acquisitions when used, without authenticating transformations, alias joins, training supervision, priors, external references, selection, fold assignment or model ancestry. The two stores share a source, so agreement establishes projection consistency only. No fitting, evaluation, hold export or promotion.
