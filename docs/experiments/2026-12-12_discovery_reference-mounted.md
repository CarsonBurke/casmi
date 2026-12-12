---
date: 2026-12-12
line: discovery
arm: reference-mounted
status: running
result: unknown
topics: library-matching, kaggle-serving, shortcut-leakage, inverse
code: scripts/discovery/reference_mounted*.py
scratch: data/tmp/discovery_reference_mounted_20261212/
---

## 2026-12-12 · Index measured public spectra without uploading available observations

Records search for mounted training and whole-key found [40850 and 40865](2026-12-12_discovery_reference-production.md), [39482](2026-12-12_discovery_reference-portable.md) and no existing implementation of a mounted public train sidecar for these references. The measured public release occupies 2.64 GB locally, exceeding remaining dataset capacity. Competition train may be mounted along with test. Preserve all measured memberships and physical links by reading the exact three precursor and peak columns of train, indexed by previously certified ordinals. Verify each used acquisition with its own 128-bit BLAKE2b digest of the cleaned F64 masses and F32 intensities, offsets and precursor checks, keeping equality with B4 a condition of using a contact. Store additional audited public measurements outside competition train directly. Exclude all query or held-role metadata, development rosters and labels. This production-only index never enters any grade. The [measured-library idea](../ideas/in-context-library.md) still requires protection against linked recordings.

Load only nominated keys, then **all** acquisition rows of those keys before comparison. Preserve same-key exclusion even for alternate polarity, carrier and source recordings. Verify 400 test-only exact replay against 40865, no assessment or hidden overlap inference. Count direct and entropy vetoes and how many approved, very strong and near-threshold independent contacts the fixed matcher sees after veto. Report whole-key veto coverage, number of independent keys and effect on candidate prices. Never use a vetoed or copied reference as evidence or alter the 39482 veto. Preserve prior choices and FIT likelihood unchanged.

Forecast <105 MB application, <180k distinct referenced scans for visible, cold mounted 400 within 55 CPU-s plus raw mount costs locally, same 373 vetoes on 361 observations. CPU only. Fixture and profile on a systematic 1/64 of each B4 store across all sources with 2 CPUs 4 GiB 49s via cpujob. Estimate .004 CPU-h, 1.6 GiB RSS, .85 anonymous vs .8 GiB imports, index and ordinal mapping, digest 2.64 GB once and sequential parquet decode. Use profile to price full assembly. Unit tests 1 CPU 2 GiB 30s, .002 CPU-h and .6 GiB RSS vs .0007 CPU-h and .3 GiB library imports. No uploads, no GPU, no local evaluation.

### 2026-12-12 · Sidecar profile

41017 reproduced all 23,659 distributed originals and public extensions over 3,346,669 measured peaks, 13.29s parquet replay, 20.31 process CPU-s and 4.18 GiB RSS. Open extension measurements total 237,870 peaks. Peak anonymous 3.70 GiB greatly exceeded the estimate. The Arrow reader consumed compressed row groups on the heap (the three columns alone are 3 GB on disk) alongside cleaning arrays. Switch to a file-backed map with pre-buffer disabled for the mounted replay. The initial one-time package stage does not use the Arrow peak reader. 41029 sparse fixture with reversed physical ordering, absent scan, extension, empty query and corruption checks passed in .20s. 1s job, no reliable memory samples.

Full stage 2 CPUs 5 GiB cap 45s. Forecast .003–.006 CPU-h, 3.5 GiB RSS and 1.1 anonymous vs 6 CPU-s initial load/metadata and 2.64 GB touched sequentially with ~.7 GiB interpreter and indexed arrays. No GPU. Keep the 40850 program local as the authoritative measured signatures. Use the same law with default raw 0.04 and guarded 0.01 for movement and false-alarm counts. Preserve blind whole-key exclusions and forbid use of held role rosters. Profile 400 raw in isolated mode, estimate 2 CPUs 9 GiB 108s, .012–.019 CPU-h, ~3 GiB anonymous and ~6 GiB RSS vs 41017 13.29s I/O+cleaning and 40865 36.53 CPU-s. Measure loaded fingerprints against original, active and vetoed key counts, and cold timing, peak RSS and anonymous. No label attachment.
