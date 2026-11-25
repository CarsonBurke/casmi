---
date: 2026-11-24
line: simdata
arm: gems-precursor-index
status: completed
result: "GeMS C.0 indexes 20,122,333 precursor masses; the guarded NP pool yields 956.2M 10-ppm pairs across three adduct hypotheses, reaching 80.7% of scans."
topics: data-sources, formula-adduct, np-chemistry, speed
---

## 2026-11-24: gems-precursor-index (simdata)

Index the existing GeMS C.0 shard for subsequent exact-precursor retrieval against the protected NP pool. Keep charge as supplied. The shard lacks named adduct, CE and polarity, so its index carries none of those inferred values. Library-copy propagation remains closed and pseudo-label assignment waits on the simulator gate. [GeMS gate](2026-11-24_lead_gems-spectra-per-molecule-gate.md) · [Raw data registry](../data.md)

**Prediction before building.** Over 99.5% of the 20,122,333 rows have finite positive precursor m/z. Stable exact-mass order, physical HDF5 row IDs and raw int8 charge take about 181 MB. The build touches only the precursor and charge columns, including rows with unknown charge, without opening the spectrum dataset or assigning any chemical key.

**Cost.** Expect 0.006 CPU-h with a minimum of about 0.002 CPU-h for extraction, one sort on the original float32 values and file writes. Estimate roughly 0.75 GiB peak anon and 0.4 GiB minimum for sorting and output, with a 2 GiB cap, one CPU and zero GPU. No additional input is downloaded.

### 2026-11-24 · measured index

`24829` indexed all 20,122,333 scans, from 53.00248 to 1499.98865 m/z. Raw charge is 1 for 50.4% and 0 for 49.6%. The index preserves physical row IDs and the source's float32 m/z; sorting does not improve the source's measurement accuracy. CPU 3.49 s, 0.75 GiB anon and 1.82 GiB inclusive peak. The spectra are untouched. [Index manifest](../../data/tmp/simdata_20261124/gems-c0-mass-v1/manifest.json)

### 2026-11-24 · marginal mass join cost

**Prediction before the CPU count.** A 10 ppm theoretical precursor window, as in the earlier GeMS coverage census, should retrieve at least one unmeasured NP hypothesis for over half of local C.0 scans and produce roughly 0.1–0.4B structure/adduct/scan pairs over protonated, deprotonated, and sodiated monomer hypotheses. Include both raw charge values because neither is a polarity label for this capacity count. Count all three adduct hypotheses without choosing a structure for any scan. Estimate less than 8 CPU-s, minimum about 1.5 CPU-s for six sorted boundary lookups per protected structure and a single streamed scan-count reduction. Peak anon forecast 0.5 GiB, minimum 0.26 GiB for the promoted mass view and scalar range difference. One CPU, 1.4 GiB cap, zero GPU. No spectra, label estimates, or assignments are read or written. [Earlier 10 ppm census](2026-11-20_legacy_ideation-probe-8-gems-coverage-and-organism-tags.md)

`24846` exited without a count because cpujob supplies no stdin to the executed command. Run the recorded script from the experiment scratch path with the same forecast and cap.

`24847` counted 956,210,374 structure/adduct/scan combinations at 10 ppm, above the forecast. Monomer counts were 391.65M for [M+H]+, 320.83M for [M−H]−, and 243.73M for [M+Na]+. At least one combination was possible for 16,238,177 scans (80.7%). Just 1,718,537 scans (8.5%) had a single combination. The 90th percentile was 109 candidates for raw charge 0 and 142 for raw charge 1, with a maximum of 1,422 in each. This is a workload census with three hypotheses and both source charge values. If Stage 1 passes, scoring by precomputed structure/adduct emission and sparse peak intersections avoids repeating a graph-model forward for every window pair. Classifiers and precision still require held measured calibration. The count used 0.83 CPU-s, 0.61 GiB peak anon and 1.28 GiB inclusive peak. [Census](../../data/tmp/simdata_20261124/gems-mass-window-census.json) · [Count script](../../data/tmp/simdata_20261124/gems-mass-window-census.py)
