---
date: 2026-11-24
line: simdata
arm: gems-precursor-index
status: completed
result: "All 20,122,333 GeMS C.0 acquisitions index successfully by exact precursor m/z; 10,144,741 carry charge 1 and 9,977,592 charge 0."
topics: data-sources, formula-adduct, np-chemistry, speed
---

## 2026-11-24: gems-precursor-index (simdata)

Index the existing GeMS C.0 shard for subsequent exact-precursor retrieval against the protected NP pool. Keep charge as supplied. The shard lacks named adduct, CE and polarity, so its index carries none of those inferred values. Library-copy propagation remains closed and pseudo-label assignment waits on the simulator gate. [GeMS gate](2026-11-24_lead_gems-spectra-per-molecule-gate.md) · [Raw data registry](../data.md)

**Prediction before building.** Over 99.5% of the 20,122,333 rows have finite positive precursor m/z. Stable exact-mass order, physical HDF5 row IDs and raw int8 charge take about 181 MB. The build touches only the precursor and charge columns, including rows with unknown charge, without opening the spectrum dataset or assigning any chemical key.

**Cost.** Expect 0.006 CPU-h with a minimum of about 0.002 CPU-h for extraction, one sort on the original float32 values and file writes. Estimate roughly 0.75 GiB peak anon and 0.4 GiB minimum for sorting and output, with a 2 GiB cap, one CPU and zero GPU. No additional input is downloaded.

### 2026-11-24 · measured index

`24829` indexed all 20,122,333 scans, from 53.00248 to 1499.98865 m/z. Raw charge is 1 for 50.4% and 0 for 49.6%. The index preserves physical row IDs and the source's float32 m/z; sorting does not improve the source's measurement accuracy. CPU 3.49 s, 0.75 GiB anon and 1.82 GiB inclusive peak. The spectra are untouched. [Index manifest](../../data/tmp/simdata_20261124/gems-c0-mass-v1/manifest.json)
