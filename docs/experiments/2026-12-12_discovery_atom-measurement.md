---
date: 2026-12-12
line: discovery
arm: atom-measurement
status: completed
result: "41202/06 signed 69,648,363 FIT, 389,815 historical and 1,454,249 prospective peaks. 60,174,330 FIT peaks below 1% base. Only prospective had peaks above precursor +2 Da (15,050). No labels."
topics: architecture, training-recipe, eval-protocol
code: scripts/discovery/atom_measurement_*.py, tests/test_atom_measurement_store.py
scratch: data/tmp/discovery_atom_measurement_20261212/
---

## 2026-12-12 · Scan and peak axes for the atom reader

Records searches 39785, 38186, 40783, 40569/70, 41119, raw-measurement. The [FIT view issuer](2026-12-11_discovery_view-spectra.md) proves whole-scan membership but exports pooled sparse features. [39785](2026-12-12_discovery_fit-routes.md) and [40783](2026-12-12_discovery_reader-fit-gap.md) fix the 70,902 FIT menu axis. [40569/70](2026-12-12_discovery_regate-innovation.md) use observed 845/1,438 axes and [41119](2026-12-12_discovery_retrieval-v13.md) uses the same 845 historical acquisitions. [39254](2026-12-12_discovery_observed-ion-tail.md) provides addresses of omitted ions. [39756](2026-12-12_discovery_raw-measurement-loss.md) used extra deployment-only measurements that cannot be imported into FIT. Implement the [native ion support](../ideas/native-positive-ion-support.md) input for compatible physical observation axes only. No ranking, answer or evaluation reads.

Preserve all available positive peaks of every authorized supported acquisition, six CE values including missing values, precursor, signed charge and carrier, original scan number and both ragged boundaries. Expect exactly 69,648,363 peaks on 424,020 FIT scans and 2,053/8,369 exposed supported scans, 12 empty prospective rows. FIT archival clipping limits the comparison to surviving measurements. Predict 0 positive FIT peaks over precursor +2 Da and nonzero exceedances on at least one raw panel. Measure low relative intensity, peak count, CE missingness and intensity scale. Validate each role with a separate pin, reuse the historical arrays for both menus. No densification or GPU pass until model consumption. Keep mass float64 in storage and transfer as float32 by default.

Fixtures via cpujob one CPU 2G 21s, .001 CPU-h and .55 GiB RSS vs .0005 CPU-h and .35 GiB import floor. FIT issuance including first eight real blocks profiled, streaming write and authenticated reload, two CPUs 6G 52s, .006 CPU-h 4.2 GiB RSS/.95 anonymous vs .003 CPU-h/.65 anonymous and ~3.5 GiB mapped for 38181 source, detached readback and SHA. Two raw issuances in one CPU job, two CPUs 3G 32s, .003 CPU-h 1.6 GiB RSS/1.3 anonymous vs .001 CPU-h/.8 GiB for verified 39254-compatible raw columns and history UID map. Clean worker consumption verified by model jobs. No GPU here.

### 2026-12-12 · Receipt scalar conversion

41198 passed both fixtures. 41202 issued both observed roles. 41201 streamed all FIT rows but refused to serialize the final receipt because its last owner boundary came from NumPy searchsorted and was int64. Staging cleaned up as designed. Explicitly convert that count to a Python integer at the JSON boundary and exercise this exact shape in the fixture. No observation bytes or decisions change. Repeat fixture and FIT with prior budgets and limits, observed arrays remain signed by the original issuer. 41201 took 13s under 6G, .57 GiB anonymous and 4.01 GiB page-inclusive. Its first eight blocks took .517 CPU-s for 9,826 scans.


### 2026-12-12 · Verified acquisition arrays

41205 passed both fixtures, including the NumPy owner boundary, wrong-role receipt and altered CE. 41206 and 41202 signed three disjoint measurement stores in 879,598,230 bytes. [Pinned consumer](../../scripts/discovery/atom_measurement_release.py) authenticates one role only and reads mapped arrays with numeric scan fields transferable via `.device("cuda")`. Native m/z and precursor are float64, intensity and all six CE fields float32, preserving NaNs. On device the default masses are float32, with float64 available. Numeric owner and peak pointers are int32. Opaque identities stay on CPU for checking with the corresponding menu and are never used as features. Read-only receipts bind authorization, operator hashes, adduct vocabulary, source row order and all output bytes.

| Panel | Owners | Scans | Peaks | Below 1% of scan base | No positive CE | Multiple positive CE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [FIT](../../data/tmp/discovery_atom_measurement_20261212/fit/receipt.json) | 70,902 | 424,020 | 69,648,363 | 60,174,330 | 20,663 | 112,867 |
| [History](../../data/tmp/discovery_atom_measurement_20261212/history/receipt.json) | 845 | 2,053 | 389,815 | 306,488 | 401 | 435 |
| [Prospective](../../data/tmp/discovery_atom_measurement_20261212/prospective/receipt.json) | 1,438 | 8,369 | 1,454,249 | 1,231,716 | 1,702 | 996 |

For FIT, [fit_routes.blocks](../../scripts/discovery/fit_routes.py) selected the exact signed physical pairs from verified TRAIN measurement blocks. Rejoined all original scan numbers to the same owners on readback. The 39785 menu receipt separately verifies their order. For each exposed panel, the observed roster verifies its anonymous monomer acquisition subset and the 40569/70 upstream product manifest verifies exact order. The 41119 W1 input pack also verified the historical order, so both historical menus read a single 845-owner store. Original parquet ordinals for supported scans were restored with an independent carrier, precursor and owner check. The 1,304 unsupported prospective acquisitions remain excluded. Keep all 12 prospective owners without supported measurements with zero-width ranges and every measured row even when a menu has no candidates.

Base intensity is approximately one on all scans. FIT/history/prospective median, p95 and maximum peaks per owner were 894 / 2,061 / 44,425, 294 / 1,457 / 2,048 and 544.5 / 3,462 / 27,891. Scans per owner reached 498, 7 and 118. FIT has 46,433 scans at exactly 512 peaks and history 286. Neither had more than 512 peaks on a scan or any peaks above precursor +2 Da, consistent with archive clipping. Prospective has 764 longer scans, up to 10,770 peaks each and 15,050 peaks above precursor +2 Da across the panel. Keep these in the input and guard differences in peak support, CE availability and owner length between instruments. Retaining weak peaks cannot establish a ranking benefit on its own.

First eight FIT blocks used .348 CPU-s for 1,598,339 peaks. FIT issuance with authenticated readback took 5.44 process CPU-s, 2.65 scoped CPU-s, 3.82 GiB peak RSS and .57 anonymous. Both observed issuances and readbacks together took 4.18 process CPU-s, 1.06 scoped CPU-s, 1.20 GiB peak RSS and .75 anonymous. The lower bound in the forecast included pooled sparse encoding work absent here. The CPU transfer fixture checked weak peaks and both mass precisions. Device materialization is delegated to training to avoid a duplicate GPU lease.
