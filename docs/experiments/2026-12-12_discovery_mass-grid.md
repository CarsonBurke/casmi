---
date: 2026-12-12
line: discovery
arm: mass-grid
status: completed
result: "38434, 69,648,363 FIT peaks. 32,768 bins gave power-weighted median width .001496 Da, 96.03% below .010 Da. 38438 preserved 37,833,985 non-mass entries."
topics: inverse, training-recipe, dev-panels, eval-protocol
code: scripts/discovery/mass_grid.py, scripts/discovery/mass_grid_issue.py
scratch: data/tmp/discovery_mass_grid_20261212/
---

## 2026-12-12 · Learn a nonuniform grid without any held spectra

Records searches for mass codebook and adaptive grid found no matching implementation. [38428](2026-12-12_discovery_challenge-live.md) changed a frozen spectrum model's .30363 to .21257 on the exposed 845 menus by coarsening just fragment masses. [Previous interpolation](2026-12-11_discovery_continuous-spectra.md) spread each peak over adjacent original coarse bins. Test a different [allocation](../ideas/mass-resolution.md) at exactly the existing dimensionality and number of slots. Downstream supervision is [crossed separately](2026-12-12_discovery_mass-fit.md).

Reserve one measurement cell per 4 ppm of (m/z + 200), i.e. .0012 Da around 100, .0028 near 500. This is an engineering prior on mass resolution. Pool FIT intensities after the same near-intact attenuation and divide by scan total and scans per owner. Keep the signed physical roster of 424,020 scans across 70,902 owners. No molecular targets, candidate lists, receiver spectra or unallocated rows can contribute mass. Merge adjacent occupied cells greedily by the least increase in weighted squared error in log mass until 32,768 cells remain. Reciprocal least-cost neighbors can be merged together because their adjacent Ward costs cannot decrease after a merge. Preserve outside coverage by extrapolating the first and last bins. Deterministic thresholds fall in the gap between the nearest elementary cell centers on each side. Keep the original per-owner m/z channel power, strongest 128 cap, and all other input coordinates byte for byte.

Before access, predict weighted median effective bin width <.008 Da and more than half of peak power in cells narrower than .010. These are properties of the input representation. Higher resolution can split one ion across labs and lose accuracy.

CPU fixtures cpujob 2 CPUs 4 GiB 35s, estimated 2–10 CPU-s (.0028 CPU-h), .95 GiB RSS vs import minimum 1.5s and .45 GiB. FIT aggregation cpujob 2 CPUs 5 GiB 52s. One sequential scan through the signed measurement projection with one log transform per eligible peak and a compact histogram. Expect 6–21 CPU-s (.0059 CPU-h), 3.6 GiB process RSS and 1.0 GiB anonymous vs 2.2s and .4 GiB anonymous for a verified traversal and histogram. No GPU.

### 2026-12-12 · Boundary ordering caught before exposure

38431 passed channel preservation and exclusion but disagreed with serial Ward at width 37 in a 95-cell synthetic case. Simultaneous nearest-neighbor merges recover the hierarchy. Stopping at the first round with sufficiently few live cells can include a distant costly merge before a cheaper one becomes locally available. Keep the full hierarchy and globally sort removed boundaries by their Ward cost before cutting. Repeat verification with the declared budget before publication.

### 2026-12-12 · 38432 and 38434

38432 passed the serial clustering comparison and both role and channel fixtures. 38434 signed 32,767 boundaries under `4d0eaf8c51897288a162e678834678558c176ad54c1c44f4cc859d61d8cd536b` from 292,387 occupied elementary cells. FIT power-weighted median width .0014962 Da, 96.034% below .010. Collection 3.148s, hierarchy .040s, total process CPU 3.518s, process RSS 3.691 GiB including mapped source, .481 GiB peak anonymous. [38438](2026-12-12_discovery_mass-spectra.md) retained all suffixes and changed mass-channel power by at most 3.82e−8. Occupancy of the 128-bin cap grew from 78.95% to 84.50% of receivers.
