---
date: 2026-12-12
line: discovery
arm: cross-v13-masked-references
status: completed
result: "42205 exact pre-mask top-25 replay on 730 owners, 1,159 near-unit donor pairs removed. 42319 all 11,318,281 alternate offers retain 25 analogs with both maxima <.9999."
topics: analogs, library-matching, eval-protocol
code: scripts/discovery/cross_v13_masked_search.py, scripts/discovery/cross_v13_masked_library.py, tests/test_cross_v13_library.py
scratch: data/tmp/discovery_cross_v13_20261212/masked/
---

## 2026-12-12: cross-v13-masked-references (discovery)

Searches for own key, own analog, mirror, cross-v13-library and the crossed comparison found [near-unit duplicates](2026-12-12_discovery_cross-v13-library.md), older own-key analog controls and [literal offers](2026-12-12_discovery_cross-v13.md). [Idea](../ideas/cross-v13.md). If admission is affected by direct access to a novel query's exact measured peaks, replaying the conditional competitors even on the same acquisitions could confound reader and chemistry transfer. Independently remove, per acquisition, all donors with near-unit agreement from either Stage 1 measurement channel. Use no outcomes, protected inputs, molecule names or assigned answers. Keep any independent DB drawing with the same key. Upstream training and other repeated chemistry remain exposed. No claim of independence.

After literal reference issuance run the same hybrid scan search in the frozen overlay over all 730 supported owners. Retain the entire native top-2,000 spectra per scan after duplicate-donor reduction. Assert its first 25 per scan aggregate to the original top-25 IDs, rows and similarities. Remove every reference ID reaching .9999 on any retained hybrid match or on any literal in-pool high-resolution same-mode max entropy similarity. Close IDs transitively under shared train_ik14s. Exclude **all** these IDs before taking the first 25 surviving structures of each scan. Rebuild owner-level top 25 with frozen ordering, including the lowest winning spectrum row on similarity ties. Validate all intersections by owner and recipient, not by a global blacklist. Exclusions affect spectral rows, reference-only offers and their alias transfers. Portable line handles the structural side, rank, and guided replay, preserving independent DB offers. Main-tree library issuance on the alternate pool enforces no admitted reference IDs, alias or near-unit similarities. No near-unit matches newly arising from the unchanged self mask except possible numerically threshold-adjacent ones, no change to the search instrument or precursor tolerances. Expect >=947 and <1,200 exclusions, over 99% restored full 25, ~.6 median new top similarity. This deletes some unrelated structures on common product collisions. As in the served search, spectra beyond each scan's top 2,000 cannot influence re-selection.

Profile floor from 42120 640 CPU-s / .75 anon / .60 GiB parent RSS for 3,186 of 3,228 queries' scans plus native first 25. Search projected 650–850 CPU-s (.24 CPU-h) at 4 CPUs 5 GiB cap 316s, ~1.2 GiB anon and 1.4–2.6 mapped vs ~130 MiB complete retained hits, candidate reads projected to ID and direct similarity columns, per-worker index and peaks. Produce one reference exclusion tape and hit table, no alternate index. Use one job, monitor first polarity as real profile. Main-tree pricing grouped by availability, 4 threads 6 GiB 36s/block plus 24s/group or guided 4 GiB 22s/block plus 19s/group. Expected .08–.15 CPU-h aggregate, 1.1–1.8 anonymous, 2.7–4.3 mapped. Existing 42142 56.45 CPU-s/952k before cache hits, .11 GiB anon 42137 fixture base. No recomputation of distinct candidate fingerprints. Reuse exact reference similarities with ID-aligned checks, reprice analogs on masked donor orderings via the same native CSR kernel. Single-file fixtures 1 CPU, 2 GiB, 33s .002 CPU-h/.7 GiB anonymous, lower storage bound .2 GiB imports.

### 2026-12-12 · Alias and cut boundaries

42200 four fixtures and 42214 five pass in 1.05/1.65s with .11/.12 GiB anonymous. The additional check rejects changed forbidden donor alias and surviving direct donor evidence but leaves an independent same-drawing DB candidate intact. Source alias table has 275,820 strings across 274,194 distinct donor keys, 275,809 distinct aliases. Shared spellings are scarce but can transfer measurements. 42205 fresh search follows literal 42202 final base pool, with 730/730 ≥.95 direct library matches. Initial library selection is fixed before any downstream alternate ranker. Verify separately there are no direct-library rows in guided-only additions. Screening uses near-unit hybrid and lib_sim_max, never a structural answer or evaluation label.

### 2026-12-12 · Exhaustive donor and alias control

42205 [masked-references](../../data/tmp/discovery_cross_v13_20261212/masked/masked-references.json) 32e436b4, 681.59 CPU-s/.60 parent RSS/.68 anonymous GiB. 2,470 positive scans 171.56s, 758 negative 3.30s. Full fresh top-2,000 scan lists restore all original 18,250 owner-level analog IDs, similarities and chosen scan rows before exclusion. Found 1,159 distinct owner-donor pairs ≥.9999, including every one of the 730 qualifying direct library IDs. No further exclusions by train_ik14s alias closure. Refilled all 730×25. Best restored analog similarity min/median/90%/max .14676/.91124/.99753/.9998995. Still 231/730 ≥.95, 98 ≥.99 and 61 ≥.999. No conclusion of decontamination outside this specific threshold on measured reference channels. In particular, the same source can still influence upstream fitted weights. Counts of removed common-ion collisions exceed the 730 empirically duplicated measurements.

42232 on the first 200,253 masked rows gave 1,503 extant library IDs and 1,404 usable direct similarities, all <.9999. 3.64 CPU-s/1.67 RSS/.28 anonymous. Cached bit vectors and direct pair reuse remove first-issuance cost. Continue all alternate pools and guided products with source and reference hashes checked at each receipt. Aggregate receipts and artifacts as in literal. Two threads 3 GiB 48s .002–.007 CPU-h .5–1.3 GiB RSS/.3–.8 anonymous. No new index, persistent scan keys or per-query outcomes.

### 2026-12-12 · All alternate primary offers

42272 completed 24 masked base library tapes, 10,581,196 rows including 75,282 library and 70,138 direct high-res. Relative to literal [42279](2026-12-12_discovery_cross-v13-library.md), 735 direct candidate rows lost library status, 23 offers removed entirely. 733 had near-unit direct similarities. Guided profile 42245 covered 10,061 candidates with 1.21 scope CPU-s/1.20 RSS/.17 anonymous. Immutable catalogue offers remain independently searchable.

### 2026-12-12 · Assembly sensitivity

[42302 tie audit](2026-12-12_discovery_cross-v13-library.md) finds 5 masked owners with exact ties at rank 1 or rank 5 among surviving analogs. Existing masked assembly keeps the signed search order. A monolithic unstable-order Polars join in the overlay would change the first in 2 owners and the first-five set in 5. Exclude the pre-recorded 9 qid union on paired sensitivity. No alternate scoring or grade-conditioned exclusions here.

### 2026-12-12 · Masked evidence audit

42318 completes all 48 library price blocks. [42319](../../data/tmp/discovery_cross_v13_20261212/masked/library-masked.json) 5a2dad2014f9f0140b1c72f9ec71e8a8bb4ceb0f616266e6bc1d177146167160 verifies SHA bindings to the masked exclusion source, choice axes and every price archive. 10,581,196 initial and 737,085 genuinely new guided choices. No reference-only guided additions, all 11,318,281 prices under .9999 in both ana_s1 and lib_sim_max. Aggregate 188.37 summed last-receipt scope CPU-s and peaks 1.96 RSS/.65 anonymous GiB in 18 jobs. Audit .15 CPU-s / .27 RSS / .13 anonymous GiB. Reduction vs the initial 754.84 CPU-s exploits the already materialized molecule cache and physical reference measurements. S1g ranking and committee interpretation are separate. No truth attachment or promotion.
