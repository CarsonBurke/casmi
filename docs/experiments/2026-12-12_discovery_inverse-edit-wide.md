---
date: 2026-12-12
line: discovery
arm: inverse-edit-wide
status: completed
result: "41080 calibrated transport on 2048 physical prefix reaches 539 vs 519 of 1790 genuine FIT omissions at 512 donors. Gain +.01117 simultaneous [+.00216,+.02019]. Parent RR .06928→.07402."
topics: inverse, generation, c3-absent-truth
code: scripts/discovery/inverse_edit_wide.py
scratch: data/tmp/discovery_inverse_edit_wide_20261212/
---

## 2026-12-12 · Can a wider donor set supply genuine missing graphs?

Records search for 2048 and parent nominations found the [40452 prefixes](2026-12-12_discovery_novel-full-sources.md). [41031](2026-12-12_discovery_inverse-edit-grade.md) passed the registered gate for a broader test. Use the same authorized 3,329 FIT owners and only the calibrated compositional arm of the archived 2,048-deep physical roster before truncation at 512. Apply exactly the original own-key removal and skeleton handling and admit every shift scoring at or above the last signed physical score, retaining full shorter prefixes. Each prior eligible 512 nomination must reappear at its original price. Freeze the 41031 held coefficients and prior for each owner, no refit on augmented nominations. At each depth rank independent donors by best shift, resolve ties by physical SID, require a verified shift to meet the resulting price threshold as in 40452. Count primary genuine support at 512 vs 519/1790, earlier ranks and RR and report matched genuine and omitted separately, 4,096 paired family replicates across all depths. Also report gain or harm holding every offered displacement within a selected donor. No new operator pricing, protected inputs, development outcomes or leaderboard claim.

Predict 570 genuine upper bound on wider prefix and net +12 at 512, +20 at 32, +.003 in unconditional RR. An interval strictly above zero across depths at 512 would warrant extending to untruncated candidate groups. First reconstitute and authenticate prefix and enumerate distinct new physical and measurement demands before projections. CPUjob one CPU 5 GiB cap 45s .005 CPU-h, 3.4 GiB RSS/1.8 anonymous vs 40452 18.16 CPU-s 3.96 RSS/1.78 anonymous for both arms and two additional roles, and .6 GiB imports, ~500MB merged prices and ~.4 GB new compact axis arrays. Fixtures 1 CPU 3 GiB 28s cap, .002 CPU-h/.95 GiB RSS .65 anonymous vs .001 CPU-h/.5 GiB import floor.

### 2026-12-12 · Exact prefix opportunity

41056 [prefix](../../data/tmp/discovery_inverse_edit_wide_20261212/wide.json) 6,839,301 permitted positions. All 27 own-skeleton checks passed with zero exact aliases, and each eligible 40452 event was preserved. Of 5,117,049 additional price requests on 3,932,724 drawings under 152,199 distinct measurements only 3,258,312 drawings and 26,063 measurements are new. 17.565 CPU-s / 3.881 GiB RSS / 2.185 sampled anonymous, above the latter forecast due to retaining the wider repeated shift axes during join.

Reuse physical support and shifted measurements for every old request. CPUjob 4 CPUs 7 GiB cap 110s .017–.024 CPU-h 5.1 GiB RSS/1.95 sampled anonymous. 8,264 blocks, 12,888,802,064 compressed bytes, same decode floor as 40744, .35 GiB sparse slice overhead atop 40991. Precompute a single active treatment per new measurement and reuse the six-way kernel where an old token is available. Gather once the already sealed answers on overlapping rows; raw inputs are the original spectra with no target label. Additional GPU projection estimated 18–34s vs 10.8s in 41023, 1 CPU 6 GiB host under gpuscope and 17 GiB CUDA cap 65s priority 2, .009 CPU-h. Expected 4.8 GiB RSS/1.85 anonymous, 12–15 GiB device from 5.26 GiB read-only packed axis, learned duplicate cache, .8 GiB weights and bounded projections. Use expandable segments to limit allocator growth. Minimum 4–7s signed setup and >100 TFLOP arithmetic plus tiling and input transfer. Stop if initial 128 owners fail native parity at the same tolerances as 41023. Subsequent price and grade one CPU 4 GiB 45s .004–.008 CPU-h 2.55 GiB RSS/1.8 anonymous, vs 6 CPU-s for signed axes plus .55 GiB sparse identity matching and one all-price pass.

### 2026-12-12 · Expanded projection and read

41060 [expansion](../../data/tmp/discovery_inverse_edit_wide_20261212/expand.json) via scripts/discovery/inverse_edit_expand.py reused original rows, remapped signed stimuli and gathered only new drawings. 54.765 CPU-s, 4.681 GiB peak RSS / 1.609 sampled anonymous. 41064 passed both activation fixtures. 41068 [prices](../../data/tmp/discovery_inverse_edit_wide_20261212/prices.json) via scripts/discovery/inverse_edit_wide_issue.py passed worst absolute identity disagreement 1.62125e−5 on the first 128 owners and 1.90735e−5 overall. 4,372,767 route-drawing embeddings. 31.858s incl 5.643s setup, 35.49 CPU-s, 4.989 GiB RSS/1.574 sampled anonymous, 9.910 GiB CUDA reserved with expandable segments and only one treatment. File-backed reads raised memory with cache to 5.701 GiB. Mean of gpulog's four overlapping windows 436.6 W alongside 41065, SM attribution to 41068 between 0 and 24.2%. The two-arm path also needs less scratch than 41023. Future identical jobs can request 12 GiB device.

41078 passed all three fixtures including stable max and dynamic per-depth threshold. 41080 [grade](../../data/tmp/discovery_inverse_edit_wide_20261212/grade.json) via scripts/discovery/inverse_edit_wide_grade.py reproduced every original donor rank and every original curve with the 512 price threshold. 7.59 CPU-s, 1.56 GiB RSS/1.034 sampled anonymous. Tested at each depth's own threshold as registered.

| Genuine depth | Direct | Transport | Gained | Lost |
|---|---:|---:|---:|---:|
| 1 | 70 | 71 | 18 | 17 |
| 2 | 109 | 121 | 35 | 23 |
| 4 | 166 | 174 | 34 | 26 |
| 8 | 219 | 237 | 42 | 24 |
| 16 | 270 | 300 | 49 | 19 |
| 32 | 326 | 350 | 43 | 19 |
| 64 | 380 | 407 | 48 | 21 |
| 128 | 436 | 464 | 45 | 17 |
| 256 | 480 | 509 | 38 | 9 |
| 512 | 519 | 539 | 27 | 7 |

Retaining lower displacements within every selected parent gives one additional genuine success at four for direct, identical counts otherwise. Of 1,790 genuine absences 582 have a permitted donor somewhere in the widened prefix. At 512 Δ+.01117 simultaneous family band [+.00216,+.02019]. At 32 Δ+.01341 [+.00148,+.02533]. Unconditional parent RR .069276→.074024, Δ+.00475 [−.00028,+.00977]. Matched genuine 441→456 of 1,539 at 512 [+.00018,+.01932], omissions 620→643 of 1,539 [+.00299,+.02690], ceilings 492 and 682 respectively.

The additional support clears the gate for a broader search. Compared to 672 possible genuine contacts on the entire catalogue there are at most 90 further cases beyond the 582 in the prefix under the same edit grammar. Some have no surviving target or displacement. A broader search may also change the distribution of prices, as already seen at 32 versus [41031](2026-12-12_discovery_inverse-edit-grade.md). Retain both narrow and wide grades. A broad sweep would need a different scoring kernel from [40384](2026-12-12_discovery_novel-full-price.md) to select a shift-specific query per candidate segment, which prevents assuming the same 236.75 GPU-s. The stronger next question is whether the assignment of ions to physical edits can improve site and graph rank. Exact parent contact by itself does not establish a valid export, a deployed menu entry or paid score.
