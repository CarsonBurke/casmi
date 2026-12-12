---
date: 2026-12-12
line: discovery
arm: cross-v13-library
status: running
result: "42168 all 3,228 supported pilot scans have byte-identical peaks under exactly one near-unit donor per supported owner (730). 42202 initial libraries 10,581,219 rows and all 730 max entropy ≥.95."
topics: analogs, library-matching, eval-protocol
code: scripts/discovery/cross_v13_library.py, tests/test_cross_v13_library.py
scratch: data/tmp/discovery_cross_v13_20261212/
---

## 2026-12-12: cross-v13-library (discovery)

Search 42115, 42023, 41400, 40469 and cross-v13 identifies [frozen guided admission](2026-12-12_discovery_cross-v13.md), [opponent shift](2026-12-12_discovery_opponent-transfer.md), [an atom reader](2026-12-12_discovery_atom-grounded.md) and [physical pricing](2026-12-12_discovery_observed-cleavage-products.md). [Idea](../ideas/cross-v13.md). Does the unmodified v13 reference channel on the same 738 all-tims pilot owners materially favor library structures? No truth or protected data. All 730 supported, 8 abstentions. Compute native Stage 1 fields before any member filtering for initial and guided-only additions. No new analog search. Reuse 42116 and 42120, 42115 and authentic v13 corpus. Compare same formula for 5 ana_* in the frozen overlay with native cached Morgan and 4 lib_* fields. No own-key withholding in Stage 1. Expect >90% supported owners with maximum unguided library similarity ≥.95 because the pilot comes from the measured library. This counts identity opportunity and cannot estimate transfer to other acquisitions. Verify row order, donor IDs and null placement. No candidate filtering, grading or release.

Minimum work profile 170k×25 pairs on 32 64-bit words, ~136M intersections, one key lookup per distinct candidate in the shared Morgan cache, sparse library pairs, and import + JIT. Process contiguous chunks of 24,576 candidate fingerprints under a single process, reuse native feature kernels and memory maps. First 12, 4 threads and 6 GiB 96s .004–.028 CPU-h vs minimum 3–6s imports and one cache probe plus ~.25 CPU-s kernels, predicted 2–4 GiB mapped/.8–1.8 anonymous vs ~.5 imports, ~120 MiB active vectors, catalogue pages. Unit fixtures 1 thread 2 GiB 36s .003 CPU-h .7 GiB anonymous vs .5 imports. Profile includes cold cache fills under the standard shared store. Forecast subsequent batches from the first. No GPU.

### 2026-12-12 · First signed block

42134 [library-pool-000](../../data/tmp/discovery_cross_v13_20261212/library-pool-000.json) 391f0f0f. 200,254 merged rows after generated offers, 1,515 library, 1,416 same-mode high-res, 12/12 with ≥.95 maximum, 200,254 with analogs. 14.85 CPU-s / 2.22 GiB RSS / .89 anonymous. All ten frozen initial and guided boosters contain the same five analog inputs and three library similarities, no anb_* inputs. Store all native fields including lib_n. Two fixtures 42137 pass in .90s, .11 anonymous. First pool verifies maximum and descending-hit vote formula on tiny fixture, identical U64 Morgan kernel semantics in the main tree. Library implementation differs from overlay only by optional unused withheld mask. Active process never reads any outcome.

Remaining 23 partitions on 730 supported owners, 9–11M rows plus guided additions. Four CPUs 6 GiB per sequential batch, .10–.23 CPU-h expected from the profile with 2.8–4.3 mapped and 1–1.7 anonymous. Lower bound per typical 400k block 10M intersections, ~200 MiB of active vectors, 400k shared cache probes, compressed input/output, >50k generated cache misses per block if follow first 12. Allow 43–70s per full block plus 25s cold start or cache churn variance per group. Guided-only prices with same code, <10k expected per block vs 400k primary, 4 CPUs 4 GiB 15–36s per block plus 24s cold start. Expected .014–.06 CPU-h .8–1.3 anonymous, ~1.7–3.1 mapped vs one cache lookup and small subset of the same measurements per block. No repeated per-molecule calculation. Roster does not change when some owners lack guided additions.

### 2026-12-12 · Self-hit audit lock

First on 42116 and 42120 top-25 hybrid searches only. All 730 have max ≥.9999, 947 qualifying donor records, 688 single qualifying donors, 42 more than one. A hybrid similarity of one can reflect a sparse common fragment or neutral loss. To quantify repeats, compare stored precursor m/z, m/z array and intensity array exactly for every scan of a supported query and the frozen reference scans of the ≥.9999 hits, including the winning scan separately. Compare all indexed hits by spectral values alone, no extraction of query labels, no alternate scoring. Retain aggregate counts only. Forecast >95% owners have an exact measurement in their near-unit analogs. Also audit all direct same-mode high-res max entropy matches and denominator completeness once receipts exist. Unit tolerance .9999 allows float32 accumulation. CPU 2 threads 3 GiB 48s .002–.007 CPU-h, .5–1.3 GiB RSS/.3–.8 anon. Floor one sparse near-unit donor join with in-memory scan offsets, JIT-free direct comparison of tens of thousands of small arrays and a projected ~80 MiB read of library score and owner columns across ~10M candidates plus receipt hashes. No GPU. Check scratch size and join to producer receipt on each block.

### 2026-12-12 · Exact repeated measurements

42168 [library-analog](../../data/tmp/discovery_cross_v13_20261212/library-analog.json) 47864e58, scripts/discovery/cross_v13_library_audit.py analog. .33 scope CPU-s / .51 RSS / .19 anonymous GiB. Every supported pilot owner (730/730) has **one** distinct donor among near-unit top-25 matches with exactly the same stored precursor m/z and byte-equal peak m/z and intensity arrays. This donor covers all 3,228 supported scans across the roster. For 727/730 the first-ranked hybrid hit itself carries such a duplicate scan. Three tied maxima overall. Of the 947 near-unit hits, 217 have no such duplicate. These numbers refer to peak representations in the two existing stores and establish measurement reuse, with no comparison to target annotations. They do not establish leaderboard reference coverage. The owner-level numbers are over 730 of the original 738. The eight unreadable owners remain in the overall denominator.

42142 first two full blocks 952,735 candidates, 56.45 CPU-s / 3.58 RSS / 1.13 anonymous GiB. 42150 first guided block 10,257 candidates, all analog-covered, no direct library rows. 3.41 CPU-s / 1.27 RSS / .65 anonymous GiB. Continue in pairs of full partitions and issue each guided addition as it becomes available.

### 2026-12-12 · All literal initial evidence

42134 through 42202, 24 initial-price receipts covering 10,581,219 distinct candidate rows within owners. 76,017 reference nominations and 70,873 with same-mode high-resolution scores. Every supported owner has a ≥.95 direct match. [Masked replay](2026-12-12_discovery_cross-v13-masked-references.md) will test admission without direct exposure. The downstream guided additions remain in production. Initial slots and literal prices remain sealed separately.

### 2026-12-12 · Direct near-unit survival precommit

The integration line requests whether ≥.9999 direct matches survive as top-500 guided leaders and as members. After all 24 literal ranking receipts join their candidate keys to the direct max-entropy field without using target annotations or compatibility predictions. Count at most one winner per owner. Count exact candidate rows and unique owners separately for member vs nonmember, leader vs remainder, and member leader among members. Predict at least .95 near-unit leaders across supported owners from literal ranker access to the direct feature and high max-similarity coverage. Scope gives an exposure diagnostic only. CPU two threads 3 GiB 57s .003–.009 CPU-h vs minimal read of 10.6M projected columns and 365k rank keys and receipt hashes, .6–1.3 GiB RSS, .3–.7 anonymous. No GPU.
