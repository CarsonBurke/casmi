---
date: 2026-12-11
line: discovery
arm: rotation-support
status: completed
result: "38206 + 38214. Disjoint TRAIN sample covered 9,808,756 distinct alternatives and 48,196,757 owner–rival interactions across 24 passes vs 2,250,116 fixed. Zero wrong-formula or duplicate rows within draws."
topics: inverse, retrieval-recall, training-recipe, metric-key, eval-protocol
code: scripts/discovery/rotation_support.py, scripts/discovery/rotation_build.py, scripts/discovery/rotation_plan.py, scripts/discovery/rotation_inputs.py
scratch: data/tmp/discovery_rotation_support_20261211/
---

## 2026-12-11 · Different rivals on each epoch, same number of scores

Records search for disjoint draws, catalogue redraw, isomer-support and rotating catalogue found [38078](2026-12-11_discovery_isomer-coverage.md), the [uniform sample](2026-12-11_board_isomer-support.md) and [chemical proximity sample](2026-12-11_board_isomer-hard-support.md). The latter changed both targeting and the weights of sampled structures. The [new rotation](../ideas/rotate-catalogue.md) isolates distinct coverage without changing per-pass sample count. The schedule and measured positives remain untouched.

Prediction before access, on the same 70,902 FIT owners and 18,957 formulas. A full 24-pass disjoint schedule covers 48,196,757 eligible query-rival interactions compared with 2,250,116. I predict 7–10 million distinct alternatives, and >.006 RR@25 improvement against .52845 on the historical TRAIN fold-0 full catalogue, if training loss is partly driven by memorized sampled negatives. Extra interactions need not be close rivals. Do not infer a score from the coverage measurement.

First, read the signed small layout only to size the working set. Count sums of min(N,32r) for r in 1,4,8,12,16,24, and estimate the bytes saved by sharing the first draw. Under 1 CPU-s, .12 GiB peak RSS, .04 GiB for NumPy plus ~7 MB signed input, zero GPU. No protected or receiver access.

## 2026-12-11 · Count, protocol and cost before the build

The signed layout only took .050 process CPU-s, .041 GiB RSS. Four passes give 2,209,554 unique alternatives and 8,844,949 interactions. Eight give 4,115,224 and 17,323,005. Sixteen give 7,270,669 and 33,314,686. Twenty-four give 9,808,756 and 48,196,757. The lead approves 10.65 GB temporary. Issue the 9,220,484 additional alternatives once in physical order (10,621,997,568 bytes) and a uint16 formula-local permutation (19,617,512 bytes). Keep the existing 588,272 as the first draw. All fitting identities are excluded via the verified 38043 teacher, signed skeleton and cached key checks. The receiver and all evaluation products are excluded. No GPU work.

For each composition, treat the fixed uniform sample as the first k = min(N,32) members of a uniform ordering. Randomize their order for wraparound because taking the first sorted addresses again would bias the wrapped tail. Take the complement in random order without replacement for min(24k,N) total discoveries. One contiguous k-window per epoch, wrapping cyclically when exhausted. Preserve the exact original sorted order on epoch zero, and on every epoch when N ≤ 32. Every within-epoch subset is marginally uniform under the original sampling design. Joint windows are dependent. Preserve log(N/k) for exactly the same reason as in 38043. Validate global monotonicity of newly projected addresses, disjointness from all fit and old negatives, complete coverage of each prefix, and absence of duplicate addresses within draws.

[38167](2026-12-11_discovery_catalogue-replay.md) profiled the same projection and verification path at 71.69 CPU-s on 20.79M sorted rows. [38038](2026-12-11_board_isomer-support.md) took 5.30 CPU-s and .404 GiB anonymous for exclusion. CPU admission 1 CPU 5 GiB 175s. Forecast 65–105 CPU-s vs ~35 CPU-s minimum for hashing ~69 GB of sources and issuing 10.62 GB, 4.4 GiB mapped peak RSS in teacher verification and .70 GiB anonymous vs ~.4 GiB anonymous minimum. Release mappings promptly and hash during stream and on persisted input. Recheck physical release identity at every open. Synthetic fixture checks (1 thread 3G 28s) and real compact map verification (1 thread 3G 28s) each estimated 1–6 CPU-s and .75 GiB RSS vs .5 CPU-s/.2 GiB import cost. Permit a fixture pass prior to issuance and another including loader and address checks, combined budget .04 CPU-h. Report measured wall, CPU and RSS on completion.

## 2026-12-11 · Verified 24-pass schedule

38201 passed two [issuer fixtures](../../tests/test_discovery_rotation_plan.py) covering empty, small, partial-wrap, full and larger-than-budget groups. 38206 [built](../../scripts/discovery/rotation_build.py) the authenticated [continuation](../../data/tmp/discovery_rotation_support_20261211/receipt.json) on the exact input role of 38043, reproducing 69,112 exclusions and zero unresolved witnesses. The sampler independently checks disjointness from both fitting identities and the first sample in physical row coordinates. All additions are strictly increasing in native physical order. The original 588,272 rows stay in their existing store. No raw query evaluation, answer-axis or receiver queries were used.

- Receipt SHA-256 `cc3c28ccd11fbfa62d7b180899c056afa9873586bcffe7835d928626b1440611`
- 9,220,484 new packed rows, 10,621,997,568 bytes temporary. Physical ordinal digest `3c78837a05fb1ba3dae57103b0eb64a4aa0b759b2347dc92b8b5c33366cb5304`. The streamed bit digest matched a separate on-disk pass at `be376f9d15dfe15fa43a657237a3852d38e116a7ba8109a0f72ee63c26e44f85`. The first 65,536 rows additionally matched an independent dense scatter. Projection verified 43,348,693,236 bytes of wide inverse CSR, plus the complete pinned Morgan array and address ancestry.
- Local permutation, 19,617,512 bytes, SHA-256 `5bc48f157a103b3f894c4ffc09c2721768194cfd6c4b2b27b405f36b969e1a5a`. With the 1,290-byte receipt, new release size is 10,641,616,370 bytes.
- 38206 elapsed 96.62s worker, 64.09 process CPU-s, 3.917 GiB peak RSS, .327 GiB sampled anonymous and 4.75 GiB including page cache. CPU cost came in slightly under forecast. 38201 used 1s admission and .01 GiB sampled anonymous with few samples.

[Loader](../../scripts/discovery/rotation_support.py) checks the receipt, selector, original bank pin and current payload identity using the same open handle. [Training](../../scripts/discovery/rotation_inputs.py) uses 64-bit addresses at projection to prevent 32-bit overflow above 2 GiB. It stages two 18 MiB buffers, pins each until its copy completes and immediately releases mapped pages. All ordinary batches, bucket widths and catalogue corrections are retained. The expanded physical address schedule is deterministic and reconstructed from the selector, so it needs no persistent copy.

38211 passed 5/5 synthetic checks including the true sentinel index 9,808,756 and a replaced inode, 1.08 pytest seconds and .37 GiB sampled anonymous. 38214 reconstructed all 24 waves and verified every entry remained within its original composition. Sorting each full wave confirmed no repeats in a single draw. Every one of the 9,808,756 physical rows was touched at least once. The expanded address SHA-256 is `6be220c52d91adb6e553250fa92af2f69de9332055be6f6f9fae66a7a92b70e2`. The 48,196,757 unique owner–rival interactions are 21.42× the 2,250,116 previously sampled. The check took 1.25 CPU-s, 1.02 GiB process peak RSS and .369 GiB sampled anonymous. Mapped first-draw fingerprints account for the excess over the .75 GiB RSS forecast. The GPU profile and full [training](2026-12-11_discovery_rotation-fit.md) are separate.

Reissue in a clean workspace with `scripts/host/cpujob --mem 5G --threads 1 --name rotation-build --time-limit 175s -- env CUDA_VISIBLE_DEVICES='' POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u -m scripts.discovery.rotation_build`. A new inode needs a new signed receipt. Preserve the existing proofs and compare all content hashes.
