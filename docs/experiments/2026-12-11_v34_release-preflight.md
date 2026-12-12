---
date: 2026-12-11
line: v34
arm: release-preflight
status: planned
topics: release, checkpoints-ema, kaggle-serving, eval-protocol
result: unknown
---

## Standalone preflight for matched response readers

[Six frozen readers](2026-12-11_v34_response.md) use FoldA stage-1 evidence. The matched physical calibration also uses that checkpoint. Prediction: a CPU-only isolated package can load all six and the Forward weights, reproduce the physical channels and return nine finite, antisymmetric margins with aligned synthetic peaks, but cannot supply eligible raw rankings or establish production readiness. A Direct finalist receipt cannot qualify. Test rejection of changed weights, reordered channels, missing dependencies, wrong OOF folds, false or stale evidence and incomplete replay groups.

Stage only pinned inference weights, local source closure and metadata under data/tmp/v34_reader_fixture_20261211. No prediction archive, training examples, reserved queries, platform or external network. Verify the original calibration against the projection and checkpoint hashes, strict Forward load and complete sibling config, the five-fold component fit provenance separately from the four-fold Forward exclusion, normalization and graph orientation. Run an isolated CPU process with its own cache and import path. Check that a second invocation from the package produces the same identity and verification. Compare with the existing [release protocol](../validation.md) for raw replay. Report missing evidence explicitly.

CPUjob tests 3G two CPUs 60s, estimate .002–.005 CPU-h and 1 GiB, floor .001 CPU-h and .6 GiB for test imports. CPUjob stage and recheck 3G two CPUs 84s, estimate .004–.010 CPU-h and 1.6 GiB resident, floor .002 CPU-h and .8 GiB from two imports, checkpoint reads, CPU weight construction and small projected readers. Both zero GPU-s. Persistent output should be under 105 MB, mostly the 90.65 MB Forward weights. There is no OOF invocation or held-label read.

### 2026-12-11 · Initial check and stronger evidence

CPU 36845 staged 125 files at 6173a775a, 0.47 GB resident, 5 s. CPU 36850 loaded the detached copy, 0.54 GB, 4 s. Scores matched. Subsequent physical-grid changes added optional graph-first packing, with unchanged default scan order. Pin its final backend hash. Cross-check issued ranks against actual rows, the ordered unlabelled roster, linked OOF exclusions and raw per-query overlap. CPU 36876 first caught one synthetic test carrying a corrupted OOF digest into its duplicate-issuance case. Split those fixtures. CPU 36904 passed 25/25, 0.40 GB resident, 3 s. Repeat staging and detached preflight within the original aggregate budget, using a sibling directory until verified. Expect identical scores and rejection under the default candidate check when no runtime receipts exist.
