---
date: 2026-12-11
line: v35
arm: prior-packet
status: completed
result: "All six portable controls preserve every metric placement on 34,615 slots. Source logits match byte for byte. One archived last-bit split moves three raw positions on one of 845 owners."
topics: catalogue-prior, eval-protocol, kaggle-serving, shortlist, shortcut-leakage
code: scripts/v35/prior_packet.py
scratch: data/tmp/v35_prior_packet_20261211/
---

## 2026-12-11: prior-packet (v35)

### 2026-12-11 · Registered portability check

The [v34 prior decomposition](2026-12-11_v34_slate-prior.md) reconstructed 14,928 catalogue and 9,302 generated primary logits on 34,615 retained slots. 4,472 generated logits contained a nonzero numeric seed similarity. The [Direct packet](2026-12-11_discovery_direct-issue.md) already scores proposals and numerical evidence. Here export only source controls, never the measured term. [Prior limits](2026-12-11_v34_prior-limits.md) found little retrospective gain available to a global rescaling. This is a portability comparison with no outcome access or model claim.

Bind the 845 development owners through the same slot order, split routing, numeric coefficients and projected features. Extract each fold's eight curation and nine route weights by exact equations on archived outputs. Use the original seed-stripped rounding on generated coefficients. Test the precision of catalogue recovery, including cancellation and exact ties under the original matrix arithmetic. Copy the search/shared/writer source intercepts from the frozen panel and library Direct packets. Averaging coefficient rows on unseen queries is an ungraded live convention, only tested synthetically. Prior vectors use the winning raw drawing. Shared slots retain the primary feature, writer-exclusive slots receive no curation or generator contribution, and the balanced control normalizes over present catalogue and generated channels. The slate, feature support counts, winning drawing and upstream archive remain selected by spectra. A new slate can change these.

Require portable standard library plus NumPy scoring on preprojected arrays. Compare flat, source, source_library, catalogue, route and balanced_route to the signed prediction-only tapes e1b477c9 and fbbbedfa at every original slot. Predict max absolute error below 1e−10, no changed score-then-key orders or metric ties, and report any floating differences. No answer, held panel, exposure data, grade or production integration. Test empty owners, single channels, raw metadata transforms, permutations, immutable outputs, invalid package or axes and exclusion of measured inputs.

Use cpujob 2 CPUs, 3 GiB, 30s per export or numerical verification. Minimum one ledger and raw metadata read plus 90 small coefficient equations and six aligned vector comparisons, 1.1 CPU-s/.4 GiB for the existing imports and full projection. Expect 1.7–5 CPU-s (.0014 CPU-h), .9–1.4 GiB RSS, zero GPU. Reuse a full candidate pass to measure the in-memory scoring path, separating alignment and SHA work from live arithmetic. Focused synthetic fixtures via cpujob 2 CPUs, 2 GiB, 19s. Minimum .6 CPU-s/.15 GiB for imports, estimate 1–4 CPU-s and .35 GiB. Preserve a coefficient packet and a differential receipt only.

### 2026-12-11 · Precision refinement

37251 checked the original projected curation features without outcomes. Using the same 12-place coefficients as the identity check changes curation logits by up to 7.3e−12. The number of distinct floating values falls by one each on folds 2 and 3. Solving residual equations on the five active curation columns reduced the largest discrepancy to 1.78e−15. The original 17-column BLAS arithmetic can round identical active inputs differently across positions. Keep higher precision on catalogue coefficients and check changes within each owner, where the ordering matters. Preserve the original rounded generated weights. Report departures from bitwise equality separately, with exact metric tie comparisons including the relative tolerance. CPU 1.59 s, .86 GiB RSS, .642 GiB peak anonymous. Same caps and predictions for export.

### 2026-12-11 · Precision exception before publication

37298 stopped at the strict raw order check with three catalogue positions changed and zero metric placement changes. 37301 compared all six controls in both row orders, 2.75 CPU-s, .846 GiB RSS and .683 GiB anonymous. Exactly three positions on one owner differed under catalogue, route and balanced_route. All three catalogue slots have identical eight-feature inputs, all-zero generated features and the same coefficient row. The original unnormalized scores are 0x1.6651715cdea59p+1 and 0x1.6651715cdea58p+1. A scorer invariant to input position must tie them. The initial matrix implementation was itself sensitive at the last bit to batch shape. Retain the original failed prediction and the strict comparison in the receipt.

Use fixed-order column summation and an ascending score order for channel normalization. Require bitwise invariance to within-owner reversal for every portable output. Require exact placement and ties under casmi.metric.place against the frozen arrays and retain the 1e−10 absolute bound. Report every changed raw position. Accept a literal score-then-key order change only on catalogue-based scores where the swapped drawings have the same owner and exact curation and route features, both are catalogue items, their archived values differ by at most one binary64 step, and their portable scores are identical. No position-specific correction or tie side input. Same CPU limits for publication, read-only differential replay and fixtures.

### 2026-12-11 · Portable controls

37377 [exported](../../scripts/v35/prior_packet_export.py) the [numeric packet](../../data/tmp/v35_prior_packet_20261211/prior.json) (2,146 B) and [verification receipt](../../data/tmp/v35_prior_packet_20261211/receipt.json) (4,289 B). Receipt SHA256 16cd1ffc67f60fc43cb03a45ae37619c6e95448d651426d784904563c5dc4971. 37383 repeated the export read-only with `--verify` and this digest. It reproduced the packet, prediction hashes and order hashes.

| Control | Numerically equal slots of 34,615 | Maximum absolute error | Changed raw positions | Changed pairwise placements |
|---|---:|---:|---:|---:|
| flat | 34,615 | 0 | 0 | 0 |
| source | 34,615 | 0 | 0 | 0 |
| source_library | 34,615 | 0 | 0 | 0 |
| catalogue | 31,979 | 1.78e−15 | 3 | 0 |
| route | 31,979 | 1.78e−15 | 3 | 0 |
| balanced_route | 12,644 | 6.22e−15 | 3 | 0 |

For each of the six controls on all 845 owners, every within-owner pair kept its above and tied flags in both directions under `casmi.metric.place`. All outputs were byte-identical after reversing within owners and restoring slot order. The original literal order prediction failed on the single owner described above. This comparison covers the aligned, fixed-support control scores. Subsequent nonlinear combinations or a literal sort by score and key need their own checks.

37373 passed [six tests](../../tests/test_v35_prior_packet.py) in .537 CPU-s and .257 GiB RSS. Export used 1.99 CPU-s, .828 GiB RSS, .546 GiB sampled anonymous peak during the differential. Verification used 2.52 CPU-s and .854 GiB RSS. Scoring the preprojected input in 40 batches of owners sharing both selectors took 10.43 ms CPU in the export, 11.74 ms CPU in the replay. These measurements exclude model initialization, data access, gathering batches and checking output hashes. Zero GPU.

### 2026-12-11 · Live input contract

The [issuer](../../scripts/v35/prior_packet.py) needs NumPy, the coefficient packet and its external digest. Omit both selectors only for genuinely new owners. That policy averages the five coefficient rows before normalization and the eight library intercept rows separately. It has synthetic fixture coverage only. Replaying the archive requires both explicit selectors from the earlier projection. Panel selects curation, route and source. Library selects only source_library. Upstream training history and proposal selection still apply.

```python
from pathlib import Path
from scripts.v35.prior_packet import PriorIssuer, project

packet = Path("data/tmp/v35_prior_packet_20261211/prior.json").read_bytes()
model = PriorIssuer(packet, "0deed03f507bf65544c80f46f121b35578f5b0774982f2adf9fb346f37a6352e")
catalogue, route = project(generated, channel, fields)
scores = model.score(start, generated, channel, catalogue, route)
```

Supply a contiguous block of distinct canonical keys per owner and the first slot index of each owner in `start`, without a terminal offset. Empty owners are allowed. Each slot has a boolean `generated` for the winning primary drawing and an integer `channel` (0 search-only, 1 shared, 2 writer-only). Writer-only slots count as generated. The caller selects the winning drawing and merges the guided flag with membership in the guided route before projecting.

`project` accepts exactly the named finite vectors in `CATALOGUE` and `ROUTE`. It transforms the six catalogue counts and support with log1p after flooring at zero and clips core retention to [0, 1]. It zeroes catalogue fields on generated rows and route fields on catalogue or writer-only rows. Pass already projected float64 matrices of width eight and nine directly to `score` in that same field order. Neither interface reads a measured seed similarity. Winning drawings, support counts and membership still reflect spectrum-guided search.

The six read-only scores rank high first. Flat assigns zero. Source and source_library give search-only zero and use the shared and writer-only Direct intercepts. Catalogue scores curation only. Route adds the seed-stripped generation score. Balanced_route normalizes route inside each present catalogue or generated channel and splits mass equally across those channels. No grade, production integration or new-query performance claim.
