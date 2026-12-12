---
date: 2026-12-11
line: v34
arm: slate-model
status: completed
result: "845 Direct development owners, corrected whole-slate RR25 .385115 raw → .420765 conditional, Δ+.035650 (776-contrast simultaneous [.005327,.065973]). Direct .787209. 1,681,201 edges."
topics: forward-model, likelihood-q, shortlist, eval-protocol
code: scripts/v34/slate_model.py
scratch: data/tmp/v34_slate_20261211/model/
---

## 2026-12-11 · Signed physical evidence for every offered key

[36744](2026-12-11_v33_physical-correction.md) fitted an odd 100-coordinate physical correction on 13,646 local training pairs. Its single-acquisition close-pair accuracy rose .84004 → .86494 on 261 internal held pairs. [36788](2026-12-11_v33_issue-physical.md) verified a stripped inference package 8d2e6058 against all 9,212 Direct votes. [Cross-channel overrides](2026-12-11_v33_physical-transfer.md) lost .02444 versus Direct and gained .00206 [−.00463,+.00916] versus raw on 845 development owners. This read asks whether the same correction changes ranking on the entire offered support. No label, challenger policy, incumbent score, candidate source, correction refit or protected roster enters prediction.

### 2026-12-11 · Design and predictions before issuing

Issue the [fixed Direct slate](2026-12-11_v34_slate-inputs.md) in all 34,615 slot positions. For each measured scan take every unordered pair of its n available distinct keys once. Use the [unmodified signed calibration](../../scripts/v33/issue_physical.py) tied to be0e1c8a FoldA, including whole-acquisition contributions on scans without selected peaks. Score every pair, including across formulas. Applying a same-formula calibration to different formulas is an extrapolation. For each key i project its signed margins d(i,j) onto coherent log odds by summing over every j and dividing by n, including a zero self edge. This is the unique zero-mean solution minimizing the sum over edges of squared error between score differences and d. Indeed the normal equation for each i is n times its score minus the sum of scores equals its signed row sum. This preserves every raw Forward difference exactly in real arithmetic. [IsoDiff](2026-12-03_isodiff_v2-top8-arbitrator.md) also projected antisymmetric edges, with denominator n−1 and different learned inputs. Here n preserves even a two-way margin's scale.

Keep the mean of per-scan node scores across every available acquisition, with zero for singletons and NaN only for unavailable keys. Primary comparison conditional versus raw. The shared control removes only explicit unique-intensity coefficients. Emit normalized post-clipping potentials once per coordinate and scan–graph for the [balance reader](2026-12-11_v33_response-balance.md) to avoid recomputing evidence. Coefficients enter after projection by linearity. Preserve miss accounting and expected ties through a separate judge with the 845-owner .85/.15 family-paired read in [validation](../validation.md). Predict conditional improves standalone RR25 by 0–.02 over raw with little difference from shared, all three below Direct. No release or selection. Pair consistency, scoring and combinations with priors are independent reads.

Predict synthetic agreement with every direct PhysicalIssuer pair projected by explicit least squares to 1e−11, including clipped channels, signs, empty scans, singleton, changing scans and shuffled rivals. Use a bounded scan workspace, one set of transforms per scan–graph–peak and one residual correction per pair. CPU only via cpujob. Fixtures 2 CPUs, 3G, 42s estimated 4–12 CPU-s (.004 CPU-h), .7 GiB RSS versus ~2 CPU-s and .25 GiB for imports and compilation. Full projection uses about 2M pair votes and 80M ion comparisons. Minimum one authenticated projection read, scan-local transforms, shared shift, cosine and clipped coordinates, one potential per channel. Estimate ~2 CPU-s and .35 GiB RSS floor for compiled arithmetic and mapped inputs, 5–18 CPU-s (.005 CPU-h) and 1.1 GiB RSS including verification and imports, two CPUs / 3G / 55s. Zero GPU. Record actual census and hashes. Store scores.npz, reusable basis and receipt with source digests.

### 2026-12-11 · Independent parity and retained signed edges

Projection 7bf65f43 has all 34,615 slots available on 2,053 scans (84,107 measurement–graph keys, 3,245,385 observed rows). [Independent geometry](2026-12-11_v34_calibration-geometry.md) checked a compiled node implementation against all 10,749 archived keys and 33,166 edges, maximum node error 7.11e−15. Numerical noise at exact pair ties can change the last bit of a derived ordering. Fixture job 36903 exposed that the synthetic package had shuffled even the base score. Keep raw first as required by the signed package and shuffle all other channels. 36905 passed 4 fixtures including independently solved least squares, per-coordinate clipped features and empty scans.

Preserve one extra float64 conditional margin per unordered edge in ascending (scan ID, left graph row, right graph row) for the independent stability and replay audits. Include the zero-peak scans. Check against direct portable scores on the synthetic fixture and sign hashes of every file. This adds about 15 MiB, one frozen dot product per edge, no separate evidence read or score choice. Use the same previously declared CPU budgets for the updated fixture run and single production projection.

### 2026-12-11 · Frozen implementation

36942 passed five [CPU fixtures](../../tests/test_v34_slate_model.py) in 2.13 s pytest, peak anonymous .11 GB. The [model](../../scripts/v34/slate_model.py) uses NumPy to transform each distinct measured candidate peak and a compiled loop for shared support, the shrunk intensity shift, cosine terms and the clipped edge accumulator. Only the weighted measurement mean and shift depend jointly on both candidates in the residual computation. No pair-by-peak table is materialized. The [publisher](../../scripts/v34/slate_model_issue.py) opens only the grid axes, slot offsets and inverse assignment pointers by digest, fixed physical channels and stripped calibration. It leaves the MRR read to the [judge](2026-12-11_v34_slate-judge.md). Execute once in a fresh output directory with the signed full physics receipt.

```bash
scripts/host/cpujob --mem 3G --threads 2 --time-limit 55s --name v34-slate-model -- .venv/bin/python -m scripts.v34.slate_model_issue --physics-sha "$PHYSICS_SHA"
```

### 2026-12-11 · Complete score publication

36972 verified [grid](../../data/tmp/v34_slate_20261211/physics/receipt.json) 075fa0502e8a64a499602301036db073e3c2f71b09fa47f66bfd8be1ee54a1d6 and signed [receipt](../../data/tmp/v34_slate_20261211/model/receipt.json) 0f796d600748992ae7da0bcb582f2b93f623cb30d84fa8c6cc9745b9890a1dbc. It took 2.777 CPU-s, .438 GiB peak RSS and .145 GiB sampled peak anonymous memory, below the forecast with cached native code. All 34,615 slots on 845 owners received three finite [scores](../../data/tmp/v34_slate_20261211/model/scores.npz) ffa8f9d8. The model used 84,107 scan–graph observations and 1,681,201 unordered edges on 2,053 scans, including the 18 without selected ions. No target or exposure array used.

[forward.npy](../../data/tmp/v34_slate_20261211/model/forward.npy) and [basis.npy](../../data/tmp/v34_slate_20261211/model/basis.npy) give 84,107 centered raw offsets and 100 projected calibrated coordinates per instance in the signed package order, 65 MiB together. [edges.npy](../../data/tmp/v34_slate_20261211/model/edges.npy) contains the 13 MiB upper triangle for the conditional arm. These bind the complete grid and its slot assignment, and apply only to this roster. No independent reordering by candidate metadata. 36971 [independent verification](2026-12-11_v34_calibration-geometry.md) found maximum absolute node error 7.11e−15 across the original, permuted and reduced rosters on 64 sampled scans plus all 18 empty groups. On 63/64 sampled scans the pair differences could not all be recovered by scalar subtraction. A different set of competitors requires reprojecting the induced graph.

### 2026-12-11 · Publication replay

36982 [independent reconstruction](../../data/tmp/v34_calibration_geometry_20261211/edges.json) matched every conditional slot potential and all 9,212 archived edges to 1.07e−14. No archived sign or tie changed. On the expanded grid the projection reverses 27,828 of 1,681,201 signs, and 181 of 2,053 scan leaders lost at least one head-to-head comparison. Those reversals reflect the measured nonadditivity of the input, and do not establish an accuracy effect.

### 2026-12-11 · Instrument correction before rerun

[Full physics](2026-12-11_v34_slate-physics.md) found that 36736 and its extension 36947 used zero instrument codes from the archived development shim, including 738 QTOF or Orbitrap acquisitions. The first projection remains the exact control for that policy. For the instrument-sensitive read, apply the **identical** 204cb103 reducer and 8d2e6058 calibration to the separately signed physical grid with serving instrument codes. Use only the changed scans for edge computation. Reflink the original coordinate and edge arrays and replace the affected ranges. Re-average across the original scan and slot assignments for all arms. Require unaltered values on slots with no corrected scans, identical number and order of all keys and preserved Forward and scoring definitions. Prediction before any corrected grade: raw and both calibrated arms change on most affected owners. Predict less than .02 change in overall RR25, with direction uncertain due to jointly changed BF16 packing.

Same unit CPU budget and command limits, one file with the original and new tests. For production two CPUs / 3G / 42s. Floor one signed physics and parent digest pass, ~600k affected pair evaluations and array writes, .9 CPU-s / .26 GiB including imports and mapped pages. Anticipate 2–7 CPU-s (.002 CPU-h), .65 GiB RSS with prior basis, signed grid and row writes. No GPU or labels. Retain a distinct model_domains/ receipt beside the control.

### 2026-12-11 · Archived-domain grade and correction implementation

[37006 grade](2026-12-11_v34_slate-judge.md) found all-slot RR25 on the 845 exposed owners .393795 raw → .415834 conditional. The +.022039 95% pointwise interval was [.009132,.036744], with simultaneous [−.001174,.045253] across that 120-contrast menu. Shared .416086, Direct .787209. No overall replacement gain. These are historical observation-policy numbers with instrument ID zero. The [grader](../../scripts/v34/slate_judge.py) preserves incumbent order on physical ties and uses expected RR on the final slot scores. Family draws are paired. No interpretation as an unseen result or leaderboard forecast.

37036 passed all six fixtures. [Domain patch](../../scripts/v34/slate_model_domains.py) 7ea8380b uses the same inference and aggregation code as the original issuance. The new fixture compares against fresh full projection after changing two disjoint scan blocks including a zero-peak scan, with an intervening unchanged block poisoned during incremental calculation. All edges, centered coordinates and candidate scores matched exactly. Use the new domain receipt hash below.

```bash
scripts/host/cpujob --mem 3G --threads 2 --time-limit 42s --name v34-slate-model-domains -- .venv/bin/python -m scripts.v34.slate_model_domains --physics-sha "$PHYSICS_DOMAINS_SHA"
```

### 2026-12-11 · Instrument-corrected publication

37056 verified [corrected grid](../../data/tmp/v34_slate_20261211/physics_domains/receipt.json) 22df6343ee06333a05d8b28c9968320e1425a15122e1b97399952f053cb2ba7f and issued [model_domains/receipt.json](../../data/tmp/v34_slate_20261211/model_domains/receipt.json) bd417cfa501dfcd3353aa358e6fdf2b4a97ac1e38e8683bf0f8049f54acadd35 in 1.318 CPU-s, .306 GiB peak RSS and .066 GiB sampled anonymous. Replaced 602,901 edges on 30,192 changed scan–graph rows across 738 scans. [Scores](../../data/tmp/v34_slate_20261211/model_domains/scores.npz) 53951dfd preserve all 20,336 unaffected slots exactly. On the 14,279 slots with affected acquisitions, each arm changed 14,197 values by >1e−11. Mean absolute centered change was .22573 raw, .48654 conditional, .48521 shared. All 34,615 slots retain all three scores. The corrected [forward](../../data/tmp/v34_slate_20261211/model_domains/forward.npy), [basis](../../data/tmp/v34_slate_20261211/model_domains/basis.npy) and [edges](../../data/tmp/v34_slate_20261211/model_domains/edges.npy) files reuse unchanged rows from the original. A response rerun must bind the new model digest and the same slate and prior receipts.

### 2026-12-11 · External grade on measured instrument codes

[37110](../../data/tmp/v34_slate_judge_20261211/domains.json), SHA-256 a9fda4e9e0a427fe41f3eca1106e00b34359aae451f0fc8073501b3fb8a10eeb, graded the corrected slate with the same expected RR25 and incumbent ordering for physical ties. On all slots and all 845 reused owners, raw .385115 → conditional .420765. The paired gain +.035650 [.020249,.050018] exceeded the predicted 0–.02 range. The simultaneous interval over 776 contrasts was [.005327,.065973]. Shared .419754 was −.001011 [−.005993,+.003626] against conditional. Correcting domains shifted conditional by +.004931 [−.003168,+.012364]. As expected for the unchanged instrument, timsTOF scores were unchanged. The ancestry-restricted 15,027-slot exchange improved +.020924 [.011057,.033090] against raw, simultaneous [−.001797,.043646], retaining Direct on ineligible slots. Physical evidence there still includes all competitors.

On the full slate the same-formula cross-channel debit decreased .31694 → .29177 from raw to conditional and the within-channel debit decreased .20684 → .19521. Together they account for the net improvement, with a small opposing change in different-formula ordering. But Direct .787209 has corresponding debits .04764 and .08798. Conditional minus Direct was −.366444 [−.394657,−.337973]. The calibrated evidence improves this physical control on these offers. Replacing Direct would cost substantial score. The missing priors, different conditioning and prior use of this panel prevent attributing the whole discrepancy to a single mechanism. No protected or leaderboard claim.
