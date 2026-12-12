---
date: 2026-12-12
line: discovery
arm: regate-supplement
status: completed
result: "40642/43 production diagnostics on 845 and 1,438 exposed products. 40554 balanced+D scalar .57674/.76967 vs 40469 +.00290/+.00678, simultaneous 95% [−.01437,.02018] and [−.00457,.01813]. Heavy79 fell .035."
topics: inverse, training-recipe, eval-protocol, dev-panels
code: scripts/discovery/regate_supplement*.py, tests/test_discovery_regate_supplement*.py
scratch: data/tmp/discovery_regate_supplement_20261212/
---

## 2026-12-12 · Does the larger physical training set help at the production retrieval boundary?

Records searches for deployment-innovation, conditional-innovation, 40433, 40343, 40503 and 40469 found [40554 production training](2026-12-12_discovery_deployment-innovation.md), [40569/70 FIT on the same competition](2026-12-12_discovery_regate-innovation.md), [40482/83](2026-12-12_discovery_deployment-regate-reader.md), [40503/04](2026-12-12_discovery_prospective-regate.md) and [39910](2026-12-12_discovery_deployment-repeat.md). Earlier 39910 comparisons found some gains from supplementary coverage in the physical model. The deeper site reader won against the older mixtures under new gates. This trial fits the same reader as 40469 on FIT and a B4 production supplement. Exposure-only diagnostic on two previous raw rosters, extra training contact possible. No protected comparisons or claim of evaluation. No new contact joins or test.

Use [40554](../../data/tmp/discovery_deployment_innovation_20261212/fit/receipt.json) 4cd1b8a27a039d3f28736182facca14c28c32aa58eefb2b81b1bfccb84c01de7. Score scalar and dual, sharing inputs and no predictions. Reuse the complete 40381/40396 extension on the two alternative orders and original controls. Collect old products and just the additional old full measurements referred to by the new products offers. Resolve each old owner-structure once. Apply calibration only after restoring every score. Use the exact 40554 report coefficients with 40404 D or raw base, plus native erasure of the overlap correction, and cross-swap 40469 scalar coefficients as a sensitivity. Reproduce 40547 calibration algebra after assigning new measurements to 40232. Verify physical controls by comparing the old products first against independently batched extension controls with the 40433 threshold. Verify full geometry selections with exact offsets and products references before charging. All 40469 baseline decisions to be replayed under their previous proof.

Primary balanced products + D, 40554 scalar minus 40469 scalar on the identical 845 and 1,438 product choices. Secondary dual vs scalar, each vs 40469 half, effect of transferring the 40469 correction to 40554, D sensitivity and 40125 mixed vs balanced vs previous Structure with the same intervention. Preserve historical .85/.15 mixture and prospective raw average charging missing entries. Simultaneous 8,192 paired molecular-family draws across all listed core contrasts including reached-only inventory, structure and total log loss separately among balanced products. Report acquisition and prior concentration as in 40482/83 plus all named NP diagnostics, equipment and chemistry. Predict balanced+D scalar .579/.765 vs 40469 .57383/.76289, dual .577/.766. Expect the largest improvement in O-rich N-free and heavy historical. Additional B4 contact may contribute. Multiple point estimates sensitive to similar chemistry exposure do not identify board score.

CPU fixtures 2 CPUs 3 GiB 35s .003 CPU-h .7 GiB anonymous vs .5 imports. Parent-approved priority 2 GPU issuance 2 CPUs 4 GiB host 4 GiB device, cap 49s. Forecast 18–28 GPU-s including staging against 40547 5.74s for new candidates plus 40226 18.05 CPU-s original 4 × 9. Expected peak device 2.65 GiB and host 3.4 GiB RSS / 2.5 anonymous, floor 1.52 GiB device for new plus one original geometry at a time. CPU verify and sign 2 CPUs 4 GiB 48s .006 CPU-h 2.8 GiB RSS 1.6 anonymous vs 40564 12.84 CPU-s and 1.44 RSS. Separate grade per exposed role 2 CPUs 5 GiB 60s .009 CPU-h 3.5 GiB RSS and 1.8 anonymous vs 40569/70 23.13/21.96 CPU-s and 1.53 anonymous. Use casmi.usage, queue counters and frozen checksums.

### 2026-12-12 · 40554 calibrated response on the full re-gate

Fixture 40601 passed both archive overlay checks, 40627 passed all three including numerical coefficient replacement. [40611](../../data/tmp/discovery_regate_supplement_20261212/issue/receipt.json) cfbd36e10710746e40e8e0ffd262cc7709b617d1cc04ff49616e88eac76ffcea. Original products measurements 108,096 and 180,580 plus 2,056 and 2,401 unique old full offers and the same 232,344 extension addresses. Duplicating the first 2,257 old products leaders across the two batches changed scalar responses by at most 2.87e−6 and dual responses by at most 2.87e−5. Calibration a,b from the training manifest for scalar .5504941344261169,.40378791093826294 and for dual .5896227359771729,.40257927775382996. 6.98s staging and 2.70s forwards, 13.71 CPU-s, 3.45 GiB RSS, 2.38 anonymous, 1.28 GiB device allocated and 2.23 reserved. One 65.6 W sample with 14.8% SM activity. The two-CPU reservation peaked at one. Archive reads consumed the larger share. mlq saw 926 MemoryHigh reclamations near the 4 GiB cap, mostly file pages.

[40633](../../data/tmp/discovery_regate_supplement_20261212/prices.json) 7d42764e94bfd4c03f647c6f20df32f1ac8efdd438c5edff1712bdb091de9fab reproduced all 40469 score digests before emitting the calibrated decisions. 14.07 CPU-s 1.52 GiB RSS and 1.06 anonymous. [40642](../../data/tmp/discovery_regate_supplement_20261212/history/report.json) 8c1675e525bc4a20b117ff70be859a607248ce1ff9d81d3238dae5a146d32970 and [40643](../../data/tmp/discovery_regate_supplement_20261212/prospective/report.json) d127213aec6ad2ff8e8f81433845f1d2f677f8064650b6b7ff35f076d9b1c6d6. 20.17/19.35 CPU-s in scope, 25.04/24.03 total, 3.20/3.14 GiB RSS and 1.50/1.55 anonymous. All 40469 scalar and trained half references, including strata, matched.

| Reader | Structure + D | Mixed + D | Balanced | Balanced + D |
|---|---:|---:|---:|---:|
| 40469 scalar | .54946/.75865 | .56920/.76462 | .56811/.76258 | .57383/.76289 |
| 40554 scalar | .55469/.76316 | .56792/.76821 | .57095/.76922 | .57674/.76967 |
| 40554 dual | .55740/.75987 | .56611/.76922 | .56748/.76725 | .57019/.76799 |
| 40554 scalar under 40469 calibration | .55450/.76371 | .56758/.76855 | .57104/.76930 | .57672/.76975 |
| 40554 scalar with no discount | .53045/.74662 | .54186/.75360 | .55909/.75628 | .56297/.75687 |

Primary 40554 scalar vs 40469 balanced+D +.00290 paired [−.00769,.01171] / +.00678 [+.000010,.01352]. Simultaneous over 84 contrasts [−.01437,.02018] / [−.00457,.01813]. Within-formula log loss −.01613/−.03001 and formula loss +.02196/−.00043 on 532/1,238 reached. The fitted coefficients transfer almost identically. The differences arise predominantly from the physical reader. Erasing calibration in 40554 costs .27886/.10841 total log loss. Diffuse prior isomer contests n=209/518 improved in structure loss 1.571→1.554/.931→.857. Concentrated n=316/712 moved 1.068→1.052/.325→.326.

| Existing stratum | n | 40469 | 40554 scalar | 40554 dual |
|---|---:|---:|---:|---:|
| History C2 NP | 381 | .6155 | .6227 | .6122 |
| History NP250 | 99 | .6989 | .7084 | .7100 |
| History heavy | 79 | .7190 | .6839 | .6956 |
| History timsTOF | 496 | .4183 | .4210 | .4192 |
| History N-free O≥4 | 251 | .4362 | .4340 | .4317 |
| Prospective timsTOF | 738 | .8396 | .8495 | .8463 |
| Enveda NP | 38 | .7552 | .7868 | .7705 |
| Enveda-180 | 700 | .8441 | .8529 | .8504 |
| GNPS | 400 | .6976 | .7077 | .6990 |
| MassBank | 300 | .6614 | .6558 | .6672 |
| Prospective N-free O≥4 | 90 | .5525 | .5459 | .5408 |
| Historical training and v13 clear on prospective | 1,367 | .7621 | .7686 | .7673 |

The optimism about heavy and oxygen-rich transfer failed. On heavy, both structure and formula losses worsened, 1.019→1.162 and .103→.149. The aggregate prospective benefit includes the dominant Enveda-180 share of timsTOF, and the small set of 38 NP cases remains imprecise. The existing masks do not exclude extra B4 contacts. The historical masked C3 arm has zero catalogued answers among these offers. Strata are raw unweighted means and cannot be added to estimate the weighted aggregate or the public score.
