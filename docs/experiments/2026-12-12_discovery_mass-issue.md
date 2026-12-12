---
date: 2026-12-12
line: discovery
arm: mass-issue
status: completed
result: "38460. Three independent models issued 264,514,302 finite FP32 scores on 18,038 supplied-formula TRAIN owners in one 41.670s catalogue sweep. Seven other channels unchanged and native first-tile comparisons exact."
topics: inverse, eval-protocol, training-recipe, retrieval-recall
code: scripts/discovery/mass_issue.py, tests/test_discovery_mass_issue.py
scratch: data/tmp/discovery_mass_grade_20261212/issue/
---

## 2026-12-12 · Separate m/z precision and anchor supervision at fixed width

Records search found [38428](2026-12-12_discovery_challenge-live.md) measured .303626 to .212570 mixed RR@25 after rounding only fragment m/z in a frozen historical network. That comparison changes the inputs to a model trained on higher precision. Its magnitude need not predict the effect of changing a grid and retraining. Here use the supplied-formula training development comparison with [Structure](2026-12-12_discovery_adaptive-grade.md) .576972 from 38364. Keep 65,536 observation coordinates, ≤640 tokens per owner and 1,024 learned dimensions on both sides. Reuse the independent Structure row in 38360. Fit and publish separate prices for three new treatments in this fixed order.

| Treatment | Measurements | Additional Morgan-2 mean BCE coefficient |
| --- | --- | ---: |
| mass | FIT grid | 0 |
| anchor | Original | 64 × (1 − 2,048 / 9,216) |
| joint | FIT grid | 64 × (1 − 2,048 / 9,216) |

Check both sets of owner offsets, physical scan IDs and owners for identity. Bind the training and receiving projection releases and the FIT grid separately. Predict exact native first-tile parity for all three treatment rows and unchanged completeness on the 20,785,817 representatives in 2,540 tiles. Retain exactly 3 × 88,171,434 FP32 scores in one 1,058,057,208-byte payload on 18,038 supplied-formula TRAIN development owners. No references to target addresses, reserve grades, test rows or model combinations in inference. The separate judge authenticates both trials and compares interventions.

**Compute before access.** Fixtures and a separate CPU metadata plus physical projection check through cpujob, 1 CPU, 3 GiB and 32s each. Forecast 2–7 CPU-s (.002 CPU-h) and 1.4 GiB RSS on full projections against 1.5 CPU-s/.43 GiB imports and .4 GiB for both aligned releases. [38414](2026-12-12_discovery_join-issue.md) used the same three-network Structure path and peaked at .99 CPU and 2.22 GiB RSS. Reuse that admission shape with one CPU, 3 GiB host and 8 GiB device through mlq and gpuscope, priority 2 and 30s limit for a live 3 × 262,144-representative profile. Expect 7–14 GPU-s, .004 CPU-h, 2.4 GiB host RSS, 1.25 GiB anonymous and 6.7 GiB CUDA reserved vs the 38410 profile's 6.1 CPU-s, 2.23 GiB RSS, 1.13 GiB anonymous and 6.34 GiB reserved. Provisional complete issue 50–61 GPU-s, .017 CPU-h and 2.5 GiB host RSS vs 42.89s in 38414's catalogue loop. Lead owns GPU launches. Revise the full estimate using actual profile.

## 2026-12-12 · Before reading the observations

38430 passed all 14 initial CPU fixtures in 2.24s, .45 GiB sampled anonymous. The [projection protocol](2026-12-12_discovery_mass-spectra.md) holds original m/z squared power to within 2e−6 per owner. Independently require this bound and 1–128 m/z tokens, together with exact agreement of each other channel's per-owner length, coordinates and FP32 bits. Recheck with a new fixture where one old mass entry becomes two entries with the same summed squared weight. Repeat the original CPU fixture budget, 1 CPU, 3 GiB, 32s cap, 2–7 CPU-s, .8 GiB RSS against imports of 1.5 CPU-s and .43 GiB.

## 2026-12-12 · 38433 and 38441 fixed role

38433 passed all 15 fixtures including the variable-length power check in 2.07s with .44 GiB sampled anonymous. 38441 authenticated the [training](2026-12-12_discovery_mass-fit.md) contract `8d8674ea664b330e4686eff89cdf862e7ef3138c12509d112f93e42ef0b744f3`, the 38360 control and the two original and adapted measurement projections. The [receiver](../../scripts/discovery/mass_issue.py) SHA-256 is `ef302896e82c7bc1680525a7e43dde801a644ad32a60f344ba25bea8057edfac`. The three model factories produced exactly 99,640,320 parameters each on meta tensors. Every one of 18,038 owner IDs, owner boundaries and 106,004 scan IDs matched. Non-mass IDs and value bits matched per owner. The mass channel's maximum squared power drift was 3.69e−8. Total sparse entries 9,765,861 to 9,818,690. Process 3.705 CPU-s, 1.386 GiB peak RSS and .921 GiB sampled anonymous. Profile and score with `python -u -m scripts.discovery.mass_issue profile --fit <PIN>`, then replace `profile` with `issue`.

## 2026-12-12 · 38455 full issue forecast

Authenticated 38446 [fit](2026-12-12_discovery_mass-fit.md) `3399248635034230cf3a4688f1b52051a8733cec0cf87874c637ecf24ad5bfaf`. Each of the three networks passed exact native scoring on the first tile in all three profile windows. Window times .591/.579/.546s including .062/.055/.062s input reads. Process 6.596 CPU-s, 2.235 GiB peak RSS, 1.172 GiB sampled anonymous, 5.426 GiB CUDA allocated and 6.592 GiB reserved. Estimate 45.41s in 2,540 tiles, 51–59s including startup and 1.058 GB retained prices. Budget .017 CPU-h, 2.4 GiB RSS and 1.3 GiB anonymous. Admit priority 2 through mlq and gpuscope with 1 CPU, 3 GiB host, 8 GiB device and 69s including read variance.

## 2026-12-12 · 38460 full issue

[Receipt](../../data/tmp/discovery_mass_grade_20261212/issue/scores.json) `707dbef711f6dc76d2a09d47138849c1c9c1efb4a16f74aeac33d7858330893e`, 6,079 bytes. Score payload `1b0d6d49b494a21c0e8a54a29d35713a200ead554a4581f00cf0702c6b6a35b6`, 1,058,057,208 bytes. Exact native FP32 checks passed for all first-tile scores. Each new network retained 88,171,434 finite slots after 234,695,464 rectangular comparisons. The same physical menu, original 20,785,817 representatives and 2,540 tiles go through the [independent judge](2026-12-12_discovery_mass-grade.md) with the sealed Structure control. The [allocation audit](2026-12-12_discovery_mass-allocation.md) uses the same two projections.

One CPU, 3 GiB host, 8 GiB device. Actual sweep 41.670s including 4.660s reads. Process 45.711 CPU-s, 2.244 GiB RSS, 1.153 GiB sampled anonymous. CUDA 5.424 GiB allocated and 6.592 GiB reserved.
