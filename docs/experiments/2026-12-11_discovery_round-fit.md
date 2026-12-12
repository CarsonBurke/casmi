---
date: 2026-12-11
line: discovery
arm: round-fit
status: completed
result: "38194, 10,080 updates in 86.87s. 38204 TRAIN 18,038 paired .53156 vs .52845 [Δ−.00130,+.00750] simultaneous, views .53135. Local fell to .48794."
topics: inverse, architecture, eval-protocol, training-recipe
code: scripts/discovery/round_models.py, scripts/discovery/round_fit.py
scratch: data/tmp/discovery_round_fit_20261211/
---

## 2026-12-11 · Learning a discrimination that works without the matching constraint

Standalone catalogue inverse. [38057](2026-12-11_discovery_isomer-fit.md) generalizes at .52845 under supplied formula on 18,038 TRAIN fold-0 receivers and optimizes its own sampled catalogue cross entropy below .012. [Matched drawings](2026-12-11_discovery_isomer-weights.md) showed 83/175 correct assignments with both spectra still picking one candidate. [Structure and observation](2026-12-11_discovery_stem-scale.md) attributes this to differences already visible through the two linear maps and a common spectrum preference. Removing normalizations did not fix it. The first worked example lost half the assignment gap to two adjacent bins. History search found [conditioning dropout](../ideas/conditioning-dropout.md) and [an older inverse feature and conditioning test](2026-11-23_inverse2_bagfast-cond-peaks-step.md) but no paired catalogue comparison of these regularizers. Each arm is a full standalone model. No late blending, known formula at encoding, ancestor transplants, additional seeds or checkpoint selection.

Commit to each complete training schedule of 24 epochs on the 70,902-member physically projected role, 424,020 scans, sampling the same authenticated 588,272 catalogue alternatives in the exact 1,680 updates of 38057. Missing catalogue targets remain zero in [the grade](2026-12-11_discovery_round-grade.md). Receiver queries retain all scans for every treatment. Start each with the original RNG and optimizer schedule.

| Arm | Changed mechanism | Prediction RR@25 | Both correct among 169 acquisition-matched representative pairs |
| --- | --- | ---: | ---: |
| catalogue | Archived reference on this precise task | .52845 | 46 |
| pair | Use the worse independent margin in each measured within-formula contest in addition to normal catalogue training | .5315 | 51 |
| local | Allow cross-products between channel projections before collapsing them | .5350 | 51 |
| smooth | Allocate both fine fields continuously across the original lattice, retaining per-channel norms and capacity | .5300 | 47 |
| views | Half probability all scans, otherwise one of two complementary real acquisition sets | .5390 | 50 |
| regular | Occasionally require fragment-only or loss-only spectrum features and independently hide metadata | .5340 | 49 |
| combined | Local interaction, smooth position, two-sided loss and channel omission together | .5410 | 54 |

Views probes overfitting to the exact training observation. Regular forces both mass conventions to carry signal. Baseline token dropout still applies. Spectrum channels related by construction share an omission mask. The molecular tower receives the complete graph fingerprints. Preserve single-view information when the prospective mask would remove the only evidence. Combined does not use views, which rely on the original binning. Judge with family-resampled simultaneous intervals across the six vs the old reference. Close pairs are mechanistic diagnostics. The 18,038 have already informed model design and the exposure prevents a release estimate.

### Resource declaration

CPU model fixtures and planning, cpujob 1–2 CPU 3–4 GiB, 33s each, 2–9 CPU-s vs 1.6s imports/role inspection and .5 GiB anonymous, forecast 1.7 GiB RSS. Real GPU path profile all arms including bucket captures and replay over two training epochs for cost only, no saved weights. Prior 38057 kept .0118 catalogue CE at completion. 38135 needed 32.18s for two 1,680-update fits. Predict 12–26 GPU-s including projection, graph capture and representative updates, .008 CPU-h, 3.7 GiB process RSS, 2.4 GiB sampled anonymous, <12 GiB device. Minimum 5–7 GPU-s based on startup, upload and replay at warm 7ms per update, 1.6 GiB RSS and 4 GiB device. MLQ 5 GiB host, 15 GiB GPU, 2 CPUs, 43s limit. No duplicate projections of fixed negative rows across observations in a step. Reuse supports across treatments and measure observed step time before setting fit budget. Provisional full run 90–125 GPU-s, .04 CPU-h, controller plus worker up to 4.4 GiB RSS and 3 GiB anonymous vs ~45 GPU-s minimum from 38057 compute bounds and six graph captures. Record actual preflight before launch.

## 2026-12-11 · 38189, 38190 and real path profile 38191

38189 passed 4/4 checks including owner and scan preservation, paired channel omission and alias handling, sparse scatter and arm contracts. 38190 bound plan b034f8c3446ad9f12250e5fcb2c18bf7d469293888694f9e919a0ae4ac5c5a77 and sources f82973b7230a0eb5ea45a384494e88e60131243eb6678c2dc588313d3e7b3cce. The models train on matchable observations from the physically isolated fit route. The newly smoothed inputs preserve the other six channels byte-for-byte and the two complementary views cover every owner. P(full coordinates, fragment family absent, loss family absent) = .60/.20/.20. Drop metadata with independent probability .25, subject to keeping at least one nonempty coordinate.

38191 upload and graph profile over 840 actual training steps took 12.145s including 2.912s of projection and support upload. No fitted state was retained. Peak 2.405 GiB RSS, 1.451 GiB sampled anonymous, 3.968 GiB device allocated and 11.700 GiB reserved. The first 70 steps of pair paid 1.81s for loading kernels and graph set-up. Subsequent epoch times for pair/local/smooth/views/regular/combined were .554/.590/.543/.544/.547/.605s (7.76–8.64ms per step). All six were finite. End-to-end projected training time 81.2s replay plus 9–15s upload, planner, serialization, capture and exits. Forecast 80–96 GPU-s, .029 CPU-h, 3.1 GiB anonymous with child and six retained state dictionaries, 3.5 GiB child RSS, 12 GiB reserved device. 4 GiB host cap, 15 GiB VRAM, 2 CPUs, limit 121s including 25% timing variance. All six whole schedules in one worker. No further data preparation or intermediate metric reads.

## 2026-12-11 · 38194 full fits and 38204 comparison

Fit SHA-256 f2e57ab3a99f574c999d040202f4f24ec4ec59856cbc379d9ad6662c152a9109. All 10,080 updates completed in 86.871 seconds including upload. Worker CPU 87.56s, scope CPU 90.43s, worker 2.390 GiB peak RSS and scope 2.305 GiB sampled anonymous. GPU peak allocated 3.968 GiB, reserved 11.699 GiB. The [independent grader](2026-12-11_discovery_round-grade.md) reproduced catalogue .52845 and assessed 617,200,038 scores.

| Arm | Fit seconds | Sampled catalogue CE, last epoch | RR@25 | Top 1 | Strict both of 169 |
| --- | ---: | ---: | ---: | ---: | ---: |
| pair | 14.56 | .01383 | .53156 | .40564 | 49 |
| local | 14.18 | .00693 | .48794 | .36512 | 40 |
| smooth | 13.07 | .01111 | .52984 | .40551 | 41 |
| views | 13.10 | .01277 | .53135 | .40661 | 40 |
| regular | 13.18 | .04486 | .52534 | .39744 | 37 |
| combined | 14.54 | .03741 | .50115 | .37762 | 38 |

The local fit had the smallest training loss and largest generalization deficit. Most loss accrues to distant competitors, growing with catalogue size. The pair prediction was within .00006 on this round, though its interval includes zero. The most optimistic prediction (combined) missed by .03985. Pair also lost .01163 on strict choice among the 1,032 nearest rivals with similarity ≥.80. Ordered responses improved in the separate measured reciprocal diagnostic. The priors behind each diagnostic differ. The [actual slate comparison](2026-12-11_discovery_inverse-live.md) tests the stronger transfer requirement. Neither training fit nor this adaptive mixture of diagnostics supports promotion.
