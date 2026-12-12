---
date: 2026-12-12
line: discovery
arm: detector-consensus
status: completed
result: "42073/80/84 precise projection consensus held stable RR .85085 vs .84986, 3531 natural .85387 vs .85520. At .25 prospective +.00632 [.00362,.00929], W1 −.00284, NP500 −.00879."
topics: forward-model, architecture, training-recipe
code: scripts/discovery/atom_detector.py
scratch: data/tmp/discovery_atom_detector_20261212/
---

## 2026-12-12: detector-consensus (discovery)

### 2026-12-12 · Shared law over several high-resolution detectors

Search mass alias and count-min found [40090](2026-12-12_discovery_residual-mixture.md) on signed Enveda anchors but no comparable folded-mass correction. [42035](2026-12-12_discovery_fragment-polynomial.md) and [42041](2026-12-12_discovery_fragment-transfer.md) use one nominal and one precise cyclic projection. [42062](2026-12-12_discovery_fragment-posterior.md) found .84986 raw held 4008 on the four paired tree/scan draws, but raw .25 W1 −.00260 NP500 −.00968. A false fragment can have good nominal and fine probabilities for different chemical reasons. [Detector consensus](../ideas/detector-consensus.md) tests whether removing those aliases helps the actual isomer task. No evaluation or protected input.

Train identical 32 passes, 61,952 positive FIT owners with identical measurement addresses, four tree choices, optimizer, directed H transfer and charge model. Keep nominal and 243.719 ticks/Da learned-background channels, add three precise channels at 431.163, 509.347 and 593.781 ticks/Da, 2048 bins per channel with Gaussian blur 1.45 ticks, acquisition-conditioned background proportion with uniform shape for these additional phases. Optimize half nominal and half mean of four precise negative log probabilities. Select on the original pair composite NLL for direct comparison to 42041. Minimum over precise responses at matched physical scale tests whether the shared peak dominates candidate discrimination. The minimum is an unnormalized diagnostic. Keep the additional high-frequency mean log probability as a proper composite. Probe whether collapsing repeated observed ion addresses affects transfer. Report all forced/retained 15-way held, v13 H1, W1, NP500, history and prospective including Enveda-180. Prespecify arms and scaling before issue.

Predict original pair held detector NLL within .04 of 5.75979 and ranking lift +.004 on 4008 using the narrower channels, at least +.002 on 3531 natural. Forecast +.001 W1, +.004 prospective, +.002 E180 and nominally nonnegative NP500 on the consensus control relative to the incumbent. CPU fixtures 3G 2 threads 39s .003 CPU-h ~1 GiB RSS vs .55 imports. GPU real profile 5G host 2 CPUs 7 GiB device 61s .006 CPU-h ~16 GPU-s 3.2 GiB RSS vs 42040 ~6s staging, 32×256×3×24×5125×64 bytes plus FFT and graph. Reuse the signed postorder and CUDA implementation. Cost full fit after profile.

### 2026-12-12 · 42070/71

42070 CPU test passed .51 GiB anon. Exact phase match to original channels, point-mass maxima, normalization, gradient. Profile 42071 33 steps 2.51s, elapsed 7.02s process CPU 11.29s RSS 2.91 GiB/2.17 anon, 3.96 device reserved. Common 155 L24 at 8.37 ms and 81 L32 at 9.23 ms, five L48 and one L96 dominated by first capture. 32×242 updates, ~67s measured steady work + staging ~6s and validation. Expect ~86 GPU-s .025 CPU-h, 3.2 GiB RSS 2.3 anon, 5G 2 CPUs 5.5 GiB device 192s guard allowing prior shared-card 2.1× slowdown. Signed training via atom_lab detector.

### 2026-12-12 · Before held races

Use the same four midpoint-quantile acquisitions paired with four variants of the tree as [42062](2026-12-12_discovery_fragment-posterior.md), for held and all exposures, with 42041 raw baseline from 42056 FP16 compressed global terms 22/23. Report stable rank, same cohorts and original comparison. This is a different acquisition integration from 42047. Held includes all 4008, the original 3531 retained and 477 injected at slot 15. On E180 report all 700, all reachable via 128, and retained by 15. Use original width-15 position increments only and do not rearrange the tail.

First three arms are old pair under new fit, nominal+geometric mean over three sharper channels, nominal+minimum of the three sharp channels (primary). All use four times the sum of average nominal and average precise log score. Then distinct variant of primary, precise consensus alone (×8), nominal alone (×8), broad consensus, broad geometric, precision increment, alias increment, existing raw donor. Distinct averages once per equal observed float32 m/z per scan within the sampled support. Broad controls apply extra Fourier Gaussian smoothing to make the same three sharp channels match the original physical sigma 1.45/243.719 Da. Both use the same uniform noise type as new fine. Multiply broadened values by the respective rate before comparing, an owner-independent Jacobian converting ticks to Da. Alias increment is primary − sharp geometric, precision increment primary − broad consensus. These diagnostics do not guarantee a common path is responsible for every matched bin. Only the new fit old pair and proper composite geometric arms admit detector NLL interpretations. The model, background and resolution differ between the new channels and original pair.

CPU test of induced aliases and score decomposition 3G 2 CPUs 38s .003 CPU-h ~1 GiB RSS vs .55 imports. Paired CUDA issuance built on 42054/56, anticipated 24 GPU-s .009 CPU-h 3.6 GiB RSS/2.3 anon vs 42056 ~5 seconds shared FIT initialization, .54M charged distributions at ~10 μs each per profile extrapolated to forward-only five channels plus 42044 exposure loads. 5G 2 CPUs 8 GiB device 75s guard. Grade 5G 2 CPUs 53s .005 CPU-h 2.7 GiB RSS/~1.2 anon vs 42062 8.74 CPU-s for 7 tapes. No protected panel or external action.

### 2026-12-12 · 42073, 42079, 42080, 42084

[Training](../../scripts/discovery/atom_detector.py) 8c6bc416dc09fa4449186c056d6870ce6021d57ae92d61403c144e6f6a9a5b99 selected pass 32. Original nominal/fine NLL 4.82714/6.70376, composite 5.76545 (+.00566 vs 42041). 86.15s elapsed vs 86 forecast, 81.00 process CPU-s RSS 2.97 GiB, 2.17 anon, 4.26 device reserved. 42079 synthetic exact old alias test passed. [Issue](../../scripts/discovery/detector_issue.py) fb0f3538e00eb0a669209ac7882c0a4c7e50f4a2ee129362b900d178783986d3 15.42 CPU-s RSS 3.08 GiB/2.18 anon and 2.43 reserved. CUDAGraph replay of 60,120 held positions 3.36s. [Grade](../../scripts/discovery/detector_grade.py) 177343a13383cae7405807cf781f206da1b381e2ae7edb59e58f01ac27ed0a35 13.35 CPU-s RSS 2.55 GiB/.99 anon.

Stable 15-way ranks as 42062, diagnostic conditional on correct key present. Donor uses exact saved FP16 scores. Numbers in order 42041 donor, same detector with new weights, sharp geometric, sharp consensus, broad consensus, distinct measured m/z.

- 4008 held .84986 .84705 .84834 .85085 .84989 .83566
- 3531 natural .85520 .85090 .85109 .85387 .85337 .83895
- 477 injected .81034 .81855 .82802 .82851 .82412 .81132

With expected tie credit instead, held donor .84887 and consensus .85072 (difference +.00185 ±.00353 family SE). List NLL 1.10187→1.06446 at the fixed scale. Held ranking did not meet the predicted +.004. The small gain is concentrated among forced last-slot targets. Removing multiplicity costs .015 raw RR, conditional on the same sampled support. This motivates [amplitude as a mark](2026-12-12_discovery_detector-mark.md).

| Exposure | prefix hits | donor raw RR | consensus raw RR | consensus Δ at .25 [95%] | donor Δ at .25 |
|---|---:|---:|---:|---|---:|
| history | 513 | .5927 | .5898 | +.00578 [−.00019,+.01151] | +.00365 |
| prospective | 1223 | .7328 | .7296 | +.00632 [+.00362,+.00929] | +.00374 |
| W1 | 762 | .3127 | .3180 | −.00284 [−.00679,+.00002] | −.00260 |
| H1 | 122 | .3426 | .3629 | −.00113 [−.00624,+.00371] | +.00304 |
| NP500 | 474 | .2626 | .2500 | −.00879 [−.01582,−.00267] | −.00968 |

Raw is mean across prefix hits only, using expected tie credit. Updates include every owner and use the original weighting. Prospective consensus vs donor +.00258 [.00008,.00528], simultaneous [−.00127,+.00644]. Enveda-180 raw among 648 prefix hits .83980 consensus vs .84313 donor, .85049 geometric. Across all 700 +.00455 consensus at .25. The grade file maps blind to broad and graph to same detector under the new fit. Broad smoothing uses a rate Jacobian, while sharp uses probability per native tick, so the direct precision contrast includes relative tick widths under the minimum. Comparing consensus and geometric within one blur avoids that issue. The gain on exposures prior to v13 does not support release. No new evaluation or submission.
