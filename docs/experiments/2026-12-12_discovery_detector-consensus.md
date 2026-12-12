---
date: 2026-12-12
line: discovery
arm: detector-consensus
status: running
result: unknown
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
