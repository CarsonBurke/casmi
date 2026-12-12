---
date: 2026-12-12
line: discovery
arm: atom-amplitude
status: completed
result: "41774/76/78 validation pair accuracy .69365 NLL .52125. History +.00373 [+.00085,+.00759] W1 +.00032 prospective −.00099"
topics: forward-model, neural-ranker, inverse, training-recipe
code: scripts/discovery/atom_amplitude.py
scratch: data/tmp/discovery_atom_amplitude_20261212/
---

## 2026-12-12: atom-amplitude (discovery)

[41747/53](2026-12-12_discovery_reaction-supply.md) training-only, matched N-bearing isomers, single active side with ≥2× ratio change .71981 by log intensity vs .67874 active-side probability. [V33](2026-12-11_v33_physical-correction.md) found removing shared intensity costs .03448 near. Search intensity order and rank found [ideation](../ideas/2026-11-28_ideation_order.md) and recurring weak ions, no amplitude permutation result. Train a physical, conditional assignment distribution without any negative molecules. Take two distinct peaks uniformly in one scan. Given their measured intensities as an unordered set, compute odds for the real vs swapped assignments. A molecular energy independent of ion or a candidate-independent ion intensity term can respectively cancel from the odds or model background. A model of branch yield, adduct and competition can separate the alternatives. Model independently scores the compatibility of each log amplitude with its candidate's K1/K2 assignments, m/z and acquisition before taking the four-term contrast. Hide the abundance from the entire physical encoder. No rank or position. Normalize continuously over same-scan pairs, omit exact amplitude ties. Predict lower NLL than log(2), >.68 sign accuracy on held non-ties. Predict incremental joint conditional evidence +.004 prospective +.001 history +.003 W1 +.001 H1 and NP500. Compare real and reversed assignment, without physical support and controls isolating weak and strong. Two independent mechanisms can improve assignment while hurting molecule selection, either different plausible chemistry explains the same marginal evidence or an overconfident fitting error predicts the wrong structure.
Only 61,952 positive FIT and 4,008 validation positives, original signed 39785 and K2. No B4. Balanced random same-scan pairs 64 per crop, 8 held views of 64 pairs each for challenge, one deterministic view for epoch selection on NLL. No change in competition labels. Use 32 effective comparisons per owner before applying .25 as primary, subjective scaling because many pairs repeat a measurement. Report assignment accuracy and molecular outcome separately. Unit 3G 2 CPUs 32s .003 CPU-h ~1 GiB RSS vs .55 imports. GPU profile 6G host 14 GiB device 2 CPUs 72s ~30 GPU-s .009 CPU-h 3 GiB RSS vs 6s setup ~2 anon plus training step, previous 25s cold kernels across widths.

### 2026-12-12 · 41765/66

Three tests pass including blinded probes and cancellation. 97 updates 15.49s including width specializations, elapsed 20.35s 20.81 CPU-s 2.69 GiB RSS 1.98 anon 4.58 device. Validation .61734 correct and .62934 NLL on 252,185 non-ties. L24/32 warmed 3.75/4.01 ms. 24 passes predict 34 GPU-s .010 CPU-h ~2.8 GiB RSS vs 22.6s warm replay plus validation ~3s setup ~5s and 2.0 anon. 6G host 7 GiB device 2 CPUs 72s with concurrent traffic. Issue 5G host 7 GiB device 2 CPUs 51s ~15 GPU-s .005 CPU-h 2.8 GiB RSS vs 41755 6 CPU-s for similar K2 live computation and 1.9 anon. Grade 5G 2 CPUs 51s .005 CPU-h 2.6 GiB RSS vs 41757 8.78 CPU-s 1.05 anon. Columns blank, reversed, joint, joint minus blank, both above .01 and any below .01 recorded intensity respectively. Weak + strong additive on same denominator.

### 2026-12-12 · Issued measurements

Epoch 24 of 24 after 28.70s. Validation 252,185 untied assignments among 4,008 true owners. This measures pair order within an observed spectrum. A common preference among measured peaks can predict order on many wrong molecules too.

**amplitude** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history +0.003731 [+0.000845, +0.007593] 2/5
- prospective -0.000993 [-0.003581, +0.001358] 7/3
- w1 +0.000324 [-0.000957, +0.001766] 0/1
- h1 -0.004221 [-0.012607, +0.000443] 1/0
- np500 -0.000950 [-0.003613, +0.000992] 1/0

fit 29.12 CPU-s 2.59 GiB RSS 1.92 anon 4.58 device reserved.
issue 5.43 CPU-s 2.67 GiB RSS 1.95 anon 1.81 device reserved.
grade 9.95 CPU-s 2.55 GiB RSS 1.04 anon.

