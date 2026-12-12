---
date: 2026-12-12
line: discovery
arm: atom-prism
status: completed
result: "41971/78/81 detector NLL on 4008 8.38981 vs 9.03109 product, 11.52595 reflected. W1 −.00268 [−.00568,−.00012], prospective +.00297 [−.00020,+.00618]."
topics: forward-model, neural-ranker, training-recipe
code: scripts/discovery/atom_prism.py
scratch: data/tmp/discovery_atom_prism_20261212/
---

## 2026-12-12: atom-prism (discovery)

[41597](2026-12-12_discovery_atom-origin.md) measured-isomer ion labels, held aggregate .97496 yet NP500 −.01243. [41799](2026-12-12_discovery_atom-neighbor.md) local translations confounded. [41774](2026-12-12_discovery_atom-amplitude.md) within-scan amplitude permutation. [Generative](2026-11-26_path-ion-full_generative.md) v3 misses W1. Records search mass defect decoder, site mixture and full partition found no matching implementation.
Train a normalized distribution for each single observed ion without any candidate rivals. Use native FIT 61,952 measured positives, held-family FIT 4,008 for selection. Conditional on scan metadata, adduct, precursor and abundance only. Draw from actual equal-scan quadrature (including the existing near-precursor depletion). Preserve all charge states. Define product and reflected m/z on a common 2048 Da circle, modulo exact rounded detector ticks at 512/Da. The reflected coordinate is rounded precursor m/z minus the product tick, regardless of charge. Both are permutations of the same bins. A joint distribution over direction and nominal mass, then conditional defect, induces a single normalized distribution on measured m/z. Attend to graph atoms for conditional details. Conditional independent draws used as a composite score with effective count eight. No claim of calibrated joint likelihood.
Forecast held NLL <9 nats, at least .15 nats gain over either normalized direction alone. Exposed exact 15-leading changes at .25 predict +.002 W1, +.004 prospective, +.002 history, +.002 H1 and +.000 NP500. Controls conditional product only, conditional reflected only, nominal-resolution approximation, weak and strong contributions separately, equal direction weights. Fixed independent internal selection by NLL over 32 passes. N-free O4 W1 descriptive. Include entire denominator regardless of selected menu. No protected roles.
Fixtures on small alphabets normalization, branch reversal, equivalent wrapped ticks, information flow and gradients. CPU 3G 2 threads 35s .002 CPU-h .9 GiB RSS vs .55 imports. Profile 96 steps plus extremes 5G host 2 threads 12 GiB device 69s .006 CPU-h 20 GPU-s 2.8 GiB RSS vs ~6s upload, at least 2 GiB staging, ~.36s forward and backward over ~800k points. Full budget after profile.

41965 tiny detector alphabet, normalized probability and gradients on padded site graph pass (2 tests, .37 GB anon). Nominal control mixes two nominal-bin probabilities for the observed product, with potentially different endpoints after reflection. Treat as an approximation. Precision is relative to 500× the stored precursor feature, which can differ from the original float by a tick after rounding. Acquisition covariates include sampled mean and range of positive collision energies. Validation uses the fixed first view of 128 points. Training samples 32 uniformly over the 1024 stored quadrature draws with replacement. Independent audit recommended a device allocation for the fixed training count in captured CUDA execution.

First profile allowed alongside Transport. Graph and quadrature input without K2 loads in training, 256×32×2×512 logits ~.016 GiB before reductions, four times this in no-grad validation. Request 8 GiB device instead of 12. Keep the original profile cap.

### 2026-12-12 · 41967

97 optimizer updates in 2.408s. Medians shared L24/32/48/96 at 5.445/7.879/8.591/33.14 ms for 155/81/5/1 steps per pass. 196 held validation NLL 11.163 after initial updates. 6.42s elapsed process CPU 11.34s 2.54 GiB RSS, 1.81 anon, 3.77 reserved. Training middle metric fraction with larger density on product branch, no orientation labels. Branches are latent, so specialization alone can make the mixture win.
Fit through atom_lab prism. Forecast 65 GPU-s .020 CPU-h 2.7 GiB RSS vs shared ~50s decoder training and ~4s staging plus validation on 4008×128 points each pass. Host 4G 2 CPUs device 6 GiB limit 103s. Issue dynamic 6G 2 CPUs 10 GiB device 94s .012 CPU-h 35 GPU-s 3.3 GiB RSS vs ~6s input plus ~100M points×1024 logits×12B ~1.2TB and ≥2.5 GiB peak device workspace over staging, including float normalization. Grade dynamic 5G 2 CPUs 54s .005 CPU-h 2.7 GiB RSS vs 41905 11 CPU-s. No H1/NP500 tuning. All 7 responses independent of external price. Full coefficient one. Control names graph, global, independent, uniform, isolated, blind correspond to product, reflection, nominal, weak, strong, equal gate.

### 2026-12-12 · Issued measurements

Pass 32 selected, 67.99s. NLL measures the probability of first-view draws, conditioned on acquisition and amplitude. The winning joint model can specialize different modes on either branch. Neither decoder has been refit as a solitary model, and the orientation is latent. Weak/strong use the sampled relative threshold as in 41652.

**prism** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history +0.002562 [-0.002870, +0.007490] 4/6 | -0.00025 -0.00358 +0.00256 +0.00173 +0.00070 +0.00309
- prospective +0.002971 [-0.000195, +0.006181] 5/11 | +0.00275 -0.00928 +0.00297 +0.00202 +0.00179 +0.00284
- w1 -0.002680 [-0.005679, -0.000116] 2/1 | -0.00353 -0.00568 -0.00268 -0.00033 +0.00026 -0.00314
- h1 +0.001157 [-0.006618, +0.010322] 0/1 | +0.00044 -0.00644 +0.00116 +0.00220 +0.00066 +0.00170
- np500 -0.004602 [-0.010164, +0.000212] 5/1 | -0.00200 -0.00235 -0.00460 -0.00354 -0.00115 -0.00430

fit 62.80 CPU-s 2.50 GiB RSS 1.78 anon 4.28 device reserved.
issue 12.95 CPU-s 2.63 GiB RSS 1.86 anon 5.15 device reserved.
grade 9.17 CPU-s 2.48 GiB RSS 1.02 anon.

N-free O≥4 W1 n=253 −.00441. NLL of retained 15-way slates at .25 changes −.02152, −.02660, +.00128, −.02197, +.02179 in the same order. W1 simultaneous interval [−.00682,+.00146]. Fit f7b21f0f907f98a7eab9407643d47a3ad286f94c2fcea6b9cbfc07a35a3d455f. No deployment.
