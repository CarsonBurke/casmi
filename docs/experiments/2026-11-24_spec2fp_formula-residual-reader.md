---
date: 2026-11-24
line: spec2fp
arm: formula-residual-reader
status: completed
topics: inverse, architecture, training-recipe, shortcut-leakage, eval-protocol
result: Held-out gate failed. H1 .0240 and np500 .2341 standalone, np500 fusion −.0028, fixed-formula association-shuffle loss .0094, W1 union-128 −11 truths.
code: src/casmi/spec2fp/model.py
---

## 2026-11-24 · Formula-residual multi-fingerprint reader

The [guarded population](2026-11-24_spec2fp_guarded-inputs.md) supplies measured scans with exact joint embargoes. `casmi.records find 'per-bit likelihood'` found the [toy joint read](2026-11-19_legacy_toy-joint-answers.md), where independent bit likelihood scored .211 and low-rank CCA .161 on frozen K1 buckets. The [P3 comparator](2026-11-12_legacy_november-6-p3-spectrum-fingerprint-feature-likelihood-frozen.md) fine-tuned the incumbent inverse tower, scored raw Bernoulli likelihood and measured no fusion lift. No weights or spectral features from either reader initialize this experiment.

**Treatment.** Four 256-wide peak layers with measured m/z, adduct, collision energy, intensity, neutral product and loss. Fit signed Fourier functions of the atom-count difference between two product ions. Their phase features factor exactly into query and key channels, avoiding an element-by-peak-pair tensor. Missing assignments retain raw m/z and intensity and have zero relative formula bias. Score and report independent formula-residual weighted Bernoulli likelihood and a low-rank contrastive arm separately. Calibrate posterior logits and weights on internal selection only. The independent score is an additive bit model. Its all-zero offset is constant within a formula and remains in comparisons between formulas.

**Population.** Sample measured public NP, other public, and Enveda-180 acquisitions at .55/.25/.20, subject to a hard .25 Enveda-180 cap measured on sampled physical scans. Use bag scan dropout including one scan and intensity/CE perturbations. Reuse the existing CSR Morgan r3/4096, atom-pair and torsion presence, plus shared binary Morgan r2/2048. Cache only absent r1 and MACCS bits per distinct drawing. Score only admissible lists and retain the joint embargo on contrastive negatives. Hash the finished tensor packs and exact composition before the profile. No outer panel chooses weights, temperatures, bit masks or stopping.

**Reader controls.** At inference bind the candidate's neutral formula hypothesis before annotating the held query. Encode each distinct bag/formula once, and use a bit projection or the scored roster's CSR. Compare np500's archived spectrum permutation, record mass/adduct compatibility, and shuffle peak/annotation and intensity associations with the physical bag and formula fixed. A reorder of complete peak tokens preserves a set encoder's evidence. Read exact-formula foreign bag swaps as a separate control where a pair exists.

**Predictions and gate.** Forecast H1 .17–.25 standalone, np500 .45–.61 and np500 fixed fusion change −.01 to +.035. Predict .05–.20 median within-query right/permuted Spearman and at least .05 MRR loss under the fixed-formula association intervention. Promote only at the brief's stronger gates: H1 ≥.25 and positive H1 fusion, np500 ≥.5977 and ≥+.02 fixed fusion with positive ≥.8 nearest-rival slice, positive W1 np and pub non-member moves and SetRank union-128 recall, and positive discrimination on clean_z/z_np. Report the fixed comparison scope and exact expected-tie RR@25.

**Profile before fit.** Run 50 true listwise training updates on the staged BF16 model and its real input shapes, after recording compilation separately. Use fixed CUDA replay and measure whole-lease utilization separately from steady updates. At batch 256 × 96 peak tokens, the dense projection and MLP floor is about .39 TFLOP per training update before attention, bit heads, and contrastive targets. Forecast 1–5 GPU-s of warm updates in the 50-step study, with 2.7–4 GiB peak allocated device memory for resident input, activations and optimizer. Seal the realized host/VRAM declarations and attempt limit against the exact pack before submitting. The 80% busy and under-20-minute conditions apply to each full training lease.

## 2026-11-24 · Registered read complete

The [resident fit](2026-11-24_spec2fp_resident-fit.md) finished all 16,384 updates. The [held-out gates](2026-11-24_spec2fp_held-ranking-gates.md) establish that this checkpoint should stay experimental. Its spectral posterior improves proper internal bit loss and ranks full clean-z injected truth buckets above the tie control. H1 and np500 standalone discrimination, np500 fusion, spectrum-use checks and W1 nomination miss the promotion thresholds.
