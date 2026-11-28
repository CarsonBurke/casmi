---
date: 2026-11-27
line: specworld
arm: substructure-v3-families
status: planned
result: unknown
topics: architecture, training-recipe, neural-ranker, retrieval-recall, analogs
code: scripts/specworld/substructure_families.py, scripts/specworld/train_substructure_v2.py, scripts/specworld/evaluate_substructure_families.py
scratch: data/tmp/specworld_substructure_v3_20261127/families/
---

## 2026-11-27 · Expand the signed Bernoulli targets and donor features

[Substructure v2](2026-11-27_specworld_substructure-v2.md) gave .68512 W1 disjoint, .798 NP500 and .74675 H1 R@128 with formula odds. Previous [Spec2FP](2026-11-24_spec2fp_held-ranking-gates.md) used several fingerprint families together and does not isolate their effect. Add present bits of Morgan r3/4096 and atom-pair/2048 to the existing r2/2048 target and own donor fingerprints. Reuse the same 256-wide four-layer spectrum trunk and donor-alignment weights. Avoid simultaneous widening so the topology of the bit representation is the substantive change. Increase only dimensionality of the fingerprint projections. Fit the same signed B192 four-pass plan and proper unweighted Bernoulli loss, with no candidate-list objective. Evaluate full formula odds and the same model's r2-only score from its first 2,048 logits. The paired read isolates extra bits at scoring, while the full comparison includes latent training changes. Do not claim the new formula-odds head passes the separate v3 null gate.

Coverage audit found every signed V4 owner (240,400/240,400) and every distinct held catalogue drawing (8,261,601/8,261,601) had a nonempty inverse CSR record in the signed physical stores. The V4 corpus ordinal store matched the exact-SMILES shared inverse cache on 8,192/8,192 sampled index/count vectors. The staged inverse-catalogue manifest is d52f708b7f562da9de26d5d2a0f50ed1a4183703885c8ce2c4db1604706a50a4 and its DB release exactly matches the isomer store. In contrast Morgan r1/MACCS covered 240,251/240,400 fit owners and only 19,420/131,072 uniformly sampled catalogue drawings. Leave it out and omit the TT channel to focus the incremental test on r3 local motifs and atom-pair topology. Use exact cached drawings for every held donor and K64 nominee, with absence of any requested cache row treated as a coverage error rather than triggering regeneration. H2 stays sealed.

Targets are true-formula R@128 above .72 W1 disjoint, .90 NP500 and .80 H1, with four signed epochs under six minutes and at least 70% attributed GPU busy. Prediction is some gain on the isomer-rich NP500 and H1 formulas. Width/control effects and correlated hashed families could also reduce shortlist discrimination despite better BCE.

### Compute

Target prep packs 240,400 × 768 bytes, 184.6 MB. The existing r2 and signed role/scan bank stays shared. Read only cached CSR and signed owner roles. Predict under 45 CPU-s and 1.5 GiB anon. Declare 3G, two CPUs and a 2 min allowance. Held prep adds at most 28 MB of donor inputs and 38 MB of fixed candidate bytes, estimated less than 60 CPU-s and 1.7 GiB anon plus page cache. Keep it off the GPU lease.

Train with the v2 captured path. The extra 6,144 dimensions add a bounded head/backward cost against roughly 0.55 TFLOP per update of trunk arithmetic (2.8 PFLOP per fit, ideally 28 GPU-s at 100 effective TFLOP/s). The output activations and resident bits add device memory. Profile 48 signed B192 updates first, declaring 6 GiB VRAM and 3G host. Held score reads packed r2 plus staged CSR feature indices, in physical DB-shard order, without reading count values or making dense candidate copies. Full catalogue scan has 1.72B inverse entries before excluding TT, and reads up to 3.43 GB of existing CSR indices. Since fit-only null calibration is outside this recall experiment, this arm does not estimate an 8,192-square null covariance.

The 48-update captured profile (28255) completed at 3.9 GiB VRAM and 1.8 GiB anon. It included startup and synchronization, with warm B192 device spans mostly 16–26 ms per replay under shared admission. For 5,012 signed updates, project 85–200 s warm replay based on the profile and v2 fit, plus checkpoint and cold-cache margins. Use the confirmed 3G host and 5 GiB VRAM with a six-minute attempt cap for the complete fit. The full extra-bit fit does not run the large covariance calculation. Held encoding and CPU ranking stay separate. Encoding uses one pass over 4,390 fixed-width spectral views, roughly half the input arithmetic of v2's analog-paired encode. Use 3G host, 2.5 GiB device and a 3 min compile-inclusive allowance.
