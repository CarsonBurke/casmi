---
date: 2026-11-27
line: specworld
arm: substructure-v3-families
status: completed
result: Cached r3 and atom-pair bits yield R@128 .66900 W1 disjoint, .82200 NP500 and .77273 H1. Four epochs in 119.8 s at 47.8% attributed GPU busy. Recall and utilization gates missed.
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

The held score stage reads at most 5.55 GB of packed r2 and CSR indices for the whole-slice portion. It orders physical row ordinals once and visits each of 92 cache shards in monotonically increasing row order. The additional candidate-score buffers and its ordinal maps allocate less than 0.4 GiB before library and roster overhead. Expect under 65 CPU-s with Numba compilation, use 3G host and two CPUs with a 3 min allowance. Validate CSR output against packed MSB-first dense results in a mixed-shard fixture.

## 2026-11-27 · Completed extra-family read

The full fit (28260, snapshot `4fc1eee79cbc`) ran 5,012 updates and four signed epochs, visiting 961,600 owners. The checkpoint SHA-256 is `83b65d3a0586fe04fe0d5102ab09aee1595198ef1626d8fa814f39f5fe3a1fbe`. The final logged batch's posterior BCE was .07884 and prior BCE .09389 on all 8,192 bits. Different bit prevalences prevent comparing these loss values directly with v2's 2,048-bit losses.

The held read matched all 3,390 v2 query IDs, candidate drawing counts and legacy flags. It scored exactly 8,261,601 physical catalogue drawings using the published CSR shards with no fallback featurization.

| True-formula R@128 | V2 formula odds | Expanded EMA, r2-only scores | Expanded EMA, full scores | Full minus same-EMA r2 (95% formula bootstrap) |
|---|---:|---:|---:|---:|
| W1 strict | .72390 | .71104 | .71784 | +.00680 [−.00340, +.01679] |
| W1 donor-disjoint | .68512 | .67156 | .66900 | −.00256 [−.01538, +.01084] |
| NP500 | .79800 | .81400 | .82200 | +.00800 [−.01200, +.02800] |
| H1 | .74675 | .74026 | .77273 | +.03247 [−.00654, +.07335] |
| W1 legacy K128-pruned | 78/111 | 80/111 | 73/111 | −.06306 [−.11818, −.01754] |
| W1 legacy K128-pruned, donor-disjoint | 61/91 | 62/91 | 56/91 | −.06593 [−.12222, −.01099] |

NP500 and H1 improved relative to v2 while W1 donor-disjoint lost .01612. Formula bootstrap intervals for each paired full-minus-r2 gain on the three main panels include zero. The NP500 minus-v2 point estimate was +.02400 with CI [0, +.05005], and the H1 estimate was +.02597 [−.01935, +.07190]. No panel reached its recall target. On the same expanded EMA, excluding the extra scores recovered more W1 prune cases. The r2-only scoring control retains extra-dimensional supervision and donor inputs during training, so it measures the impact of adding scores at inference.

On fixed NP500 K64, full formula odds gave right .28704, archived perm .12120, fixed-right replay .15941 and matched median rho .55765. The same model's r2-only scores gave .29497, .13717, .17694 and .58088, respectively. These are uncalibrated formula-odds controls, with no promotion claim.

| Stage | Scoped wall s | CPU-s where available | Peak anon GiB | Peak VRAM GiB | GPU busy |
|---|---:|---:|---:|---:|---:|
| Target pack 28253 | 10 | — | 1.02 | — | — |
| Profile 28255 | 23.0 | 26.2 | 1.77 | 3.87 | 5.8% |
| Full fit 28260 | 119.8 | 123.3 | 1.54 | 3.93 | 47.8% |
| Held CPU prep 28256 | 26 | — | 1.38 | — | — |
| Held GPU encode 28261 | 15.1 | 17.6 | 1.61 | 1.25 | 3.0% |
| Held CPU scoring 28263 | 42 | — | 1.11 | — | — |

Warm replay over 5,009 updates averaged 22.068 ms wall and 22.068 ms on the CUDA timeline. The end-to-end fit met six minutes and missed 70% job-attributed GPU busy. In 12 overlapping samples other jobs averaged 46.1 points of attributed activity, the card averaged 94.6% utilization, and this job's peak share was 62.4%. CPU scoring took 35.86 s in process including fixed controls. The fit remained 256-wide, so this experiment does not measure widening. Twenty-six focused tests and the records check passed. H2 stayed sealed.

[Fit](../../data/tmp/specworld_substructure_v3_20261127/families/fit/fit.json) · [Whole-slice report](../../data/tmp/specworld_substructure_v3_20261127/families/eval/whole.json) · [Paired recall](../../data/tmp/specworld_substructure_v3_20261127/families/eval/paired.json)
