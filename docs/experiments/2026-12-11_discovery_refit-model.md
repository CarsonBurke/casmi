---
date: 2026-12-11
line: discovery
arm: refit-model
status: completed
result: "TRAIN fold 0. Same formula among 12,750 owners .95938 joint vs .92407 bits, Δ+.03530 [.03217,.03843]. All 18,038 keys .71095 vs .47360. Close isomers .77813 vs .76000 on 823, interval crosses zero."
topics: inverse, retrieval-recall, eval-protocol, training-recipe, shortcut-leakage
code: src/casmi/inverse/refit.py, scripts/discovery/refit_model*.py, tests/test_discovery_refit_model.py
scratch: data/tmp/discovery_refit_model_20261211
---

## 2026-12-11: refit-model (discovery)

### 2026-12-11 · Before training or receiver scores

[37883](2026-12-11_board_panel-nested.md) defines the fixed family plan.
[37850](2026-12-11_board_panel-inner.md) finds that ordinary owner splitting leaves
50.86% of receivers with another family member in a four-fold fit. [Inverse edit training](2026-11-23_inverse2_inverse-editft.md)
improved hard ranking without improving the bit probe. [Member errors](2026-12-11_discovery_member-structures.md)
include pairs with identical Morgan bits. Test whether joint ranking and wider cached
structural targets can recover isomer ordering under a fresh family exclusion.

Use only the signed 530,024 TRAIN pairs. The single fixed (0,) complement of
`a635b0832480ca9054a0f75e5356bd12b99860e37757a28659e9767e94f083b0` gives
70,902 fitting owners and 424,020 scans. Evaluate once after freezing both models
on the remaining 18,038 TRAIN owners in 10,668 families, 106,004 scans. No selection,
pretrained or downstream ranker weights, external negatives, references, evaluation panel,
private data, calibration, promotion or reserved 992. Use every owner once per epoch.
Validate the physical membership of each input against the independently signed role.

Read sparse shared mass, loss, precursor, isotope, adduct and acquisition channels
from the TRAIN measurement pack, without owner or family identifiers as features.
Train a learned projection and residual network to predict cached presence bits
(Morgan radius two and three, atom pairs, torsions, 9,216 total) relative to fitting
bit frequencies. The control scores by cosine similarity between predicted log odds
changes and the candidate bit vector. The joint model also learns a molecular tower
and a spectral tower, with symmetric in-batch retrieval and within-formula choice.
Interleave randomly ordered formula groups, randomize owners within each group,
and keep broad negatives. Both arms share initialization, batch order, fingerprint
supervision, one seed, full final checkpoint and 24 optimization epochs. The CUDA
trainer stages a single authenticated physical input pass and reuses it in memory.

Primary is joint minus bits expected RR@25 among all owners with at least one
*other* exact-composition candidate in TRAIN fold 0. Evaluate every candidate from
all 18,038 unique keys without adding or removing a target. The formula restriction
is an oracle diagnostic only. Report unrestricted retrieval, formula sets of at least
four, and same-formula Morgan R2 Tanimoto ≥.65. Use the repository tie rule. A cyclic
within-composition reassignment tests dependence on matched spectra. Report paired
family-cluster standard errors conditional on the frozen fits. This available-answer
TRAIN bank has a different composition and coverage from a real open catalogue.

Predict the primary joint RR .64 versus .60 bits, with .70 probability the difference
is positive, smaller gains on close pairs. Expect joint unrestricted RR .16 and
recall@25 .36. Expect same-formula RR to fall by >.08 after cyclic reassignment.
No further fits on these outcomes.

### Compute declaration

Use cpujob with 2 CPUs and 3G for synthetic fixtures and plan creation, 34s each.
Forecast 2–8 CPU-s (.0023 CPU-h), .75 GiB RSS against the ~1.5 CPU-s and .4 GiB
import and tiny-tensor minimum. All real model work uses mlq and gpuscope on 2 CPUs,
4G and 6G VRAM. First profile representative fit-role projections, gradients and
full optimizer steps without any receiver or model publication. Forecast 8–24 GPU-s,
<.007 CPU-h, 2.2 GiB RSS, 2.5 GiB VRAM. Floor ~4 s, 1.2 GiB host and 1.1 GiB device
for signed inputs, startup, resident packed rows, parameters and optimizer.
Then fit both arms (25–100 GPU-s each including startup, <.056 CPU-h combined,
~2.7 GiB RSS and ~3.5 GiB device). Dense 65,536 × 256 spectral projection and gradient
cost ~4.76 TFLOP per epoch. Fitting 24 epochs per arm needs at least ~114 TFLOP
per arm plus sparse scatter, structural projections and updates. Expect ~3 GPU-s
minimum per arm for matrix work, ~1 TiB of memory traffic and setup. A separate
frozen scoring pass compares all key pairs in blocks without writing the score matrix.
Predict 5–15 GPU-s and <.005 CPU-h, 2 GiB RSS and 2 GiB VRAM, minimum ~3 s
and 1 GiB each for signed loads and ~12 TFLOP. Update budgets from the profile
before further launches. Combined GPU budget 224 seconds.

### 2026-12-11 · Profile and recipe freeze

37927 passed six synthetic tests, including value and derivative parity for both kernels,
exact padding exclusion in both retrieval directions and rejection of duplicate or
foreign training rows. 2.80 CPU-s and .43 GiB resident. 37930 projected all 70,902
fitting owners, 38,456,637 sparse tokens in 18,957 formula groups. Alternating 24
real batches gave .551 ms dense vs .934 ms EmbeddingBag forward plus gradient.
Relative BF16 discrepancies were .00267 forward and .000041 gradient. Keep dense.
After graph capture the control used 1.67 ms per batch and joint 3.11 ms. These
were throughput checks only. No receiver scores or saved fit. 6.05 s wall,
5.57 CPU-s, 2.37 GiB peak process RSS, 1.75 GiB sampled anonymous, 1.13 GiB
GPU allocation and 1.97 GiB reserved.

37932 (.994 CPU-s, .38 GiB resident) froze the physical training declaration
`d26e6a524ec8d9fc245ade1979d50d84f8f30d30d6ee35aadd191a9d73c8fad1`.
Signed inputs are targets c662d700, structures 73a914f2, spectra 1749ccdc.
The fit role 771bec5f contains 424,020 physical pairs. Trainer 618c515a, adapter
bfd424e4, model 6c1581e3. The optimizer uses shuffled groups in chunks of at most 32,
batch 1,024, 70 steps per epoch, padded tail masked. AdamW .0025 and .025 weight decay,
4% linear warmup then cosine to .00025. Fingerprint loss ×64, joint adds mean
bidirectional retrieval and one directional conditional loss. The fixed score is
40 times the bit cosine and, for joint, 24 times the learned embedding cosine added.

Profile predicts 8.0 s of model steps for both complete fits plus signed physical
verification, startup and publication. Expect 14–26 GPU-s, .0073 CPU-h, ~2.4 GiB RSS,
~2 GiB anonymous and 3 GiB device with context. Floor 8 s at measured throughput
plus ~4 s overhead. Budget 44s, 4G host, 4G device, 2 CPUs. One physical pass
via Plan.fit followed by 24 GPU visits per arm.

```sh
mlq submit --json --name discovery-refit-profile --cwd "$PWD" --priority 2 --memory 4G --cpus 2 --vram 6G --time-limit 39s --env XDG_RUNTIME_DIR=/run/user/$(id -u) --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus -- "$PWD/scripts/host/gpuscope" --mem 4G --vram 6 --time-limit 39s -- env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 "$PWD/.venv/bin/python" -m scripts.discovery.refit_model profile
scripts/host/cpujob --mem 3G --threads 2 --time-limit 34s --name discovery-refit-model-plan -- env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m scripts.discovery.refit_model plan
mlq submit --json --name discovery-refit-train --cwd "$PWD" --priority 2 --memory 4G --cpus 2 --vram 4G --time-limit 44s --env XDG_RUNTIME_DIR=/run/user/$(id -u) --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus -- "$PWD/scripts/host/gpuscope" --mem 4G --vram 4 --time-limit 44s -- env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 "$PWD/.venv/bin/python" -m scripts.discovery.refit_model fit --pin d26e6a524ec8d9fc245ade1979d50d84f8f30d30d6ee35aadd191a9d73c8fad1
```

### 2026-12-11 · Before the fold 0 read

37936 trained both networks under the registered plan, 1,680 optimizer updates each.
Control 19,664,384 parameters, BCE .09025 to .05021. Joint 22,354,176 parameters,
BCE .09274 to .05692, in-batch loss 3.566 to .01094, within-formula 1.063 to .00549.
These are fit losses only. [Fit report](../../data/tmp/discovery_refit_model_20261211/fit/fit.json)
`5795aef62737e5430dbea2d2e7f748a6bdf918a3486c5165004adcd8335c0f25`,
producer 5fb3d7d9, weights cf7d301d. Total 15.09 s wall, 14.32 CPU-s, 1.85 GiB
sampled anonymous, 1.08 GiB device allocated, 1.97 GiB reserved. Process peak RSS
4.14 GiB exceeded the estimate during physical verification. The fit also incurred
6,064 cgroup high events with mapped pages, no cap or OOM events. A future teacher
bank should amortize immutable measured-block verification across its consumers.

37945 passed ten synthetic tests (1.97 CPU-s, .43 GiB resident), including corrupt
weights, tie and miss credit, candidate order and rotation. [Grader](../../scripts/discovery/refit_model_grade.py)
04d1376e rechecks model and training ancestry before opening the receiver. Use
FP32 scores for rank accuracy with the same BF16 observation storage as training.
Each cyclic placebo assigns the next key in lexical order within formula, then
reattributes the grade to its target's family. The primary interval uses a
family-cluster sandwich for a paired mean with fits fixed. Budget 28s with
4G host and 4G device, 2 CPUs, same grading forecast as above.

```sh
mlq submit --json --name discovery-refit-grade --cwd "$PWD" --priority 2 --memory 4G --cpus 2 --vram 4G --time-limit 28s --env XDG_RUNTIME_DIR=/run/user/$(id -u) --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus -- "$PWD/scripts/host/gpuscope" --mem 4G --vram 4 --time-limit 28s -- env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 "$PWD/.venv/bin/python" -m scripts.discovery.refit_model_grade
```

### 2026-12-11 · 37947, fixed family receiver

[Grade](../../data/tmp/discovery_refit_model_20261211/grade.json)
`e701f8c98d96f79a3ff6a76f6bfbd8cee2a08c24a40ad04d522fee299d3b8589`.
Scores refer to the frozen key bank of TRAIN fold 0. All 18,038 owners supplied
one distinct molecule, so availability was guaranteed. The subsequent rows
use the target's true formula for evaluation only. Comparisons are paired
means with 95% family-cluster intervals conditional on the two frozen fits.

| Competition | Owners | Families | Bits RR@25 | Joint RR@25 | Difference | Joint first | Joint recall@25 |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| All 18,038 keys | 18,038 | 10,668 | .47360 | .71095 | +.23735 [.23095,.24375] | .62471 | .90598 |
| At least two keys with the same formula | 12,750 | 7,847 | .92407 | .95938 | +.03530 [.03217,.03843] | .92690 | .99992 |
| At least four | 8,242 | 5,502 | .91316 | .95629 | +.04313 [.03887,.04738] | .92417 | .99988 |
| At least one R2 Tanimoto ≥.65 rival | 823 | 330 | .76000 | .77813 | +.01814 [−.00081,.03709] | .58445 | 1 |

The primary change includes 1,214 wins and 384 harms. A random tie over all
same-formula keys gives .46501 RR. Rotating spectra within these formulas
gives .34415 for bits and .33582 joint, a matched-minus-rotated joint difference
of +.62355 [.61498,.63212]. This control forces every query away from its
original target. It tests matching the whole observed bag, including collection
and instrument cues. It cannot attribute the change to chemistry alone.

The +.03530 primary gain is close to the forecast, but absolute RR and unrestricted
recall far exceeded it. The median same-formula set had just five keys, the maximum
37. Only 823 of the 12,750 had even one close competitor by the stated criterion.
The latter sample saw 175 wins against 139 harms and the interval includes zero.
A catalogue with many more close decoys or missing keys is the necessary next test.
Training combines the additional tower and ranking losses, so their individual
contributions remain unresolved. These data establish feasibility of a fresh
teacher trained with a complete family exclusion. They do not estimate leaderboard RR.

37947 used 5.03 s wall, 4.86 CPU-s, 1.82 GiB process RSS, 1.22 GiB sampled
anonymous, 1.33 GiB allocated GPU and 2.32 GiB reserved. Total GPU job wall
time for profile, training and grade was 26.17 s. Artifacts total 171,575,215 bytes.
The score is `inverse.spectrum(indices, weights)[0] @ inverse.candidate(bits).T`
with the two trained [encoders](../../src/casmi/inverse/refit.py) in evaluation
mode. [The grader](../../scripts/discovery/refit_model_grade.py) exposes a frozen
loader and verifies all issued model bytes and the complete fit declaration.
