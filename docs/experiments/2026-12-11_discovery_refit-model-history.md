---
date: 2026-12-11
line: discovery
arm: refit-model-history
status: completed
result: "TRAIN fold 0, 18,038 full-catalogue owners. Joint .50233 vs clean retrained v4 Stage A .42077 on M2 (Δ+.08156 [.07584,.08729]) and .35309 wide. At matched M2 joint .45367, Δ+.03290 [.02768,.03812]. Component read only."
topics: inverse, retrieval-recall, eval-protocol, training-recipe, shortcut-leakage
code: scripts/discovery/refit_model_history*.py, tests/test_discovery_refit_model_history.py
scratch: data/tmp/discovery_refit_model_history_20261211
---

## 2026-12-11: refit-model-history (discovery)

### 2026-12-11 · Before any historical-head fits

How much of the [38015](2026-12-11_discovery_refit-model-catalogue.md)
ordering comes from the retrieval head and training signal versus the
structural dictionary? [The previous production reader](2026-12-11_discovery_live-inverse.md)
uses the Spec2FP-v4 calibrated cosine and Naive Bayes score. The .50795
[older inverse comparison](../bench.md#transfer-decision) is on 1,488
different NP bags with a median 205 identities. The same model scored
.21382 on 113 NP bags with the same representative rule. These are poor
controls for the 18,038 owners with median 2,948 identities in 38015.
38033 found the receiver owners in the historical training pools. 38037
found older OOF assignments do not guarantee the registered family closure.
No old checkpoint can be inherited. A historic
[full training fold](2026-12-09_specaf3-v10-optimum_residual-v6b-oof-heada-c1-prior.md)
also used orders of magnitude more compute.

**Component comparison.** Retain the fresh spectrum encoder input,
initialization, optimizer, learning rate schedule and full 24 passes of
37936. Compare two retrieval methods crossed with two structural inputs
(2,048 Morgan radius-two bits or all 9,216 R2/R3/AP/TT bits). Only
joint × all bits already exists, frozen as 38008. No change to those
predictions. Train the other three conditions from scratch on the same
70,902-owner complement of TRAIN fold 0, both losses using the complete
fit role without any selector, parents or augmentation from other releases.

Recover the historical Stage-A architecture and loss from c2c909d6c
`src/casmi/casmi_one/spec2fp_v4.py` and the actual scorer in
`src/casmi/retrieval/spec2fp_window.py`. Use its logit and normalized
spectrum heads (input adjusted to 256), learned linear normalized molecule
projection, learned temperature, learned rank scale, clamped raw logits and
learned NB multiplier. Retain 64 BCE + 1.5 retrieval CE + .15 KL to uniform
with unrelated spectra using the same target slate. Sample the historical
48 same formula and 16 cross-formula negatives per owner where available,
with the historical 20 ppm window and sparse 100 ppm fallback. Draw only
from fitting keys. Share molecule computation across repeated negatives.
Permutation is cyclic in an independently shuffled live batch because the
new training batches group isomers. Omit unverified database negatives,
distillation, GeMS, MACCS and element auxiliaries, alternate sample weights,
Stage B, the historic transformer and its scan pack. Widening the older
head is an adaptation. The shared trunk tests architecture and objective
components, not which complete historic system wins. Historical training
used different data and negative sampling opportunities.

Primary contrast is joint × all minus Stage-A × all RR@25 on all 18,038
owners. Also compare both methods at M2, both widths within method and
new all vs old M2. Preserve every catalogue member, owner, absence and
target-relative tie rule. Use paired family intervals conditional on the
four specific fits. Repeat the ≥.65 and ≥.80 closest-rival diagnostics
without changing the threshold. Use the independently verified 38041
ranking controls. Test parity with the original native retrieval math and
per-list loss and gradients. Publish scores before reading labels.

Forecast .35 old M2, .39 old wide and .46 joint M2 vs .50233 observed joint
wide. I expect a positive change at common input width with .8 probability
and <.06 gain from the expanded dictionary within joint. I expect the
closest-rival improvement at ≥.80 to be smaller than .04 in absolute value.
Selection of this contrast followed 38015 and 38028 and it is descriptive.

### Compute prediction

Synthetic tests and signed role planning via cpujob, 2 CPUs, 3G, 33s each.
Expect 2–7 CPU-s, .65 GiB RSS each, floor 1 CPU-s and .4 GiB for imports.
Real measured 24-step profile of all three fits, mlq + gpuscope 2 CPUs 5G
and 9G VRAM, 37s limit, forecast 7–15 s, .0042 CPU-h, 2.4 GiB host and 5 GiB
device. Floor 4 s and 1.3 GiB host, 2 GiB device for loading and graph
capture. Full fit forecast 27–88 GPU-s and .025 CPU-h, 3 GiB peak host
and 6 GiB device. 5,040 update steps including optimizer, dense sparse-input
projection, two shared pool products per older arm, and bit-gradient delivery
require at least ~10s at the 37936 speed. Profile the actual batch-specific
pool sizes and replay rate before admission. Issue one shared GPU stream
over 24 GB after independent pinning (forecast 12–32s, .009 CPU-h,
~3 GiB host / 6 GiB VRAM, floor 7 s and 2 GiB host / 3 GiB device based on
38008). Grade on CPU only with 2 CPUs and 5G, expected 9–35 CPU-s
(.0097 CPU-h), 2 GiB RSS, floor 5 s and 1.4 GiB for receipt and order checks.
Total budget .12 CPU-h and 150 GPU-s, 220 if profile requires it.

### 2026-12-11 · Before fit

38048 verified the legacy out-of-fold route's Forward-v5 teacher trained on
106,004 receiver scans. No inherited historic weights or synthetic targets
are permitted in this comparison. 38058 passed five synthetic tests including
native v4 module parity, candidate disjointness, shifted denominator, parameter
gradients, and failure on a modified physical role. 38059 profile measured
7.13 ms per update on historical M2, 3.98 ms joint M2, 13.56 ms on historical
wide. Candidate sharing reduced 65,536 possible negatives plus 1,024 positive
positions to mean 6,985 distinct structures, maximum 8,267 over sampled
batches. 7.05 wall s, 6.48 CPU-s, 2.72 GiB RSS and 2.15 GiB reserved GPU.

38060 signed role 5f23375b, driver d179bde7, historical module 3b0b71e4,
v4 production code a3595fc8. At the measured replay rate 41.4 s of updates
plus setup, fixed role reads and transfer. Expect 47–68 GPU-s, .019 CPU-h
upper estimate and ~3.3 GiB RSS. Allow for larger pools in the full run and
the packed schedule shared across arms. Use 5 GiB host, 5 GiB VRAM and
96s timeout, 2 CPUs and priority 2.

```sh
mlq submit --json --name discovery-refit-history-fit --cwd "$PWD" --priority 2 --memory 5G --cpus 2 --vram 5G --time-limit 96s --env XDG_RUNTIME_DIR=/run/user/$(id -u) --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus -- "$PWD/scripts/host/gpuscope" --mem 5G --vram 5 --time-limit 96s -- env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 "$PWD/.venv/bin/python" -m scripts.discovery.refit_model_history_fit fit --pin 5f23375ba326ea3a0b3db4ce119f4d8db16785adae2e51021ff40d277b8d3eb0
```

### 2026-12-11 · Before scores

38062 sealed `fit/fit.json`
`8b75967f0838d714cee7841d60e71b18e7c955fe174c855d6b5b255bb7a0c56c`,
weights `74feb55728847dfa4c053a7774a11bcec98839f3980431657df17b1882fb7800`.
Each model completed exactly 1,680 updates. 27,497,232 same and 21,954,192
cross-formula negative positions assigned identically across both Stage-A
fits. Mean unique pool 6,739, maximum 8,363, static stride 8,384. No receiver
labels. Final mean fit BCE .04230 Stage-A M2, .04100 joint M2, .06268
Stage-A wide. Learned Stage-A temperatures 16.42 and 24.48 respectively.
4.16, 2.02 and 10.60 ms/update including capture. 43.29 s job, 35.45 CPU-s,
2.23 GiB peak anonymous and 5.11 GiB process RSS. Peak exceeded forecast
on mapped reads during the compulsory acquisition pass. 3,607 MemoryHigh
reclaims, no kills. Avoid redoing the role pass for issuance. Peak GPU
1.65 GiB allocated, 2.44 GiB reserved.

38067 passed six synthetic tests including materializing all three models
from the exact tensor state and reproducing native scores after query
permutation. Profile the actual fixed loaded projections and 3 × 524,288
representative rows without publishing any predictions. Forecast 5–10s,
.0028 CPU-h, 2.2 GiB RSS, 4 GiB VRAM, floor ~4s and 1.3 GiB host /
2.5 GiB device. mlq and gpuscope 2 CPUs 5G and 7G VRAM, 27s limit.

### 2026-12-11 · Before full issue

38068 measured .318/.210/.174s on the three 524,288-row windows,
5.04s overall, 4.67 CPU-s, 1.81 GiB RSS and 3.44 GiB reserved VRAM.
Projected full stream 7–13s, 12–19s overall (~.0053 CPU-h). The
1,058,057,208-byte tape adds ~1 GiB host at publication. Expect 2.9 GiB
RSS, 3.5 GiB reserved GPU. Use 4G host, 5G GPU, 39s limit for I/O.

```sh
mlq submit --json --name discovery-refit-history-issue --cwd "$PWD" --priority 2 --memory 4G --cpus 2 --vram 5G --time-limit 39s --env XDG_RUNTIME_DIR=/run/user/$(id -u) --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus -- "$PWD/scripts/host/gpuscope" --mem 4G --vram 5 --time-limit 39s -- env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 "$PWD/.venv/bin/python" -m scripts.discovery.refit_model_history_issue issue --pin 8b75967f0838d714cee7841d60e71b18e7c955fe174c855d6b5b255bb7a0c56c
```

### 2026-12-11 · Before outcome lookup

38069 sealed `issue/scores.json` SHA256
`67abcf69eca4153ddbb5255a56084e3b8895c8b4ea7ada7995b4a9f49f05f5d2`
and `issue/scores.f32` digest
`6342fc8914bb7f4524a749509108fad3a4c9769de784203ae764d31f4a64f03b`.
88,171,434 pairs per arm, physical representative and owner order fixed.
6.87s stream, 12.09s total, 10.35 CPU-s, peak 2.80 GiB RSS and 3.11 GiB
reserved VRAM. No MemoryHigh events. Total GPU job wall including all
profiles 67.47s. Use independent 38041 control 7bfbe387 and reader
f68ef17a, four matched contrasts plus joint wide minus Stage-A M2. Keep
all outcomes, tie-aware grades, paired family-cluster intervals and 4,096
family bootstrap draws. Same test budget. Grade on two CPUs and 5G,
63s limit because this processes two tape chunks and bootstrap.

```sh
scripts/host/cpujob --mem 5G --threads 2 --time-limit 63s --name discovery-refit-history-grade -- env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=2 .venv/bin/python -m scripts.discovery.refit_model_history_grade
```

### 2026-12-11 · 38073 paired read

The clean historical Stage-A component was stronger than the bit control.
The new joint model beat the same-width Stage-A fits at both widths. The
dictionary interacted strongly with the score and training objective.
Each row uses the same 17,592 hits and 446 zero-credit misses on all 18,038
TRAIN owners. The two right columns concern only the 1,032 covered owners
with a Morgan-2 rival at similarity ≥.80.

| Recipe | RR@25 | First | Recall@25 | ≥.80 full RR | ≥.80 nearest win |
|---|---:|---:|---:|---:|---:|
| Supervised bits wide | .37385 | .26416 | .70656 | .26636 | .58430 |
| Stage A M2 | .42077 | .30605 | .74609 | .29161 | .58140 |
| Stage A wide | .35309 | .23658 | .71238 | .25733 | .58624 |
| Joint M2 | .45367 | .33307 | .78531 | .31254 | .56589 |
| Joint wide | .50233 | .37770 | .83077 | .33264 | .57703 |

| Contrast | RR@25 delta | Paired family 95% | 4,096 family bootstrap 95% |
|---|---:|---|---|
| Joint wide less Stage A wide (primary) | +.14924 | [.14294, .15554] | [.14297, .15555] |
| Joint M2 less Stage A M2 | +.03290 | [.02768, .03812] | [.02762, .03810] |
| Joint wide less joint M2 | +.04866 | [.04348, .05384] | [.04352, .05391] |
| Stage A wide less Stage A M2 | −.06768 | [−.07354, −.06182] | [−.07350, −.06193] |
| Joint wide less Stage A M2 | +.08156 | [.07584, .08729] | [.07595, .08721] |

Stage A M2 beat its forecast by .07077, while wide fell short by .03691.
The primary gain beat the .11233 implied prediction by .03691. Joint M2
missed by −.00633. Widening joint delivered +.04866, within the predeclared
<.06 range. At ≥.80 the nearest direct win change was −.00436
[−.03954, .03082] for joint wide against Stage A M2. The corresponding
full-list gain +.04102 [.02001, .06203] again does not isolate a gain
over the closest isomer.

At ≥10,000 alternatives, joint wide .45995 vs Stage A M2 .35931 and wide
.25323. In the repeated-formula role the forced rotation RR stayed at
.01745 joint wide, .01771 Stage A M2 and .01482 Stage A wide. Uniform
permutations including fixed points yielded .13210, .11182 and .09445.
The advantage on the matched M2 input persists at equal observation and
family closure. The losses, candidate representations, head sizes,
negative construction and score operations vary together. No conclusion
about the complete legacy transformer, its greater training budget, other
panels or the leaderboard follows. The unexpected Stage-A width interaction
is a [separate diagnostic](2026-12-11_discovery_refit-model-density.md).

38071 passed seven checks. 38073 consumed 9.17 CPU-s, 1.80 GiB RSS,
.44 GiB anonymous. Grade SHA256
`6e18a13b41b28576318f2867b44616732ea3240d22e641a1ee8c19458d552a6d`,
order `c191459d28fd695175343d868580712079631b305f8c5f92c3c9806968db4391`.
Keep 286,160,905 bytes of role, weights, receipts, three physical ordinal
orders and grade. The raw score tape is temporary through the diagnostic.

### 2026-12-11 · Retention

After [38082 and 38089](2026-12-11_discovery_refit-model-density.md)
verified the matched component read, 38098 checked both tape and order
hashes and removed the temporary 38069 score file. The original weight
artifact and signed 286,160,905-byte compact bundle are unchanged.

Host gpulog sampled 38069 alone at 169 W and 3.0 GiB. The 38062 training
samples overlap other jobs, including 38064. Their shared active sample
reached 433 W and 6.8 GiB. The overlap prevents attributing power
or allocator maxima to this fit.
