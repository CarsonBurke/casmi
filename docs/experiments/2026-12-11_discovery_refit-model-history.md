---
date: 2026-12-11
line: discovery
arm: refit-model-history
status: running
result: unknown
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
