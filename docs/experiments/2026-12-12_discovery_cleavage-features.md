---
date: 2026-12-12
line: discovery
arm: cleavage-features
status: running
result: unknown
topics: inverse, architecture, speed
code: src/casmi/inverse/cleavage_features.py
---

## 2026-12-12 · Retain directional chemistry and measurement uncertainty

Record searches for ion-bridge and attachment-rank found [38647](2026-12-12_discovery_ion-bridge.md) with 34,365 positions sharing covered-peak support and [36669](2026-12-11_discovery_attachment-rank.md) near equality among tied supports. Decode [packed incidence](2026-12-12_discovery_cleavage-pack.md) into each side's rooted and inventory features plus a separate physical observation for each edge. Direction belongs to the caller. No graph descriptors enter an observation. Require side exchange equivariance, signed charge and int16 residual fidelity, no information from padding or scan ordinal, and agreement with FP32 fixture computations after the BF16 cast.

For the four residuals use direct product, loss, parent and calibrated product error, the latter subtracting the parent's error multiplied by product/parent mass. Express scales in 1e−5 Da ticks. Assume an illustrative quadrature of 1 mDa and 5 ppm. Propagate independent product and parent scales to the loss and calibrated errors. Report the robust signed error and continuous reliability for each. These are input coordinates, not measured error calibration. Electron parity uses atom counts and formal charge. The valence proxy for unsaturation does not model multivalent exceptions.

Predict no feature errors above one BF16 ULP on the measured role, and ≤.25 ms combined graph decode excluding packing at 128 owners. Verify a representative signed receiver sample without answer access, compare every channel separately, and measure both real dimensions by events. CPU fixtures via cpujob 1 CPU 2G .001 CPU-h and .5 GiB anonymous, minimum .0003 and .25 GiB for imports. GPU fixtures and GPU profile via gpuscope priority 2. Each 1–2 CPUs, 2–4G host and 3–5G VRAM. Predict 6 and 11 GPU-s including launch, .0015 and .003 CPU-h, 1.2 GiB anonymous and 1.7/2.8 GiB process RSS, minimum .0005 CPU-h and .4 GiB startup plus ~2s digest and upload per [38769](2026-12-12_discovery_cleavage-pack.md). The B128 batch writes ~36 MB of BF16 values alone, a bandwidth floor of .020 ms at 1.79 TB/s. No persistent data.
