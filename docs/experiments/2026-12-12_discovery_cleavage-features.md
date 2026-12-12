---
date: 2026-12-12
line: discovery
arm: cleavage-features
status: completed
result: "38823 signed TRAIN receiver B128 median 20.67 μs decoding. 1,014 parity owners, 1.22M cuts, 1.65M events. All side channels exact, three observation fields differ ≤1 BF16 ULP. Four tests passed."
topics: inverse, architecture, speed
code: src/casmi/inverse/cleavage_features.py
---

## 2026-12-12 · Retain directional chemistry and measurement uncertainty

Record searches for ion-bridge and attachment-rank found [38647](2026-12-12_discovery_ion-bridge.md) with 34,365 positions sharing covered-peak support and [36669](2026-12-11_discovery_attachment-rank.md) near equality among tied supports. Decode [packed incidence](2026-12-12_discovery_cleavage-pack.md) into each side's rooted and inventory features plus a separate physical observation for each edge. Direction belongs to the caller. No graph descriptors enter an observation. Require side exchange equivariance, signed charge and int16 residual fidelity, no information from padding or scan ordinal, and agreement with FP32 fixture computations after the BF16 cast.

For the four residuals use direct product, loss, parent and calibrated product error, the latter subtracting the parent's error multiplied by product/parent mass. Express scales in 1e−5 Da ticks. Assume an illustrative quadrature of 1 mDa and 5 ppm. Propagate independent product and parent scales to the loss and calibrated errors. Report the robust signed error and continuous reliability for each. These are input coordinates, not measured error calibration. Electron parity uses atom counts and formal charge. The valence proxy for unsaturation does not model multivalent exceptions.

Predict no feature errors above one BF16 ULP on the measured role, and ≤.25 ms combined graph decode excluding packing at 128 owners. Verify a representative signed receiver sample without answer access, compare every channel separately, and measure both real dimensions by events. CPU fixtures via cpujob 1 CPU 2G .001 CPU-h and .5 GiB anonymous, minimum .0003 and .25 GiB for imports. GPU fixtures and GPU profile via gpuscope priority 2. Each 1–2 CPUs, 2–4G host and 3–5G VRAM. Predict 6 and 11 GPU-s including launch, .0015 and .003 CPU-h, 1.2 GiB anonymous and 1.7/2.8 GiB process RSS, minimum .0005 CPU-h and .4 GiB startup plus ~2s digest and upload per [38769](2026-12-12_discovery_cleavage-pack.md). The B128 batch writes ~36 MB of BF16 values alone, a bandwidth floor of .020 ms at 1.79 TB/s. No persistent data.

### 2026-12-12 · Encoding and fixture checks

[38802 and 38803](../../tests/test_inverse_cleavage_features.py) passed three CPU and one CUDA case. The checks exchange a charged u/v inventory including signed complements, verify a 100/400 Da common fractional shift maps to zero calibrated error and compare signed 16-bit residual extrema. They perturb scan number, directional index and cut content separately from observation features and replay a captured graph as the padding changes.

[Decoder](../../src/casmi/inverse/cleavage_features.py) SHA-256 18ecf72408a346249763910e1751c181cc56bbd7a4d1aa6a4da5e89255162e10. The named columns specify all 32 inputs on each side and all 32 on each event. Signed product and loss errors are in 10 μDa ticks. A mass m has variance proxy v = 10,000 + .25m² in these units. Direct and parent use their own v, loss uses the sum and calibrated product uses v_product + (product / parent)² v_parent. Each error e produces the signed e / sqrt(v + e²) and reliability v / (v + e²), without a cutoff. The second is a nonlinear basis of the first. Both are correlated across the same event because the two raw errors use the same measured mass. Their use by a learned scorer does not certify independent calibration.

The side includes elemental counts, formal charges, aromaticity, open-valence information and the decoded endpoint on the 48-site axis. Odd electron parity means an odd neutral atomic-number total minus formal charge. This indicator cannot distinguish open-shell states of equal parity. Heavy halogens, alkali and other uncommon atoms are compressed into grouped counts. Adduct assignment uses the [fixed ion vocabulary](../../scripts/discovery/rel_ions_encode.py) with six broad chemical indicators plus polarity. Rare adducts may share a representation. Acquisition energy is summarized by count, mean and range. No direct observation encodes the hit ordering or candidate identity.

### 2026-12-12 · Receiver measurements

[38823](../../scripts/discovery/cleavage_features_profile.py) profile e6d9b3b88522, bridge 6114e91f, sites b6dc1df3. The same 141 batches as [38769](2026-12-12_discovery_cleavage-pack.md) covered the signed 18,038 owners. Eight selected batches including both extremes contained 1,014 unique owners, 1,220,704 cuts and 1,651,008 hits for parity. All 32 side and 29 of 32 mark channels agreed exactly with the FP32 Torch implementation after casting. Direct reliability, calibrated error and calibrated reliability each differed by at most one BF16 unit in the last place. Maximum absolute deviations were .00006104, .00195313 and .00024414. All padded values zero and all outputs finite.

Side decoding took 10.21 μs median, marks 10.50 μs. Combined median 20.67 μs and p95 20.93 μs excluding packing. This corresponds to 36,208,704 output bytes per batch at 1.75 TB/s effective output throughput. Reused graph buffers and recent pack writes can stay in cache, so this is a local replay rate. The job used 4.40 CPU-s, .997 GiB sampled anonymous, 3.18 GiB peak process RSS with active mapped releases and 1.30 GiB peak CUDA allocations. These checks address physical representation and cost. They do not measure ranking gain.
