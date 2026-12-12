---
date: 2026-12-12
line: discovery
arm: directed-peak-competition
status: running
result: unknown
topics: inverse, neural-ranker, architecture, e180, eval-protocol, forward-model
code: scripts/discovery/directed_peak_inputs.py, src/casmi/inverse/directed_peak.py
scratch: data/tmp/discovery_directed_peak_competition_20261212/
---

## 2026-12-12 · Does chemistry at the actual measured boundary generalize better?

Records search for directional site, assignment-linked, peak attention and conditional product power found [40422–24](2026-12-12_discovery_conditional-product-power.md), [40755–40802](2026-12-12_discovery_trajectory-contrast.md), [40847/46](2026-12-12_discovery_charge-flux.md) and [40858](2026-12-12_discovery_peak-graph-competition.md). Pooled root energies in 40858 are decoupled from the specific peak and permit rapid memorization. By pass 7 training NLL .198 compared with 1.120 residual validation. [40470/71/72](2026-12-12_discovery_conditional-product-power.md) found substantial allocation information but only .004 log evidence difference between same-support common-product rivals. I found no study joining 40469's directional site state, repeated acquisitions and explicit competitive pressure to predict distinguishing marks between same-formula hypotheses. Follow [validation](../validation.md).

[New attempt](../ideas/peak-graph-competition.md) on identical 39785 FIT supports, 40783 anchor and untouched 40515/16 products. Attach a directional environment to each measured assignment, distinguishing primary and two-boundary paths. Learn conditional likelihood corrections using contrasts at fixed formula. Remove the graph-only readout, mask unavailable rows, preserve the total odds of each formula and report the same primary, diagnostics and panel conventions as 40858. Dense physical supervision should respond to the local chemical change responsible for different yields. The physical reader has seen FIT outcomes, so no interpretation of the internal curve as clean development.

First count foreground-positive pairs directly on signed 40820, 40815 log signals without any labels to size a sparse cache. Predict 120–260 million distinct peaks×drawings. Floor one sequential 1.8 GB read + hash, .00045 CPU-h and .04 GiB working tiles. Expect .0014 CPU-h and .12 GiB private / 1.96 GiB mapped RSS, two CPU 3G cap 22s, no GPU.

### 2026-12-12 · Sparse geometry design

40904 counted 445,822,513 foreground-positive owner × candidate × measured peak triples on FIT, 4,382,967 historical and 7,698,540 prospective. 2.77 CPU-s, .36 GiB anonymous, 2.32 GiB RSS with mmap. More support than forecast. For each depth retain the 16-dimensional six-hop directed 40469 graph messages. For each endpoint use (2 × retained − leaving) / 3. Quantize the bounded states to signed 8-bit before summing so assignment pooling is deterministic. Average over all admissible directed endpoints, separately per measured peak and K1/K2. Preserve each route count as round(16 log(1+n)). No measured intensity weights or physical response enter this representation, although the membership and upstream top-96 admission depend on the observations. Stream one signed order, code table and sparse message tape, around 10 GB on FIT, under 300 MB on both held combined. The current rate model [product-site](2026-12-12_discovery_product-site-attention.md) learns latent whole-fragment distributions. This intervention uses frozen directional states for a new conditional objective.

CPU arithmetic fixture one file .0018 CPU-h and .7 GiB RSS vs imports .001 and .5. GPU FIT estimated 32–55s, .013 CPU-h, 3.3 GiB RSS and 20 GiB device vs ~13s staging, ~2s inference, ~6s hashing and 10 GB of sequential writes, 2 GiB anonymous and 16GiB device floor. 5G host 24 GiB device, 79s. Both held roles projected 12–21s, .005 CPU-h, 3.2 GiB RSS vs 40901 ~10 CPU-s and 3.12, 2.7 vs 1.6 GiB device. 5G host, 4GiB device, 38s guard. Require no overflow, finite states, complete physical restoration and fixed menu and observed scan witnesses. Check count agreement on read.

### 2026-12-12 · Acquisition and contact invariants

40928 direct opposite orientation, K1/K2 mean, exchange and empty support checked. 40930 [held states](../../data/tmp/discovery_directed_peak_competition_20261212/held.json) 4,976,047 historical, 8,501,812 prospective entries, 11.02 CPU-s, 2.91 GiB RSS and 2.20 GiB device. Run expanded tests same resource guard, verifying no amplitude reaches the forward forecast, exact formula partition, changed observed power and permutation response. Categorical deficits, marked physical rates and measured-location selection remain potentially correlated with power even after explicit feature erasure.
