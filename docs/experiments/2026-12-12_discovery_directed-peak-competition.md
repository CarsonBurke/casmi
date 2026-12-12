---
date: 2026-12-12
line: discovery
arm: directed-peak-competition
status: completed
result: "40977/41006/41009. Historical weighted .545285→.557866 Δ+.01258 simultaneous [.00329,.02187], prospective .757743→.759461 Δ+.00172 [−.00389,.00732]. E180 retained .907889→.907504. Count-matched chemistry erasure .55494/.76064."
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

### 2026-12-12 · Conditional residual preregistration

40946 passed three fixtures. 40931 staged 492,296,505 signed endpoint states in 48s, 30.9 CPU-s, 3.03 GiB RSS, 1.98 GiB anonymous, 18.39 GiB device. Reclaim on simultaneous writes, below predicted guard. Use [table](../../scripts/discovery/directed_peak_table.py), [training](../../scripts/discovery/directed_peak_fit.py) to read the tapes. Profile two 32-step slices on FIT plus per-slice internal checks. Estimate 20–34 GPU-s, .008 CPU-h, 3.4 GiB RSS, 16 GiB device. Floors 11.6GB tape hash (~7s), device copy, permutations and library imports, 1.7 GiB anonymous, 11.2 GiB device before activation terms at 64 owners. Guard 54s at 5G/20 GiB.

192×4 acquisition attention with explicit scan grouping, low mass harmonics, recurrence, complementary fragments and acquisition metadata. Two-depth contact embedding at each candidate × measured ion predicts a log-yield and local corrections for abundance, physical foreground and their interaction. Supervise dense yield jointly at the true candidate via half-weighted, opportunity-tempered log allocation over subprecursor peaks within each acquisition, added to conditional log probability of the true candidate against all same-formula decoys in its 128-slot menu. Separate 40858 family split, same deterministic optimization and stop rule. Pick minimum validation conditional NLL over at most 40 passes, stop after five stale if worse by >.01. No external labels. Predict improvement +.006 retained within E180 (target .925, baseline .907889), +.004 historical weighted raw, +.003 prospective raw. Require paired positive evidence on historical and prospective raw before promoting. Report untouched 40515/16 prices and fixed-weight lesion of directed chemistry keeping multiplicity and frozen marks, and removal of explicit abundance and allocation keeping marks and power-conditioned admission.

### 2026-12-12 · GPU profile and grade budgets

40969 [profile](../../data/tmp/discovery_directed_peak_competition_20261212/profile.json) matched every support bit on all 70,902 products rows. 1,805,536 parameters, 9.14s staging, 2.19s warm capture, then .17734s/32 steps, 3.35 GiB RSS and 12.55 GiB reserved. Estimate 5.36 training seconds per epoch plus .25s check at 968 full batches (no partial padding). Roughly 60 TFLOP and 2+ TB of activation traffic per full pass, ~1.3s bandwidth floor plus staging and validation. All 128 slots share the scan computation. At most 236s unshared and .06 CPU-h, 3.4 GiB RSS and 13 GiB device. Use 4G / 14 GiB and 349s to cover concurrent work. Reuse 40901 / 40905 costs for fixed two-panel [issuance](../../scripts/discovery/directed_peak_issue.py) and [grade](../../scripts/discovery/directed_peak_grade.py), respectively 12–17 GPU-s / .005 CPU-h / 3.2 GiB RSS / 2.8 GiB device (floor ~9s physical source checks and loading, 1.7 GiB RSS, 1.5 GiB device, 4G / 4 GiB 36s), then 25 CPU-s / 2.9 GiB RSS (floor 15s load, anchor and family intervals, 1.3 GiB anonymous, 4G 2 CPUs 48s). Full prices preserve partitions in FP64. Skip missing query or drawing support and retain every denominator. Exact ties in final grades only.

### 2026-12-12 · More local erasure before held issuance

Independent red team verified packed orientation and formula conservation. In [40248/49](2026-12-12_discovery_cooperative-cleavage-grade.md) coverage-matched gains were small. At fixed observed peak, formula and pair of K1/K2 count codes, average directed chemistry over eligible candidate assignments to erase only the within-cell contrasts. Keep marks, count, spectrum and allocation computation. Use this fourth arm as another contrast in the joint simultaneous bands. Predict a small loss (.002 raw RR), with at least half of shared occupied equal-count peak positions differing in assigned directed chemistry for truth vs the top scalar competitor. Report the latter separately on scalar errors. This remains a fixed-weight perturbation. Before grading add sparse contact alignment in CPU aggregate, estimated 1.5 extra CPU-s / .05 GiB tiles and .35 mapped vs .4 CPU-s hash and .02 GiB tiles floor. Add 1s GPU, .35 GiB device to issue and one single-file test with prior 40946 budget, 2G, 23s.

### 2026-12-12 · Better historical ordering, weak evidence for the directed part

40977 [receipt](../../data/tmp/discovery_directed_peak_competition_20261212/train.json) selected pass 11/16 of maximum 40. Train NLL .619→.590→.570 at passes 1,11,16 vs internal .598→.587→.601 while internal log yield gain climbed 1.327→1.889→1.903. Early stop fired as planned. 103.60s, 101.99 CPU-s, 3.31 GiB RSS, 1.48 GiB anonymous, 12.55 GiB device. The average board draw during overlapping job sets for 40930 / 40931 / 40969 / 40977 / 41006 was 62 / 77 / 107 / 341 / 146 W over 1 / 5 / 2 / 11 / 2 samples respectively. During steady training 402–421 W. 41002 passed four fixtures.

41006 [sealed output](../../data/tmp/discovery_directed_peak_competition_20261212/issue.json) no unmatched peak support on either panel, skip 0/26 for blank rows retaining priors. Independent log partition checks report max absolute drift 1.28e−13 across four changes. 7.49 CPU-s, 3.05 GiB RSS, 2.00 GiB anonymous, 1.05 GiB device. 41009 [grade](../../data/tmp/discovery_directed_peak_competition_20261212/grade.json), 19.45 CPU-s, 2.92 GiB RSS and 1.34 GiB anonymous.

| Population | Scalar | Directed | No explicit power | No sites | Matched |
|---|---:|---:|---:|---:|---:|
| Historical .85/.15, 845 | .545285 | .557866 | .556035 | .554060 | .554943 |
| Historical v13_C2_np, 381 | .577503 | .593501 | .592481 | .587972 | .589995 |
| Historical N-free O≥4, 251 | .408547 | .422090 | .421405 | .416078 | .419881 |
| Prospective 1,438 | .757743 | .759461 | .759943 | .761188 | .760644 |
| Enveda-180 700 | .844337 | .843979 | .845658 | .845580 | .844963 |
| Prospective NP examples, 38 | .753520 | .755713 | .748424 | .756610 | .769768 |
| Prospective N-free O≥4, 90 | .518757 | .538376 | .534187 | .541121 | .547704 |

Historical retained 519 within RR .764907→.783044, Δ+.01814 simultaneous [.00633,.02994]. Enveda-180 retained 651 within .907889→.907504 Δ−.00039 simultaneous [−.00823,.00746], NLL −.01169 [−.03382,.01043]. Historical raw weighted Δ+.01258 [.00329,.02187], prospective Δ+.00172 [−.00389,.00732]. No dual-panel promotion. Full minus matched +.00292 [−.00050,.00634] / −.00118 [−.00354,.00118]. These bands cover prespecified comparisons within each panel, ignoring adaptive use across prior studies.

Among scalar within-formula strict errors with a rival, shared occupied peaks with equal quantized K1 and K2 log multiplicities carry different messages at 3,273/3,614 historical and 6,617/6,783 prospective positions. This reaches 154/172 and 200/214 questions. Full vs matched shifts the truth minus highest same-formula rival log margin by −.01185 and +.01274 on average there, against +.00534 and −.00006 on strict successes. These differences cover changes to every cell, including positions shared with a third candidate. Message variation is abundant but little of the improvement can be attributed specifically to directional chemistry. Distinguish fixed-weight erasure from jointly learning with only counts and marked rates.
