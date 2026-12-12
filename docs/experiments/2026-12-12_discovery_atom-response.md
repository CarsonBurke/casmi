---
date: 2026-12-12
line: discovery
arm: atom-response
status: completed
result: "41779/82/84 expanded 136,622 train pair .71939. Exposed W1 −.00259 [−.00676,+.00049] history −.00093 prospective −.00027"
topics: forward-model, generation, training-recipe, instrument-shift
code: scripts/discovery/atom_response.py
scratch: data/tmp/discovery_atom_response_20261212/
---

## 2026-12-12: atom-response (discovery)

[41724/35](2026-12-12_discovery_reaction-supply.md) training-only B4 activation likelihood improves especially for homolog-rich long chains. [41753](2026-12-12_discovery_reaction-supply.md) quantitative signals among measured N-bearing isomers go beyond activation. [41356](2026-12-12_discovery_atom-supply.md) full supplementary roles using the commercial-like and natural-product measurements, weak W1 transfer. Fit [conditional amplitude assignment](2026-12-12_discovery_atom-amplitude.md) on the same 136,622 approved positives, regardless of catalogue rank. Keep fixed 24 passes with no validation. Predict training pair order ≥.71. Production diagnostic on exposed historical and prospective and W1 only, no promotion, evaluation or protected read. Predict .25 changes +.002 history, +.004 prospective, +.002 W1. Change includes more optimizer steps and acquisition heterogeneity. Supply precision cannot be inferred from agreement with the same retrieval models used to build offers.
Use 41331/35 checked combined physical tables and K1/K2 signed supplements with 41322/29 measurements. Append only offsets and tensors on device. Unit offset and schema fixture 3G 2 CPUs 32s .003 CPU-h 1 GiB RSS vs .55 imports. Actual 96 updates plus all active widths. Estimate 6G host 18 GiB device 2 CPUs 82s 31 GPU-s .010 CPU-h 3.8 GiB RSS vs 41356 7s load with 2.1 anon, extra K1/K2 stream and Triton width compilation.

### 2026-12-12 · 41768/75

Offset fixture passes. 98 steps 8.69s incl cold L128, 15.51s elapsed, 16.79 CPU-s 3.25 GiB RSS 1.93 anon 7.49 device. Shared L24/32 8.50/8.80ms vs 3.75/4.01ms alone on 41766, 352/156 of 534 batches. Full 12,816 steps expect 62 GPU-s .018 CPU-h 3.4 GiB RSS vs 51s training 7s setup and 2 anon. 6G host 10 GiB device 2 CPUs 149s allowing identical contention. Exposed issuance via atom_response_read 5G host 7 GiB device 2 CPUs 52s ~14 GPU-s .005 CPU-h 2.8 GiB RSS vs 41755 6 CPU-s 1.94 anon, score three only. Grade 4G 2 CPUs 47s .004 CPU-h 2.4 GiB RSS vs 41757 8.78 CPU-s 1.05 anon.

### 2026-12-12 · Issued measurements

Pass 24 training 8,570,213 comparisons NLL .48334. No validation. Only the three preregistered deployment diagnostics.

**response** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history -0.000927 [-0.003453, +0.001862] 3/2
- prospective -0.000271 [-0.003378, +0.002731] 6/6
- w1 -0.002595 [-0.006756, +0.000490] 3/1

fit 60.88 CPU-s 3.31 GiB RSS 1.94 anon 7.49 device reserved.
issue 4.62 CPU-s 2.67 GiB RSS 1.95 anon 1.81 device reserved.
grade 9.14 CPU-s 2.57 GiB RSS 1.08 anon.

