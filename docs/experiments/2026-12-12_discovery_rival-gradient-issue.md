---
date: 2026-12-12
line: discovery
arm: rival-gradient-issue
status: completed
result: "40563 issued 176,342,868 finite scores from two independent gradient estimators on 18,038 exposed TRAIN owners. Both native verification tiles exact. Single 29.219s sweep of 20,785,817 representatives."
topics: inverse, eval-protocol, training-recipe
code: scripts/discovery/rival_gradient_issue.py, tests/test_discovery_rival_gradient_issue.py
scratch: data/tmp/discovery_rival_gradient_20261212/issue/
---

## 2026-12-12 · Independent projection of two gradient estimators

Searches for 39870, 39872, 39846, centered gradient and rival-identity-invariance found the previous [pressure](2026-12-12_discovery_crossfit-mass-pressure.md), [ranking](2026-12-12_discovery_crossfit-mass-grade.md) and [signed inference](2026-12-12_discovery_crossfit-mass-issue.md) experiments. [Rival identity invariance](../ideas/rival-identity-invariance.md) now changes the extra gradient while keeping the same Structure architecture and 39727 proposal. Evaluate the two [new fits](2026-12-12_discovery_rival-gradient.md), centered and query, on precisely the same physical axes as 39846. Compare signed schedules, roles, both complementary parents, parameters, decoder, bit prior and checkpoint identity. No reference prices or receiver answers opened for issuance. The [independent judge](2026-12-12_discovery_rival-gradient-grade.md) consumes the new prices.

Predict 2 × 88,171,434 finite scores on the exposed 18,038 TRAIN owners and all 106,004 scans. One common stream over 20,785,817 physical representatives should require 2,540 tiles and 234,695,464 rectangular products per network. Only normalized fixed bits are shared. Each native model must reproduce its optimized prices exactly on verification tiles. Expect 705,371,472 output bytes plus a small receipt. No network reads the other model or any ancestral predictions.

### Cost

CPU fixtures and metadata preflight through cpujob, 1 CPU 3 GiB 24s per invocation. Forecast 2–6 CPU-s each, .9 GiB RSS, .5 GiB anonymous vs 1.5s and .43 GiB for imports. Priority 2 mlq and gpuscope once approved. Profile the restored models over three 262,144-row windows, one CPU, 3 GiB host, 7 GiB VRAM and 23s limit. Forecast 8–12 GPU-s, .003 CPU-h, 2.1 GiB RSS, 1.1 GiB anonymous and 5.2 GiB reserved. Full issue forecast 43–49 GPU-s, .014 CPU-h, 2.1 GiB RSS, 1.2 GiB anonymous, 5.2 GiB reserved with limit updated after profile. Measured floors from [38414](2026-12-12_discovery_join-issue.md) and 39846 suggest 29–34 GPU-s for the full loop alone. Minimum resident CUDA data approximately .80 GB parameters, 1.48 GB query codes and .71 GB prices plus tile buffers. Host uses the signed mapped checkpoint and a 64 MiB double buffer.

### 2026-12-12 · Fixtures

40430 passed all ten issuer and grader fixtures in 2.80 pytest seconds at .48 GB peak sampled anonymous. Issuer fixtures change the physical schedule, bit prior, signed ancestor, shape, order and payload. Verify the contract and shapes again with the trainer, then verify the complete family exclusion graph, model states including inherited priors, full artifact digests and score binding on CPU before taking the GPU. Use one 3 GiB and 24s cpujob per check as forecast. The signed checkpoint adds ~1.6 GB streaming input for the two models and two parents, still within the 6 CPU-s prediction.

### 2026-12-12 · Provisional trainer preflight

40461 passed all 11 final fixtures in 2.07 pytest seconds at .51 GB peak sampled anonymous, including exact peer policy and correction checks. 40463 bound the two parents and the expected 2 × 88,171,434 receiver layout to provisional training source `d975d4575c789c03f235e696d3ae8b548f7f793cef68822128d6a33669aee52a`. Process 2.263 CPU-s, .904 GiB RSS, .462 GiB sampled anonymous. The checkpoint check will verify the final training source independently.

### 2026-12-12 · Trained artifact and profile

40548 authenticated [40527](2026-12-12_discovery_rival-gradient.md) receipt `272c791077f36026b4231157b3ca14efadea618df62de75e230eaba5f86822fe` and 797,215,709 bytes of trained weights. Both prior hashes, tensor metadata, schedules and ancestry matched 39805, with the intended role and new training source from 40489. Process 3.854 CPU-s, .876 GiB RSS, .435 GiB sampled anonymous.

40550 passed all six native score comparisons in .444/.419/.486s windows including .069/.071/.082s reads. Process 7.410 CPU-s, 1.870 GiB RSS, 1.157 GiB sampled anonymous, 2.850 GiB peak with page cache and 88 MemoryHigh events. CUDA 4.037 GiB allocated and 5.211 GiB reserved. One overlapping gpulog sample with 40547 averaged 128 W. Forecast .450s × 2,540/32 = 35.7s in the full sweep, 45 GPU-s including authentication and publication, .013 CPU-h, 1.9 GiB RSS and 1.2 GiB anonymous. Preserve 3 GiB host, 7 GiB device, one CPU and priority 2, with 95s limit for [measured contention](2026-12-12_discovery_trajectory.md).

### 2026-12-12 · Full issue

40563 signed [scores.json](../../data/tmp/discovery_rival_gradient_20261212/issue/scores.json) `e6c91dd8cb0bf98c005721dd49b48e658e24046ae9521763561badd3a1cb02b1` (4,209 bytes). The 705,371,472-byte scores.f32 digest is `b6b755c940bbede3de43b3a86a357b7f5f5991393ce689ae946f4f04b9832541`. Both native first-tile comparisons matched exactly. All 176,342,868 retained prices were finite. Both models used the same 18,038 exposed TRAIN owners, 106,004 scans, 20,785,817 physical representatives and 2,540 tiles as forecast. Each made 234,695,464 rectangular products. The [separate grade](2026-12-12_discovery_rival-gradient-grade.md) joined the answers.

One sweep took 29.219s including 5.289s reads, 711,384 representatives and 6,035,242 retained scores per second. Total wall 43.769s after 133.748s admission wait. Process 32.877 CPU-s, 1.959 GiB RSS, 1.203 GiB sampled anonymous, 2.527 GiB peak including page cache and zero MemoryHigh or MemoryMax events. Peak CUDA 4.036 GiB allocated and 5.211 GiB reserved. The four gpulog samples averaged 425 W and 81% utilization with one overlap with 40579. The original full-loop estimate of 29–34s held. The slower restoring profile had forecast 35.7s.
