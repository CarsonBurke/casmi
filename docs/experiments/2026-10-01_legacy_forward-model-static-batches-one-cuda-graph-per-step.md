---
date: 2026-10-01
line: legacy
arm: forward-model-static-batches-one-cuda-graph-per-step
status: completed
result: forward static batches + one CUDA graph/step: 10.7M -> 22.2M pairs/s (17k -> 36k spectra/s), equivalence 1e-6 ll; quality effect not yet measured
topics: forward-model, speed
moved_from: ABLATIONS.md line 2406 at b2b89c7b
---
### Forward model: static batches, one CUDA graph per step (engineering, changes training dynamics)

Every batch is padded to one `BatchShape` and the whole train step is a single captured CUDA graph
(`casmi.forward.graph`). Equivalence to the old layout on real corpus batches (CPU float32, same
weights): spectrum log-likelihood to 1e-6, gradients to 2e-5 relative. Captured and eager steps agree
bitwise under deterministic kernels (test).

| | old (dynamic batches) | 400k pairs/step | 1.9M pairs/step (default) |
|---|---|---|---|
| pairs/s | 10.7M | 18.6M | 22.2M |
| spectra/s | 17k | 32k | 36k |
| peak reserved | 11.7 GiB | 3.4 GiB | 14.0 GiB |

Profiling drove the throughput: one-hot GEMMs replace atomics-bound embedding and chunk gathers;
cut_mlp's first layer runs per token and its second after the sum over cut bonds; the batch copy
overlaps the previous step. The loader manages 24 batches/s at 1.9M, about twice what the step needs.

Not yet measured for quality, so the recipe run above is not comparable:

* Batches carry about 5x the pairs, so an epoch is 303 steps (old: about 1.9k). Warmup, eval cadence and
  the EMA horizon are now in epochs, which keeps their old values. The learning rates are unchanged;
  a larger-batch lr (for example sqrt scaling) is an open ablation.
* The Muon/NorMuon step scale is now sqrt(max(1, out/in)), matching torch.optim.Muon and
  modded-nanogpt. NorMuon used in/out, which changes its per-layer step sizes (plain Muon is
  unaffected).

The v2 forward retrain (planned item 5) is the first run on this path. Judge it against the recipe
run's curve per epoch, not per step.

