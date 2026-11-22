---
date: 2026-11-21
line: ranker
arm: make-fast-pass-on-the-harness-profile-and-exact-wins
status: legacy
result: unknown
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 29250 at b2b89c7b
---
### 2026-11-21 · ranker: make-fast pass on the harness · profile and exact wins (lead, 2b7c37e5)

Profile of one fold of `inc` as `fit` runs it (1 booster thread), on a host at load 110-127/24.
Script and output: `prof/profile_fit.py`, `prof/profile_cpu.json`.

| phase | wall s | CPU s |
|---|---|---|
| slice raw rows (mmap page-in) | 50.9 | 8.4 |
| construct and bin | 9.3 | 7.6 |
| booster creation | 0.4 | 0.3 |
| 600 rounds (p50 .39 s/round) | 255 | 186 |
| ladder prediction | 21 | 5.7 |
| per_query, one spec | 25 | 3.9 |
| curve, 8 rungs | 42 | 21 |

- Boosting is about 80% of a fit. A 600-round fit is about 300 s wall and 990 CPU-s; 1,500-2,000 rounds take
  980-1,060 s and about 4,170 CPU-s. Every rung is already read from one model.
- Exact, max |Δ| 0.0: the refit against the stored `inc` OOF; a binary-saved Dataset reloaded with weights set
  afterwards; a Dataset constructed with wrong weights, then corrected with set_weight (50 rounds each).

Changes, both exact:
1. **Binned-Dataset cache** (`binned`, `BINNED`). Each fold's constructed Dataset is saved as binary.
   - The key: the source's prep record, the training and copy rows, the feature view, and every parameter outside
     `TRAIN_ONLY`. The seed is in the key, because it drives the binning's row sample.
   - Arms that differ only in weights, wscale, λ, leaves, bagging, rounds or objective load it and set their
     weights.
   - Predicted 1.2× on 600-round fits, about 1.07× at 1,500.
   - Check: `_parity50a` builds, `_parity50b` loads, both against `inc`@50.
   - Result: both OOFs equal `inc`@50, max |Δ| 0. Datasets took 112 s to build and 3 s to load.
   - Per fit: 142 s wall / 132 CPU-s built, against 36 s / 74 CPU-s loaded. That is 106 s and 58 CPU-s saved on
     every fit that reuses a set: seeds, weights, λ, rounds, objective, constraints.
3. **The boost is at the learner's CPU floor** (lead 1afc4da5, speed as a standing duty). A native py-spy profile of
   120 rounds on one fold (`prof/boost_only.py`, cached inc fold 0, 1 thread) splits a round as:
   - histogram construction 61%, almost all DenseBin col-wise gathers;
   - lambdarank gradients 24%, of which 6 points are the per-query stable sort;
   - split finding and partition about 15%.
   One round costs .26 CPU-s for about 700k bagged rows × 147 sampled features, close to the gather-bound histogram
   floor. Measured levers (`prof/layout_ab.py`, `prof/quant_ab.py`, 150 rounds each):
   - row-wise histograms are bit-exact but no faster: .2656 against .264 CPU-s/round. A first run showed 6%; that
     was host-load noise, and the repeat removed it.
   - quantized gradients (`use_quantized_grad`) are .243 row-wise and .255 col-wise, at most 8%, and change the
     model.
   Nothing exact is left on the CPU learner. The remaining order-of-magnitude lever is the GPU learner, which needs a
   reference refit in the same device. The OpenCL probe first failed: mlq's environment has no user bus for
   `systemd-run --user`. It was resubmitted as mlq 22683 with XDG_RUNTIME_DIR set.
2. **Read cache** (`read_base`). The bench, shortlist index, flags and query table load once per process.
   - Verified: a stored read reproduces exactly (208 values, max diff 0). A second read takes 8.7 s against 62 s.

GPU:
- The wheel lacks the CUDA learner. The OpenCL learner probe is mlq 22666.
- A CUDA build is priced for the lead's decision.

