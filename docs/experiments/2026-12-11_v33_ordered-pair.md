---
date: 2026-12-11
line: v33
arm: ordered-pair
status: completed
result: 36696 on 35964 EMA. Ordered compact made direct and hybrid exact on 2 and 1 exposed dev bags, but raw relative error on the latter remained .149714. Matched replay made all three exact. Same selection and AUROC .5 each.
topics: forward-model, training-recipe, eval-protocol, checkpoints-ema
---

## 2026-12-11: ordered-pair (v33)

### 2026-12-11 · Registration

[36525](2026-12-11_v33_matched-k-grad-numerics.md) found a raw pre-substitution relative error of .149714 on 35964's epoch-5 EMA with compact K32/128. The matched path restored zero by changing both shape and sum order. [36618](2026-12-11_v33_grad-order.md) and [36679](2026-12-11_v33_ordered-grid.md) isolated the numerical contribution of sum order on initialized training bags. A records search found no trained ordered compact vs ordered matched pair. Measure the remaining effect of the replay shape with both paths using the same reduction policy. This is a diagnostic on the same previously exposed inputs. It scores no rankings, performs no optimizer step and has no test or confirmation input.

Follow 36525 exactly for checkpoint digest, split and owner exclusions, input checks, epoch 5 and seed 2112. Reuse the first two registered development bags for direct score comparisons, the first of these for hybrid vs independent serving. Require the same selected-mask hash for both arms and check it against 36525. Compare compact K32 selected scoring with and without the full serving geometry. In both arms K128 no-grad discovery, physical kernels and ordered reductions are enabled. Canonical replay uses the updated compact grid writeback after computing the original serving shape. A PyTorch backward is outside the scope of this probe.

Predict ordered compact meets the direct ≤1e−4 and exact post-substitution criteria but exceeds .05 pre-substitution relative error, primarily in fragment posteriors. Predict matched has zero error on all three measures. Expect leakage probe AUROCs ≤.52. If both pass, the compact geometry is viable on this one diagnostic. If ordered compact fails while matched passes, preserve matched replay for comparisons requiring serving geometry. Report all existing gates and retain the rejection of 35964 on independent swap and rival-bias failures. The panel's held-out questions remain sealed.

One separate lead submission from the repository root using `scripts/v33/submit_35964_numerics.sh --ordered --submit` or the same script in `.worktrees/v33-ordered-grid/` before merge. Use `--ordered --print` to check the registered hashes and print the command. The script pins 6c3e61c52dad3bda3ac6b90e6e6b35e173bc04fe and writes [paired numerical fields](../../data/tmp/v33_ordered_numerics_20261211/k_grad_numerics.json) separately from 36525. That run used 28.18s wall, 26.30 CPU-s, 2.73 GiB peak resident, 2.63 GiB anonymous and 4.2 GiB VRAM. Floor ~2 GPU-s and .003 CPU-h for the physical scores and disjointness checks, ~2 GiB host and ~2.5 GiB allocated. Expect 19–48 GPU-s allocated, .005–.012 CPU-h, 2.7–3.6 GiB host and 4–6 GiB device including runtime. Declare 5G host, 8G device and two CPUs at priority 2 for 74s including compilation variance.

### 2026-12-11 · Geometry still matters on the trained checkpoint

36696 at 6c3e61c52 completed, mlq attempt 30633, [JSON](../../data/tmp/v33_ordered_numerics_20261211/k_grad_numerics.json) SHA256 0ce2e536…dc63740. Epoch 5, probe seed 2112, manifest digest 6a15a883…a2a368. Both masks matched 36525 exactly (92c7c493…338079). All predictions held.

| K32/128 BF16 probe | Direct max, 2 bags | Raw max absolute, 1 bag | Raw max relative | Hybrid max, 1 bag | Leak probe AUROC | Gates |
|---|---:|---:|---:|---:|---:|---|
| 36525 native compact | 9.54e−7 | .0971384 | .149714 | 1.91e−6 | .5 | Failed |
| 36696 ordered compact | 0 | .0971384 | .149714 | 0 | .5 | Failed |
| 36696 ordered matched | 0 | 0 | 0 | 0 | .5 | Passed |

The two ordered probes were exact on all 11 direct fields and all six post-substitution hybrid fields. Ordered compact exceeded the .05 raw relative limit on fragment posterior (.149714, .0715656 absolute) and peak explained (.0520201, .0137141 absolute). Attribution had the largest absolute change (.0971384, .0268433 relative). Matched gave zero in all ten raw fields. The historical native row is a cross-revision reference. The last two rows hold sum policy and code fixed. The raw discrepancy tracks how the selected molecules were packed and replayed. This comparison does not identify an individual shape-sensitive kernel.

Use ordered compact for repeatability diagnostics with a fixed layout. Preserve matched replay for exact parity here. This test has no gradient, training or ranking read. It leaves 35964 rejected on independent validation criteria.

Wall 22.15s, 19.17 CPU-s, 2.58 GiB peak resident, 2.47 GiB anonymous, 4.75 GiB with page cache. 7783 MemoryHigh events and no max events or kills. Ordered compact and matched each peaked at 1.67 GiB allocated and 2.90 GiB reserved. Lower than predicted, with first-case compilation and shared allocator affecting standalone readings. Ordered compact ran first at 10.51s and matched second at 1.02s. Shared device with 36695, so these timings cannot estimate a speed ratio or isolate power.
