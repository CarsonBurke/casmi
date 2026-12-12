---
date: 2026-12-12
line: discovery
arm: atom-council
status: running
result: unknown
---

## 2026-12-12: atom-council (discovery)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

### 2026-12-12 · Full list and peak-relative attention

Search peak-graph-competition and relative peak competition found [40858](2026-12-12_discovery_peak-graph-competition.md) E180 .91197 given retained with a physical baseline, overfit after two passes, and [41183](2026-12-12_discovery_v13-scalar-audit.md) positive held-source forward readout. [41434](2026-12-12_discovery_atom-segment.md) .76528 internal but little contribution to v13. Can the ion assignment field over the entire list identify peaks where the strongest hypotheses disagree? Train on every valid slot of the 128, using all 61,952 FIT training owners and a full-resolution 4,008 validation. Keep labels out of the competitor construction and all neural inputs. No B4. Use the cross-fitted initial retrieval price only for a separate test if needed. Training includes count and attended partitions with single and paired cuts, recurrent feedback, an all-competitor and a leader-weighted field over ions, a bidirectional ion encoder, auxiliary forward decoding and global assignment. Compare frozen removal of learned competitive head, substitution of uniform for posterior context, and removal of relative cues. No access to protected data.

Target .80 internal and .940 retained E180 within formula at .25 with the existing physical system, ~.82 alone E180, +.012 raw prospective, +.004 historical, +.002 W1. Probe whether gain survives removal of relative cues. Estimate .012 prospective standalone cost without relative cues. Separate 40469 grade if support differs. Predict direct prospective .61. Compare to 41434 and 41445 and the combined 41470. Require stable performance on raw historical, including masked source, and nonnegative H1/NP500 direction for deployment. Code scripts/discovery/atom_council.py, src/casmi/inverse/atom_partition.py, scratch data/tmp/discovery_atom_council_20261212/.

GPU fixtures float and BF16 plus empty padding and permutation. Estimate 10 GPU-s .004 CPU-h 1.2 GiB RSS vs 3s load .5 GiB anon, 4G host 6 GiB device 2 CPUs 42s. Profile representative 8-owner × 128-slot updates, include all padded widths, full-slate validation. Estimate 19 GPU-s .006 CPU-h 3 GiB RSS vs 7s upload and 2 GiB anon, 4G 2 CPUs 18 GiB device 60s. Set final cost after profiling, best held NLL across prespecified checks, end on sustained deterioration. Initial 24 passes ≈190M graph exposures vs 11.9M sampled, expected 1.6k–2.1k GPU-s depending on padding. Stop if four consecutive validation checks after best show higher NLL, no protected feedback.

### 2026-12-12 · 41488, 41496 training decision

41488 passed float/BF16 partition and gradient checks, empty rows and permutation plus padding invariance. 41496 actual 96 microbatches 12 optimizer steps warm median 9.34/10.77/16.89/22.60/33.92ms at L24/32/48/64/96, 4647/2882/201/10/4 microbatches per epoch. Measured 14.96s, 15.62 CPU-s, 2.80 GiB RSS 2.02 anon, 10.38 reserved. All valid choices, no price input. K2 + recurrence, competitive differences vs uniform and tempered model-weighted alternatives. Auxiliary identity, global compatibility, eight-owner paired loss and fine ion reconstruction. Effective 64-owner update. Optimize 23,232 full updates if still improving. Validate NLL every pass. 77.6s/epoch plus validation ~2s → 1,930 GPU-s .54 CPU-h 3.0 GiB mapped RSS. Minimum ~440 dense GPU-s at peak tensor throughput, >1.3k s measured isolated encoders and physical attention at the same drawing volume, before full competition. Persistent graph pools, bucketing full offers by owner maximum and shared deposits avoid Python per-candidate work, device reads of the fused objective only once per epoch. 2 CPUs 4G host 14 GiB device 2,360s with ~18% concurrence, revise with observed contention. 2.02 GiB anonymous plus optimizer and mappings. Controls and training graph reviewed independently.
