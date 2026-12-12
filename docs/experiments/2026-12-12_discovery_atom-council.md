---
date: 2026-12-12
line: discovery
arm: atom-council
status: completed
result: 41502 full 128-way .80959 internal, E180 retained .91047→.92727 [+.00798,+.02598], standalone .88763. All prospective +.01124, historical −.00003 and v13 W1 −.00443.
---

## 2026-12-12: atom-council (discovery)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

### 2026-12-12 · Full list and peak-relative attention

Search peak-graph-competition and relative peak competition found [40858](2026-12-12_discovery_peak-graph-competition.md) E180 .91197 given retained with a physical baseline, overfit after two passes, and [41183](2026-12-12_discovery_v13-scalar-audit.md) positive held-source forward readout. [41434](2026-12-12_discovery_atom-segment.md) .76528 internal but little contribution to v13. Can the ion assignment field over the entire list identify peaks where the strongest hypotheses disagree? Train on every valid slot of the 128, using all 61,952 FIT training owners and a full-resolution 4,008 validation. Keep labels out of the competitor construction and all neural inputs. No B4. Use the cross-fitted initial retrieval price only for a separate test if needed. Training includes count and attended partitions with single and paired cuts, recurrent feedback, an all-competitor and a leader-weighted field over ions, a bidirectional ion encoder, auxiliary forward decoding and global assignment. Compare frozen removal of learned competitive head, substitution of uniform for posterior context, and removal of relative cues. No access to protected data.

Target .80 internal and .940 retained E180 within formula at .25 with the existing physical system, ~.82 alone E180, +.012 raw prospective, +.004 historical, +.002 W1. Probe whether gain survives removal of relative cues. Estimate .012 prospective standalone cost without relative cues. Separate 40469 grade if support differs. Predict direct prospective .61. Compare to 41434 and 41445 and the combined 41470. Require stable performance on raw historical, including masked source, and nonnegative H1/NP500 direction for deployment. Code scripts/discovery/atom_council.py, src/casmi/inverse/atom_partition.py, scratch data/tmp/discovery_atom_council_20261212/.

GPU fixtures float and BF16 plus empty padding and permutation. Estimate 10 GPU-s .004 CPU-h 1.2 GiB RSS vs 3s load .5 GiB anon, 4G host 6 GiB device 2 CPUs 42s. Profile representative 8-owner × 128-slot updates, include all padded widths, full-slate validation. Estimate 19 GPU-s .006 CPU-h 3 GiB RSS vs 7s upload and 2 GiB anon, 4G 2 CPUs 18 GiB device 60s. Set final cost after profiling, best held NLL across prespecified checks, end on sustained deterioration. Initial 24 passes ≈190M graph exposures vs 11.9M sampled, expected 1.6k–2.1k GPU-s depending on padding. Stop if four consecutive validation checks after best show higher NLL, no protected feedback.

### 2026-12-12 · 41488, 41496 training decision

41488 passed float/BF16 partition and gradient checks, empty rows and permutation plus padding invariance. 41496 actual 96 microbatches 12 optimizer steps warm median 9.34/10.77/16.89/22.60/33.92ms at L24/32/48/64/96, 4647/2882/201/10/4 microbatches per epoch. Measured 14.96s, 15.62 CPU-s, 2.80 GiB RSS 2.02 anon, 10.38 reserved. All valid choices, no price input. K2 + recurrence, competitive differences vs uniform and tempered model-weighted alternatives. Auxiliary identity, global compatibility, eight-owner paired loss and fine ion reconstruction. Effective 64-owner update. Optimize 23,232 full updates if still improving. Validate NLL every pass. 77.6s/epoch plus validation ~2s → 1,930 GPU-s .54 CPU-h 3.0 GiB mapped RSS. Minimum ~440 dense GPU-s at peak tensor throughput, >1.3k s measured isolated encoders and physical attention at the same drawing volume, before full competition. Persistent graph pools, bucketing full offers by owner maximum and shared deposits avoid Python per-candidate work, device reads of the fused objective only once per epoch. 2 CPUs 4G host 14 GiB device 2,360s with ~18% concurrence, revise with observed contention. 2.02 GiB anonymous plus optimizer and mappings. Controls and training graph reviewed independently.

### 2026-12-12 · 41502 scoring protocol before any external issue

Observed 54s first epoch and ~51s steady without contention. Epoch one NLL 1.96457, five 1.20462. Nested atom_lab base defaults are provenance for shared files, not the executed sampler. Top-level binding fixes width 128, batch 8 and eight gradient accumulations. Full score each native list (W1 max 550), plus W1 top 15 in a separate replay. Use actual v13 score and lexical tie, never key correctness, for shortlist order. Compare leading-context order, native-context scores restricted to the same 15, and frozen controls. Perturb v13 logits at .25 among those positions only in addition to standalone prefix ordering. Preserve the remaining ranks exactly. Report spoil and recovery counts. 41475 exposed oracle and prior 41495/98 effects suggest +.001 on W1 with leading context, ~10 net displacements at rank one, no claim of public transfer. Prospective use matched 40569 control with actual 128 support, exact E180 subset both retained and all. Confidence simultaneous per readout. Scripts atom_council_issue, atom_council_grade. Literal H1 and NP500 separate.

Predict 28 GPU-s .009 CPU-h 2.9 GiB RSS vs ~4s setup, 1.6 GiB anon and ~8s of dense forward operations. Allocate 4G host 9 GiB device 2 CPUs 68s, measured 41456 and larger native grouping. Three independent grades 4G 2 CPUs 46s each .006 CPU-h each and 2.5 GiB RSS vs .95 anon and label checks. CPU fixtures together 3G host 2 CPUs 30s .003 CPU-h ~1 GiB RSS vs .5 import. No held labels in any issuer.

### 2026-12-12 · 41502/57/59/62/63

Best NLL .91290 epoch 16, stopped after 20. 4,008 internal .80959 vs .77634 Exchange. Fit 164d0fc16253524af8eeaa90fb4bf0152b9215ec96d6695b90e88859361c9ef3. 1,294.88 GPU-s 1,287.85 CPU-s 2.65 GiB RSS 2.05 anon 10.78 reserved. Issue 16.44 CPU-s 2.70 RSS 1.90 anon 2.31 reserved, grades .95/.91/.89 GB anon. Pinned read in data/tmp/discovery_atom_menu_20261212/council/prefix.json, 84c0529d82d4ef54f54e8937249808a5852847809e20d5cda90f643c563a9bf5.

| Panel | direct | .25 update | delta [95%] |
|---|---:|---:|---:|
| history |.35782|.57381|−.00003 [−.00991,+.00986]|
| prospective |.63244|.77412|+.01124 [+.00271,+.01976]|
| W1 |.11808|.77607|−.00443 [−.01241,+.00355]|
| 40569 E180 retained 649/700 |.88763|.92727|+.01679 [+.00798,+.02598]|

E180 unconditional .82296, .85971 added vs .84414 control. Conditioning on each peak's relative explanation across structures matters in this fit. Erasing those differences costs .11166 [.09261,.13071] standalone on prospective. Replacing posterior rivals with uniform costs .00159 [−.00348,.00665]. Only .00339 and .00074 lost in the additions, both unresolved. W1 restricted 15 .30528 alone and .77419 added, six rescued and 13 lost firsts, delta −.00631 simultaneous [−.01500,+.00237]. [41558–61](2026-12-12_discovery_atom-literal-two.md) H1 and NP500 leading additions −.00828/−.00958. No deployment. The gain on the prior with 128 database candidates and no synthetic candidates does not establish transfer to v13.
