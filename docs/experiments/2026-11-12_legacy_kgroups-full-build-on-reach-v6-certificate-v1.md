---
date: 2026-11-12
line: legacy
arm: kgroups-full-build-on-reach-v6-certificate-v1
status: legacy
result: kgroups trainer data build on reach v6/certificate-v1: 1,322,367 records, 20,000 list groups, all leak checks 0; 1,232 s wall, 0.32 CPU-h, 15.6 GiB peak, packing disk-bound
topics: data-sources, compute-infra
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10979 at b2b89c7b
---
### kgroups full build on reach v6 / certificate-v1 (2026-11-12, agent e2s-build; job 19920; `data/tmp/e2s_20261109/train_predictions.txt`)

Trainer data for the fragment-kinetics single trainer (`data/e2s/kgroups`, 36 GB packed + 1.6 GB spectra):
1,322,367 records, 262,318 members, 20,000 list groups of 34,480 eligible (none short). Leak checks (A3 keys,
held-out keys, blocked store rows, blocked skeletons on database and drawn rows, member identity) all 0; 3,858 of
2.44M database rows (0.16 %) dropped on blocked skeletons. 12,767 drawn truths sit on a blocked skeleton: training
members that are also evaluation candidates (not evaluation truths); blocked share among drawn truths .376 vs .373
among all listed members, so the drawn form carries no blocked-skeleton signal. Cost (casmi.usage scope): 1,232 s
wall (pred ~40 min), 0.32 CPU-h (pred 0.56-1.06), anon peak 15.6 GiB; packing was disk-bound (~118 GB random reads
of the 438 GB mol_cache), which the warm-sample profile missed.

