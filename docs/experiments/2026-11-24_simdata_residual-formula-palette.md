---
date: 2026-11-24
line: simdata
arm: residual-formula-palette
status: completed
result: "Guard v2 fit-only formula palette (512 products and 128 losses) recovers 30.7% of strictly assigned residual sqrt-intensity on 533 NP validation scans, below the 40% prediction."
topics: forward-model, np-chemistry, likelihood-q, training-recipe
---

## 2026-11-24: residual-formula-palette (simdata)

The broad formula lattice showed little chance-corrected extra support on NP misses, and same-formula rivals share its precursor lattice. Test whether a small, fit-only bank of recurring neutral products and neutral losses captures the strictly mass-supported residual signal. A later graph-conditioned emission head can use the same bank in ranking and query-free simulation. A gain in this diagnostic certifies coverage on the internal split. Discrimination still requires the graph-conditioned test against a cuts-only and formula-only control. [Prior NP lattice result](2026-11-22_omni-scale_np-far-scaffold-misses-and-where-omni-s-np-ranking-comes-from.md)

**Prediction before the CPU read.** The 512 neutral products and 128 losses will recover at least 40% of the intensity of strictly assigned residual peaks in annotated NP selection scans. Each vocabulary entry must occur in three distinct fit owners. Expect a much smaller fraction of total observed intensity, given the prior strict coverage estimate.

**Method.** Use only admitted compact-fit NP scans and the existing WPack2 annotations, joined by physical corpus scan and owner. Require a unique precursor-compatible singly charged peak annotation within max(3 ppm, .001 Da) of the measured m/z and no mass-supported K3 proton or carrier item at that tolerance. Count residual structures per formula and use summed intensity to break ties. H1, W1, clean z and np500 keys are embargoed by the compact fit's signed joint guard. Development coverage uses existing internal selection scans under the same rules, allowing only fit-discovered entries.

**CPU budget.** Predict 0.06 CPU-h and zero GPU-s. Minimum about 0.025 CPU-h for one compact formula-array sort and necessary interval queries on unique annotated peaks, with the difference from branch overhead and first compilation. Expect 1.2 GiB peak anon, minimum 0.4 GiB for the projected metadata, sorted records and per-scan results. Use two CPU threads and a 3 GiB cap.

### 2026-11-24 · carrier correction before retry

Job `24793` stopped at 0.61 GiB anon before reading annotation arrays. The vocabulary carries masses and charges, and the carrier hydrogen count must be derived from the existing `adduct_carrier` contract as in the native batch packer. Retry the same hypothesis and compute budget with that correction.

### 2026-11-24 · initial read and v2 registration

`24794` built the bank from 159,376 strictly assigned residual peaks across 57,742 fit scans with WPack2 annotations of the 59,958 NP scans. On the internal selection subset with cached annotations (531 of 1,162 NP scans), the bank covers 414 of 1,529 such peaks and 30.4% of their summed sqrt-intensity weights. The 40% prediction fails. This fraction describes the already-annotatable residual subset. The broader NP ranking results cannot be inferred from it. CPU 9.73 s, anon peak 0.92 GiB, inclusive peak 2.85 GiB. [Read manifest](../../data/tmp/simdata_20261124/palette-v1/manifest.json)

Do not use the v1 bank for any model. The [v2 guard](2026-11-24_simdata_guarded-populations.md) removes physical acquisition copies discovered on review. Rebuild on v2 compact rows with identical formula limits. Predict residual weight recovery stays in 25–35% under the unchanged read, with 0.004 CPU-h, about 0.9 GiB peak anon, and minima of ~0.002 CPU-h and 0.4 GiB. Run two threads, 3 GiB cap, zero GPU.

`24800` bound 57,716 fit scans and 159,604 residual peaks. It covered 436 of 1,561 residual peaks on 533 annotated internal selection scans, or 30.7% of their total sqrt-intensity weight. The v2 prediction holds and the original 40% prediction still fails. CPU 4.37 s, anon peak 0.85 GiB, inclusive 2.85 GiB. Retain the palette as a controlled channel with bounded support. [V2 palette and receipt](../../data/tmp/simdata_20261124/palette-v2/)
