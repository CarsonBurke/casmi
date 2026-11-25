---
date: 2026-11-24
line: spec2fp
arm: resident-fit-pack
status: completed
topics: inverse, training-recipe, shortcut-leakage
code: scripts/spec2fp/pack.py
result: 703,036 scans from 247,622 guarded owners and 4,085 same-formula contrastive lists after removing 2,350 additional excluded negative slots (218 CPU-s, 2.64 GiB anon).
---

## 2026-11-24: resident-fit-pack (spec2fp)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

## 2026-11-24 · Resident input pack

`casmi.records find 'resident tensors'` found no existing Spec2FP resident pack. The [guarded input audit](2026-11-24_spec2fp_guarded-inputs.md) supplies physical acquisition rows and the [reader protocol](2026-11-24_spec2fp_formula-residual-reader.md) specifies the fingerprint families. Select up to three scans per eligible owner and stratum with a fixed physical row hash. Retain the strongest 64 peaks and the archived first ranked product annotation. Share truth fingerprint rows between strata. Bind training-only same-formula candidate lists from the signed analog-ctx pack, and recheck both outer metric keys and synthetic-negative exclusions. Forecast about 550k–700k measured scans, 240k–248k fit owners, and 3.8k–4.1k contrastive lists.

**Compute forecast.** Allocate four CPU workers, 6 GiB memory and zero VRAM. The irreducible stores are about 1 GiB of compact scan tensors and .38 GiB of targets, plus roughly 300k radius-1 and MACCS rows absent from caches. Predict 0.10–0.26 CPU-h, against an analytic floor of 0.08 CPU-h for RDKit cache misses and the physical mmap gather. Expected anon peak is 1.4–2.8 GiB including cache workers, with about .4 GiB irreducible live targets, or lower if cache population finishes in partitions. Bound the attempt at 360 s. Forecast binding errors if the population tensors or candidate rosters changed after signing.

## 2026-11-24 · First attempt and correction

CPU job 25040 stopped in the negative-roster audit before deriving targets or peaks. The donor lists enforce the outer metric-key embargo. The Spec2FP audit additionally checks signed synthetic-variant keys. Remove those extension negatives and internal-selection identities before packing the contrastive targets, and record the removed count. Truth formula, canonical key and signed outer exclusion remain fail-closed. The retry uses the original CPU and memory forecast.

The first retry (25041) addressed acquisition owners as an array. Read the signed spectrum metadata's physical `mol_id` column instead. This leaves the forecast unchanged.

## 2026-11-24 · Measured pack

CPU job 25043 succeeded with 218 CPU-s, 82 s wall, 2.64 GiB peak anon and 2.70 GiB peak resident. File cache raised the cgroup peak to 5.70 GiB. The 1.4 GiB pack stages 703,036 scans from all 247,622 eligible owners. Public NP, other public, and Enveda-180 have 16,311, 61,521 and 171,977 owner-stratum rows, respectively. The 4,085 viable contrastive lists retain 55,975 distinct negative drawings after removing 2,350 extra synthetic and internal-selection slots. The resident-fit/pack.json receipt binds the physical peak array versions, negative-list receipt and every written file. The initial extra-cache pass covered about 300k drawings.
