---
date: 2026-11-21
line: omni-full
arm: own-structure-withholding-without-keying-the-whole
status: completed
result: composition and skeleton filters cut own-structure keying from about 14,600 to about 415 CPU-s (368k structures pass composition, 19,982 skeleton) on bench v3 dev; rebuild reproduces anb_mk.parquet with 0 differing rows
topics: speed, metric-key
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 27445 at b2b89c7b
---
### 2026-11-21 · omni-full: own-structure withholding without keying the whole pool · serving cost

For kaggle (22535/22540): serving would canonicalise the tautomers of every stage-1 row, about 6M rows for 400 queries on 4 CPUs.
- **Key cost.** Uncached `metric_key` costs about 12 ms a structure. Keying all 1.25M unique shortlist structures is about 14,600 CPU-s.
- **Filter.** A row can share a metric key with one of its query's analogs only if both have the same heavy-atom skeleton (`casmi.chem.heavy_skeleton`).
  - The skeleton is the heavy-atom graph with H, bond orders, charges, isotopes and stereo dropped and metal bonds cut. Tautomerism, protonation and the standard InChI's metal disconnection leave it unchanged.
  - Kaggle's same-formula filter would miss protonation: a carboxylate shares its acid's key with one H fewer.
- **Cost.** `analog_features` now keys only rows that pass a heavy-atom composition filter (55 µs a structure) and then the skeleton filter (265 µs) (`casmi.analogs.own_keys`).
  - On bench v3 dev's shortlist, 368k unique structures pass composition and 19,982 pass skeleton. Keying falls from about 14,600 to about 415 CPU-s.
  - A `key` column given by the caller is used instead (d1242f5).
- **Parity.** Rebuilding the metric-key analog table with the filter reproduces `anb_mk.parquet` exactly: 0 differing rows on every feature (`anb_ownkeys.py`; 432 CPU-s, 6.1 GiB scope peak).
  - Training and serving therefore need no refit for it: S2o-nbL-mk's table is what the filtered code computes.

