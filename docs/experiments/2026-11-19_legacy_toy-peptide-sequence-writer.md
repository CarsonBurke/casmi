---
date: 2026-11-19
line: legacy
arm: toy-peptide-sequence-writer
status: completed
result: peptide writer: 29/38 first overall vs 17/38 spectrum-blind prior, all 38 in top 25; longer-peptide transfer top-1 .471 but .95 and .75 gates fail; no verified naturally missing truths
topics: toy, generation
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11619 at b2b89c7b
---
### toy-peptide-sequence-writer (2026-11-19, completed)

With only formula and measured protonated spectra, construct all 2–4-residue standard linear alpha-peptides and fit sequence order from b/y/a product ions, neutral losses, immonium ions, joint evidence and residue context. Evaluate emitted SMILES by the competition key. Freeze whole-formula and ≥.90 Morgan components. The primary 83/38 train/test split returned 17/18 top-1 on two-orientation formulas and 29/38 first overall, against 17/38 for the spectrum-blind prior. Six of nine errors differed only by Leu/Ile. All 38 appeared in 25 under either trained arm. Of 347,955 full-DB rivals, only 1,066 had measured spectra; separate-reference contests covered 17 truths. The primary popularity-standardized writer scored .729 top-1 with effective n=7.28.

Two primary emissions also recovered measured corpus keys missed by the strict amide-drawing labels. Matching heavy-atom residue structure and verifying the resulting full metric keys increased the census from 193 to 233 (40/41 additional proposals verified). Every one has a same-formula DB identity. In the separate dimer-only fit, all 34 eligible longer peptide truths were held out, with no shared formula or ≥.90 training neighbour. The writer emitted 13/28 tripeptides and 3/6 tetrapeptides first. For all 34, trained/generic-ion/spectrum-blind/uniform top-1 was .471/.551/.088/.148. The trained writer reached all in 25; granting the unordered composition raised its top-1 to .706. With 8/16/33/67 training keys longer-chain top-1 was .471/.324/.529/.471. On the 24 two-order dimers 22 were first. The .95 narrow and .75 widening gates failed. Spectrum-guided residue ordering transfers, but the observed grammar has zero verified naturally missing truths, including zero overlap with the clean K1 panel. Data in `data/tmp/toys_20261119/astra/{peptide,peptide_transfer}/`. [Round-two report](data/tmp/toys_20261119/astra/REPORT2.md) · [Predictions](data/tmp/toys_20261119/astra/NOTES.md) · [Independent reference comparisons](data/tmp/toys_20261119/astra/PEPTIDE_READ.md)

