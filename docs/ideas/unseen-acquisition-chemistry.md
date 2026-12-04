---
idea: unseen-acquisition-chemistry
title: Acquisition x NP chemistry is unseen in training
status: open
since: 2026-11-23
pitch: every training timsTOF spectrum is e180, so the board's acquisition-by-NP-chemistry cell is out of distribution for every learned reader
topics: instrument-shift, np-chemistry, e180
---

# Acquisition x NP chemistry is unseen in training

## Claim

Every timsTOF spectrum in training is e180, and e180's chemistry is not the hidden set's natural products. So the
board's cell, the host's acquisition on NP chemistry, is unseen by every learned reader at once: their tokenisation,
their noise model and their intensity calibration are all learned on another cell. That would explain why engines
transfer at 0.2-0.3x from dev to the board, whatever their architecture. A reader made invariant to the acquisition
(or trained to see this cell, by augmentation or by pretraining on the host's unlabelled spectra) would close that
gap for all of them together.

Split from `famous-truth-selection-prior` (assumption 3 of the 2026-11-23 record). The token-free inverse (S1-P)
was the line addressing it then.

## Attempts

### 2026-12-03: Paired timsTOF vs non-timsTOF molecule falsifier across allowed open corpora

Audited all `2,579,713` high-resolution Zero-NIST spectra (`413,901` distinct `key`/`ik14`) in
`data/library_open_v2` (cross-checked against raw `competition/train.parquet` and
`enveda180_zenodo`). Distinct paired molecules having both `timsTOF` and non-`timsTOF`
(Orbitrap/QTOF/ITFT) spectra total `2,528` (`2,510` same-polarity, `2,490` same-adduct) including
all `250/250` `enveda-np-examples`, and **`2,278`** strictly training-safe excluding
`enveda-np-examples` (`2,261` same-polarity, `2,243` same-adduct: `2,043` pos / `1,006` neg,
`2,274` Orbitrap / `7` QTOF; raw `train.parquet` `2,288`, `zenodo` `2,299`). While `2,278 >= 2,000`
passes the raw count gate for Orbitrap->timsTOF style transfer, `99.56%` (`2,268/2,278`) of
training-safe pairs are non-NP `enveda-180` molecules (`10` DB-NP in `COCONUT|LOTUS`, `0` at
`>= 500 Da`, `7` QTOF), proving that any acquisition-cell transport model trained on these pairs
must be strictly chemistry-blind (peak/intensity/CE-level transport) to avoid re-encoding the
`e180` chemistry shortcut.

Failure locus: inputs

[Acquisition-cell falsifier & modular NP](../experiments/2026-12-03_c3_modular-np-assembler.md)
