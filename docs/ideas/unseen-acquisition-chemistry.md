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
