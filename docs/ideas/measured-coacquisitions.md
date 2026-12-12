---
idea: measured-coacquisitions
title: Train on additional measured spectra from each eligible owner
status: open
since: 2026-12-11
pitch: Teach retrieval and joint scoring to use complementary measured ion species, energies and polarities by replaying independent acquisitions of the same training structure under a common library mask.
---

# Train on additional measured spectra from each eligible owner

## Claim

Use every eligible training structure as a source of real experiments on the same molecule. Jointly fit its adducts, polarities and energy response to identify which ions and neutral losses remain informative as acquisition conditions change. Explicitly account for the dependence of a stepped-energy record on its constituent energies. Rebuild proposals from these observations so both proposal generation and ranking can learn where additional acquisitions change the answer. Hold owners and global reference availability fixed when varying the measurements. That isolates the information carried by each acquisition from a direct match through its re-deposited spectrum.

## Attempts

### 2026-12-11: Measured fold-1 extension with global masks

Failure locus: inputs

[The paired construction](../experiments/2026-12-11_v33_augment-acquisitions.md) added 3,951 measured acquisitions on 6,689 training-eligible owners, keeping the same catalogue and reference exclusions across arms. Packed multi-precursor coverage reached 27.00% and multi-scan coverage 80.39%. With one bag per owner, even the unfiltered library plus all matching extension scans cannot supply the historical 86.25% multi-scan rate. Matching one margin does not imply that instruments, polarity, collision energies or acquisition quality match. Full-slate training has yet to test whether these additions improve the use of complementary evidence.
