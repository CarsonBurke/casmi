---
idea: cluster-contrast
title: Train molecular connectivity on the probability of the correct isomer given a spectrum
status: open
since: 2026-12-12
pitch: Train the full cyclic fragment generator through molecule choice and the reliability of competing ion explanations.
---

# Train molecular connectivity on the probability of the correct isomer given a spectrum

## Claim

Build the detector into the actual identification decision. Learn the charge locations, hydrogen motion, bond transmissions and correlated ion reliability that distinguish isomers on identical scans. An ion with equally high likelihood across every molecule carries no structural information. Isolate the informative contrast against the empirical rival mixture. Bound the influence of instrument artefacts and repeated ion families and prevent discriminative shortcuts by continuing to require absolute probability on true molecules. Backpropagate the full choice error to individual bond probabilities through exact cycles.

## Attempts
