---
idea: conditional-join
title: Require spectral evidence for which two fragments go together
status: open
since: 2026-12-12
pitch: Train an inverse on reciprocal, formula-preserving fragment substitutions so it has to recover which spectrum supports each molecular part under alternative attachments.
---

# Require spectral evidence for which two fragments go together

## Claim

A proposed structure is selected precisely because its parts already look convincing to the query. Teach the network what can still distinguish the correct assembly after this selection. Use two measured molecules AX and BY. Find compatible X and Y that contain the same elemental counts and charge, interchange them and construct AY and BX. Carry the actual structural fingerprints through both substitutions. Compare the two spectra across all four drawings. The same correction to molecular popularity or synthesizability cannot solve the reciprocal spectral assignment. Measure the consistency of the observed assignment under both backgrounds. Train the same energy used by discovery and ordering on the hardest such false joins. At full strength, choose the crossed rivals inside discovery, expose them to the current model and learn the probability that any legal assembly is correct, including no supported answer.

## Attempts

### 2026-12-12: Direct and interaction losses at fixed network size

[Reciprocal chemistry](../experiments/2026-12-12_discovery_counterjoin.md) and the [controlled fits](../experiments/2026-12-12_discovery_join-fit.md) distinguish ranking a false join below its true parent from learning an interaction which can only be resolved using the supplied spectrum.

Failure locus: pending

### 2026-12-12: The transfer surrogate can succeed while the two spectra still choose one product

[38420](../experiments/2026-12-12_discovery_join-grade.md) improved 169 assignments by ten while losing two independent double wins, six full-list double wins and .03434 RR for the two objectives together. [38424](../experiments/2026-12-12_discovery_join-decisions.md) reached fewer missing answers even though more of them finished first. A fixed query-independent preference cancels under transfer, so the transfer objective alone cannot learn whether that preference is too large for individual decisions. A memorized formula-conditioned preference can even earn assignment credit when parent formulas differ, as in 99.5% of the training pairs. [38408](../experiments/2026-12-12_discovery_join-transfer-audit.md) constructed this shortcut without determining that the trained networks used it. Full competition against the actual winners selected by discovery remains open.

Failure locus: objective
