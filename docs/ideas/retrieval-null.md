---
idea: retrieval-null
title: Remove structure preference learned from the nomination policy
status: open
since: 2026-12-12
pitch: Marginalize a reader over permitted unrelated spectra to isolate evidence unique to each acquisition and calibrate it at the actual nominated positions.
---

# Remove structure preference learned from the nomination policy

## Claim

A model taught against catalogue decoys can learn to recognize the proposal distribution itself. If generated alternatives are drawn from a different process, an apparent joint score can radically prefer or suppress a structure independently of the observation. Evaluate the model at all clean background observations for each molecule. A ratio to that background law measures how specifically the query supports it. Separate its explicit fingerprint path and learned structure path, so a decoy preference in one path cannot poison the other. Condition the final comparison on how the released proposals were selected, using the measured top-slot competition. At the ceiling this recovers the score of the measurement even when the source or acquisition policy changes.

## Attempts

### 2026-12-12: Full 40921 background

[Duplex null](../experiments/2026-12-12_discovery_retrieval-null.md) uses the entire isolated FIT support.

Failure locus: pending

### 2026-12-12: Matched early training

[Trajectory pricing](../experiments/2026-12-12_discovery_retrieval-early.md) tests whether late training adds measurable chemistry signal or a transferable training-policy preference.

Failure locus: pending

### 2026-12-12: 41278–80 FIT reference and nomination calibration

[Full FIT mean](../experiments/2026-12-12_discovery_retrieval-null.md) removal moved native RR by −.00047/−.00159/−.00282 W1/H1/NP500. Log mean exp removal −.03499/−.02131/−.01855. Family-held top-25 W1 calibration +.00040 using score, rank, explicit and learned comparisons. Adding background changed it by −.00125.

Failure locus: inputs. A global spectrum reference contains family abundance, chemical analogues and background frequency. These corrections did not separate proposal preference from real chemistry.

### 2026-12-12: 41284 matched training dynamics

[Pass six versus pass 24](../experiments/2026-12-12_discovery_retrieval-early.md) had a positive listed-only conditional estimate on all panels and a negative all-candidate estimate. All six family intervals include zero. Late versus earlier scores did not systematically improve the v13 top-25 calibration.

Failure locus: comparison. A listed-only conditional change is insufficient to show useful transfers on actual nominated positions.

### 2026-12-12: Same-formula source overlap

[41296–98 attribution](../experiments/2026-12-12_discovery_retrieval-blockage.md) assigned .405/.433/.462 Duplex RR loss to same formula and opposite source on W1/H1/NP500. Restricting to competitors matching both truth source and formula still left a deficit of .428/.340/.472 versus v13.

Failure locus: comparison. Source discrimination explains some of the difference. The largest remaining headroom within matched competition requires evidence beyond a scalar prior on proposal origin.
