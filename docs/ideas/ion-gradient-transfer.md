---
idea: ion-gradient-transfer
title: Share updates between ions that imply the same structural contrasts
status: open
since: 2026-12-12
pitch: Let each mass or acquisition context borrow a learning signal from all measured ions carrying the same transferable structural contrast.
topics: inverse, training-recipe
---

# Share updates between ions that imply the same structural contrasts

## Claim

Use independent molecule families to learn which fragments carry common information about structural substitutions. A network trained on those directions can apply an update triggered by an abundant feature to its rare structural relatives. Repeated composition with different molecular drawings isolates spectral variations that distinguish the structures. Complementary families guard against direct self-identification. A learned factor maps the shared response back into the spectral encoder, preserving an independent residual for genuinely new evidence. Where a linear mass basis suffices, fold the result into the single searchable model. For additional raw acquisition evidence, retain the structural directions as a compact learned path into the same encoder.

## Attempts

### 2026-12-12: First measure support and transfer of reduced-rank directions

[The tied estimation](../experiments/2026-12-12_discovery_trajectory-tied.md) uses the existing Structure embeddings and independent FIT owner families to decide which observations can support a transferable direction.

Failure locus: pending

### 2026-12-12: Isolating the transferred directions from the learned head

[38854/38863](../experiments/2026-12-12_discovery_trajectory-tied.md) found +.00649 recall at depth 25 for both channels, shrinking to +.00105 [−.00204,+.00415] at depth 128 and no resolved primary RR change. [38869](../experiments/2026-12-12_discovery_trajectory-tied.md) directly measured responses of raw ion moments before learning the comparison. The RMS of the preference common to two isomer observations exceeded the RMS of their difference by a factor of 4.46 on 169 acquisition matches. Removing subcell high-frequency terms changed assignments 109→103. The role of the 256-coordinate projection remains open.

Failure locus: inputs

### 2026-12-12: Contract full fingerprint differences before ion transfer

[38906](../experiments/2026-12-12_discovery_trajectory-tied.md) removed all sketch approximation from the 169 pairwise correct-direction margins. Pooled and raw assignment counts were numerically unchanged at 116 and 111 before positive per-spectrum saturation. Full coordinates cut much shared offset but yielded only 16 strict double wins for each channel. Directly optimizing responses to the tuple measurements remains a separate question.

Failure locus: training-signal
