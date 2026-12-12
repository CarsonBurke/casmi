---
idea: native-positive-ion-support
title: Learn the evidence in every measured positive peak
status: open
since: 2026-12-12
pitch: Give the structural likelihood every positive native peak and learn what each ion explains under its carrier, instrument, co-acquisition and noise context.
topics: architecture, training-recipe
---

# Learn the evidence in every measured positive peak

## Claim

Even the weakest measured ions can be the only evidence separating isomers. Preserve the complete measurement history, including peaks above the recorded precursor, correct isotope envelopes, nearby competing peaks and the instrument's low-intensity tail. Condition a common structural likelihood on instrument, carrier, collision energy and the other acquisitions. Distinguish native ions, contaminant fragments, isotope satellites and failed assignments with a learned mixture. Let reproducibility and consistent mass conservation carry more weight than raw height alone. Preserve all peaks through sparse exact-mass indexing of allowed paths, with a continuous background identity for those admitting no currently enumerated path. Train and serve with the same observational support. Learn censoring only where an instrument or archive actually discards signal.

## Attempts

### 2026-12-12: Isolate the input bottleneck

[Raw measurement loss](../experiments/2026-12-12_discovery_raw-measurement-loss.md) holds owner, carrier, precursor and energy fixed and measures which positive peaks, retained tokens and pooled features actually change between stored and original input.

Failure locus: pending

### 2026-12-12: Measured archival displacement

[39756](../experiments/2026-12-12_discovery_raw-measurement-loss.md) recovered 18.55 million dropped ions on approved deployment-only training observations. Only 68 of 47,646 affected owners lost a quarter of their retained tokens, and two of those had no measured ion outside the +2.2 geometry. Oxygen-rich and missing-energy acquisitions are disproportionately affected.

Failure locus: inputs. An upstream change alone cannot make the current high-intensity selector observe weak ion paths. A new observation mechanism remains untested.
