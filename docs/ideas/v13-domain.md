---
idea: v13-domain
title: Separate acquisition evidence from population preference before guided generation
status: open
since: 2026-12-12
pitch: Generate from competing chemical priors on one spectrum before any learned shortlist can discard a family.
---

# Separate acquisition evidence from population preference before guided generation

## Claim

Acquisition conditioning can absorb a chemistry prior because some instruments only appear with certain structure families. Reissue the initial inverse evidence under competing populations while keeping the measured spectrum and physical catalogue constant. Use the alternative ranking to expand chemically distinct parents before guided edits and formula writing, so downstream physics can decide between intact alternatives and the absence of one population cannot erase the right answer at the nomination step.

## Attempts

### 2026-12-12: Paired token intervention before guided references

[41929/41932, 41948](../experiments/2026-12-12_discovery_v13-domain.md) held spectrum, chemical pool and training-library exclusions fixed for 337 exposed owners. The primary inverse's joint RR improved +.147 C1 / +.178 C2 / +.091 masked on NP. The QTOF effect on inverse compatibility has a .941–.957 within-owner centered correlation with the earlier common chemistry axis on intersecting finalists. On masked E180, no initial candidate actually has the right answer. [41955/41956](../experiments/2026-12-12_discovery_v13-domain.md) restored all 154 missing-owner guided reach outcomes, 36 E180 and 12 NP recoveries. Score changes must be priced through actual seed selection before making a recommendation.

Failure locus: comparison. Standalone first-stage evidence cannot price changes to support on an initially unreachable owner.

### 2026-12-12: Held-fold edits and independent axis

[41970–41982](../experiments/2026-12-12_discovery_v13-domain.md) restored every native pre-guided OOF prediction. QTOF changed 205/337 five-reference sets, adding no top-500 truths. Among the 154 initially missing masked owners the 7,398 changed edit seeds added no owner and lost three E180 recoveries. The halfway control added none. [41987](../experiments/2026-12-12_discovery_v13-domain-axis.md) restores the molecular component for every offered W1 leader including inserted drawings, without reassigning spectra. Both precisions correlate above .99999 with 7,429 previous measurements.

Failure locus: inputs. Changing seed priorities inside this edit set does not extend observed coverage here. The projection can be tested separately as information about candidate source or shared assay chemistry. Its numerical validation carries no ranking claim.
