---
idea: acquisition-overlap
title: Transport model comparisons through measured acquisition overlap
status: open
since: 2026-12-11
pitch: Measure where acquisition overlap can carry solver gains across instruments and libraries while keeping every weight blind to outcomes.
---

# Transport model comparisons through measured acquisition overlap

## Claim

Reconstruct a common observation space from unlabelled scan bags at inference and in the development archive. Use overlap in acquisition protocol, mass, polarity and scan content to transport paired solver improvements, including uncertainty in regions absent from the source. When only aggregate acquisition information is available, constrain comparisons by those margins and preserve the range of rankings consistent with the unobserved joint distribution. Validate this rule across whole libraries and unseen architectures before using it for model choice.

## Attempts

### 2026-12-11: Official acquisitions and host-margin transport

The [acquisition replay](../experiments/2026-12-11_board_acquisition-shift.md) found 44 of 196 NP owners outside the support of the other timsTOF library on common acquisition cells. Ratio weighting improves NP→E180 local regret slightly but worsens the reverse direction. Matching the official 400 training-copy questions improves covariate balance while worsening absolute held-family error. Matching the reported full-set margins on supported cells leaves every historical pair direction unidentified without a bound on cell density. A 10× cap identifies seven local directions, including one wrong direction for v28 vs v30. The archive's synthetic masking rate depends strongly on instrument. Restoring class shares in a second step violates an acquisition constraint. A stronger test should vary masking independently of physical acquisitions, retain every authentic scan, and measure coverage for catalogue-poor queries in additional independent timsTOF libraries.

Failure locus: comparison
