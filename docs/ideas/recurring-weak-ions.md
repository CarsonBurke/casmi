---
idea: recurring-weak-ions
title: Retain repeatable weak product ions and separate their acquisition dependence
status: open
since: 2026-12-12
pitch: Preserve faint product ions and losses whose recurrence or dependence on the acquisition distinguishes nearby molecular structures.
---

# Retain repeatable weak product ions and separate their acquisition dependence

## Claim

A pooled intensity ranks weak but repeatable evidence behind one strong ion. Retain the evidence of individual scans, coalesce ions at physical resolution and infer how the appearance of a fragment changes across energies and adducts. Distinguish reproducible signals and real acquisition effects from random abundance variation. Give the structural energy model access to those distinctions at every comparison.

## Attempts

### 2026-12-12: Measured recurrence and conditional contrasts

[Signed projection](../experiments/2026-12-12_discovery_recurrence-spectra.md) retains the original signal and adds held-out scan support and signed condition contrasts.

Failure locus: pending. This sparse approximation tests structural retrieval under a bounded input representation.

### 2026-12-12: Direct physical audit

[38348](../experiments/2026-12-12_discovery_recurrence-spectra.md) verified 92.84% recovery for repeated coordinates previously missing after pooling, 54.88% for coordinates seen on at least one half and exact preservation of 48,222,498 original terms.

Failure locus: inputs. The 880-token row still drops 1,951 recurrent fine coordinates on FIT and the observed contrast is restricted to a nominal grid. Recovery by itself says nothing about the model's ability to resolve competing structures.

### 2026-12-12: Recovered terms in the same mass embedding

[38364 and 38366](../experiments/2026-12-12_discovery_recurrence-spectra.md) measured −.012970 [−.018995,−.006944] vs the original single Tower across 18,038 TRAIN owners with supplied formulas. Among owners receiving extra fine features, Δ−.016745 vs −.003180 on other owners. Close-pair double wins rose, but far competitors caused more rank losses.

Failure locus: inputs. This implementation prices repeated faint ions in the same coordinates as the original strong features, injecting .15 additional squared amplitude on average across recurrence and condition contrasts. A separate learned conditional contribution could protect the ordinary representation. The experiment does not isolate individual channels or settle the broader claim.

### 2026-12-12: Conditional support at existing physical events

[39833, 39839 and 39880](../experiments/2026-12-12_discovery_path-scan-context.md) attached full-scan context to the existing 96 observations without adding a fixed dose. Direct support from omitted witnesses reached 57.4% of retained FIT events and 25.3% of retained historical events. The projection and owner mapping were verified across 90,896 raw FIT carrier rows.

Failure locus: inputs. The conditional projection can localize additional witnesses around an existing event and report aggregate opportunity. An omitted-only pair may have no retained slot to carry its specific structural explanation. These checks did not fit a model or grade ranks.

### 2026-12-12: Deployment-only acquisition context

[40262 and 40339](../experiments/2026-12-12_discovery_path-context-deploy.md) recovered every one of 6,399,116 retained anonymous B4 measurements. Omitted peers support 54.48% of retained events. At least 71.50% of reciprocal matches at the broad calibration width have both endpoints omitted.

Failure locus: inputs. The projection preserves conditional support at fixed events and aggregate tail observations. Physical pairing at each entirely omitted event requires additional addresses. No extra acquired data beyond signed B4, training or scoring.
