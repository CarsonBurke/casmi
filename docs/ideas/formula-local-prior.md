---
idea: formula-local-prior
title: Formula-local occurrence odds from independent structure registries
status: open
since: 2026-11-28
pitch: Estimate isomer occurrence from independent registry evidence and family-specific background rates.
---

# Formula-local occurrence odds from independent structure registries

## Claim

Estimate the odds that each isomer occurs in the sampled material by accounting for its formula, the admission propensity of each registry and the independence of its primary sources. Model occurrence in and outside every registry on a common scale. The catalogue can supply strong evidence without forcing undiscovered structures to have zero probability.

## Attempts

### 2026-11-28: Fixed registry odds

Failure locus: inputs. Formula percentile re-scales a monotone cue without changing its standalone isomer order. The six overlapping registry flags improve the historical W1 score by .01294 and NP500 native by .01622. The same rule hurts H1 by .02938 and the capped registry-aware W1 archive by .00530. Counts alone do not distinguish multiple deposits of one report from independent occurrence. Raw membership is priced by panel selection. The source-lineage hypothesis remains open. [Replay](../experiments/2026-11-28_ideate-prior_registry-transfer.md)

### 2026-11-28: Independent publication identifiers within matched sources

Failure locus: data. Distinct DOI reporting after exact source and popularity matching loses .00247 on W1 C1/C2 and .01812 on native NP500, with sparse H1 coverage. The W1 oracle +.00548 remains +.00680 after dropping the popularity bins. Independent specimens and condition-specific prevalence need observations beyond this matched citation footprint. [Lineage assay](../experiments/2026-11-28_ideate-prior_occurrence-lineage.md)

### 2026-11-28: Discount reports mentioning several formula peers

Failure locus: inputs. Assigning one unit of occurrence to a DOI and spreading it across all its formula peers yields W1 −.00042, H1 zero and native NP500 −.00686. Index breadth only weakly proxies specimen observation. W1's +.01278 oracle requires perfect choices and the simple score changes seven W1 truth ranks. [Report-width experiment](../experiments/2026-11-28_ideate-prior_report-width.md)

### 2026-11-28: Global formula census and alternate-drawing annotations

Failure locus: objective. Full-formula occupancy does not identify the probability of NP selection. Equal class mass improves legacy W1 C1/C2 +.00748, and reverses on H1 and NP500. A within-formula density ratio based on a nomination-conditioned shelf hurts all panels. [Census](../experiments/2026-11-28_ideate-prior_formula-census.md)

Failure locus: inputs. OR across representations adds +.00046 W1 and increases few truth offsets. The targeted W1 registry rescue bound is +.00142–.00192 at zero true-absence transfer. [Metric-key aggregation](../experiments/2026-11-28_ideate-prior_key-union.md)

### 2026-11-28: Test what survives final issuance and what frozen trees do under clipping

Failure locus: data. Six-registry promotion of exact issued keys gives NP500 +.00794 and H1 −.04773. H1 local popularity gives +.02267 after issuance, while its stronger raw-count clipping replay gives +.01212 on the native top five and W1 −.00237. These separate controls expose opposing prior effects across standards and the mixed development set. [Issued order](../experiments/2026-11-28_ideate-prior_issued-transfer.md) · [Frozen clipping](../experiments/2026-11-28_ideate-prior_fixed-counterfactual-cap.md)

### 2026-11-28: Moderate popularity and separate named-standard cues

Failure locus: data. The H1 issued slope rises sharply at low catalogue counts, then a simple plateau suffices. A falling tail costs NP500 .04674 versus the plateau, and the plateau does not reproduce H1 on either Enveda-180 view. Frozen-tree zeroing of synonyms costs H1 .11872; paper counts have a different direction, since zeroing papers gives +.03063 on H1 and −.00618 W1. Sample selection remains unresolved. [Popularity shape](../experiments/2026-11-28_ideate-prior_moderate-popularity.md) · [Exact channel contrasts](../experiments/2026-11-28_ideate-prior_count-channels.md) · [Acquisition matching](../experiments/2026-11-28_ideate-prior_selection-transfer.md)

### 2026-11-28: Directly favor public naming over publication prominence

Failure locus: inputs. The exact issued H1 synonym cue beats papers by .02389. Subtracting papers leaves W1 +.00115 and NP500 +.00017, both imprecise. Public naming is useful on some standards, and adding this computed ratio to the incumbent is effectively flat in mixed held cohorts. [Naming replay](../experiments/2026-11-28_ideate-prior_naming-vs-reporting.md)
