---
idea: ion-acquisition
title: Read co-occurring ionic products and their energy dependence within each visible acquisition
status: open
since: 2026-12-12
pitch: Resolve isomers through joint product formation, recurrence and disappearance within an energy series.
topics: inverse, architecture, neural-ranker
---

# Read co-occurring ionic products and their energy dependence within each visible acquisition

## Claim

A molecule has one bond graph through all acquisitions, and the energy supplied to the same graph varies. Predict the joint product and loss observations conditional on this energy and the charge carrier. Use the physical scan boundary to tell multiple pathways occurring together from a mixture of exclusive paths across conditions. Where many candidate graphs explain a strong cleavage, distinguish their secondary fragmentation by how weak products and their neutral complements emerge or vanish as energy changes.

Observe each scan once even when a high-abundance ion gets several quadrature points. Preserve local intensity and exposure, match ionic masses across like polarities, permit complementary losses to recur across either polarity and expose which compatible experiments lacked a matching observation. Use physical coordinates at their measured precision. Condition all summaries on the actual retained observations so erasing weak evidence can test its contribution without leaving a trace in the strong-only features. Learn which co-occurrences imply a common precursor fragment and which are successive reactions from paired acquisitions and contrasting isomers.

## Attempts

### 2026-12-12: Visible-only quadrature and acquisition marks

[41918/19](../experiments/2026-12-12_discovery_ion-acquisition.md) preserve strict addresses and observed fields, add local scan identity and 16 physical features, and independently recompute them for any retained subset. CPU oracle and interpreted fused kernel agree, including hidden energy and omitted duplicates.

Failure locus: inputs. This adapter sees only observations drawn in each finite quadrature view. Absence within the sampled support cannot establish physical disappearance. Joint conditional ranking remains a separate question for the trained reader.
