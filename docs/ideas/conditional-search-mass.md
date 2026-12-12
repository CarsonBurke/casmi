---
idea: conditional-search-mass
title: Separate search exposure from correctness in a single inverse
status: open
since: 2026-12-12
pitch: Factor one spectrum-conditioned distribution into exclusive source mass, search success and a conditional distribution over candidates at that source.
---

# Separate search exposure from correctness in a single inverse

## Claim

An inverse should be able to search billions of partial structures with its own compatibility energy, retain only the best complete drawings and still rank honestly against an unselected catalogue. Search biases the energy of every survivor. Give every route a conserved share of posterior probability. Condition that share on chemistry, measurement, reach and overlap. Allocate the share among the distinct identities the route offers and an explicit unobserved outcome. Learn the whole likelihood using independent search decisions including misses and their true exposure. A common energy shift from more intensive search then conveys no information about which route is correct. Distinctions within each source and a genuine change of confidence can both move a structure into its correct place.

## Attempts

### 2026-12-12: Frozen relative logits with conserved source mass

[38331](../experiments/2026-12-12_discovery_unified-conditional.md) normalized the supply from each source separately on 1,470 TRAIN queries with a given inventory, using a single network for search and valuation. It protected all indexed firsts at both fixed prevalences. At 15% missing this recovered .30629 RR@25 vs pooling, ending .00164 above the catalogue alone with a simultaneous interval spanning zero.

Failure locus: objective. A constant prior allocates equal mass to a source on each query with any proposals. It protected the DB but failed to win a single missing first. The posterior still needs to learn when an actual generated answer is likely despite search exposure.

### 2026-12-12: Decision-relevant learning signal

[38337](../experiments/2026-12-12_discovery_unified-conditional.md) measured the consequences of keeping each conditional order. Oracle source selection adds .0034 TRAIN RR@25, .0206 under illustrative .15 absence. The generated list had 37 winning heads on absent owners. The median needed .714 generated posterior to displace the catalogue leader. Relative head concentration distinguishes 37 possible wins from 440 losses at risk with AUROC .774, but separates all absent from all indexed owners at only .564.

Failure locus: comparison. An oracle source can account for only part of the desired improvement on this inventory. The next treatment should measure independent changes in within-route search coverage, conditional order, and the calibrated probability of a genuinely valuable displacement.

### 2026-12-12: Conditional coverage under exhaustive valid pair mass

[Conditional exposure](../experiments/2026-12-12_discovery_rel-search-mass.md) measures the share of the physical search law retained before scoring complete graphs and reserves unexposed mass.

Failure locus: pending

### 2026-12-12: Exact finite law and fresh owner challenge

[38731](../experiments/2026-12-12_discovery_rel-search-mass.md) compressed the exhaustive partition over 2.184 billion legal proposals using complementary inventory tables. One vote per physical drawing under its maximum path mass improved RR by .00011 [−.00059,+.00081] at measured 2.47% absence with the splice prior. Earlier and fresh formula-disjoint controls both showed near-total generated source dominance under pooling. Median raw source probabilities .954 and .960 on indexed, yet within DB size strata the same raw probability discriminated absent from indexed at .703 and .696 AUROC.

Failure locus: objective. Conditional search coverage alone supplies little information about which owners lack a catalogue answer. A fixed split discards the informative part of the raw source signal along with the selection bias. The observed absence rate limits possible net gains even with better identification.

### 2026-12-12: Separate absence and generation success by held-family likelihood

[Source calibration](../experiments/2026-12-12_discovery_rel-source-calibration.md) learns the likelihood of a whole offered list under indexed and unindexed truth using equal class weights on each training complement. A conditional probability of retained mass is fit to absent owners only. The additional 1,024 indexed owners cannot contribute any labels or statistics during training.

Failure locus: pending

### 2026-12-12: Calibrated odds and conditional success

[38801](../experiments/2026-12-12_discovery_rel-source-calibration.md) learned a whole-set likelihood ratio and conditional success probability excluding each test family and separately each acquisition library plus related families. At observed TRAIN prevalence, held-family ΔRR@25 vs catalogue +.000682 [+.000208,+.001157] and held-library +.000503 [−.000093,+.001099]. Against frozen odds at the same prevalence the differences remain unresolved. At illustrative .15, source calibration lowered event NLL by .0778 and .0417 and improved RR vs catalogue by .00861 and .00675.

Failure locus: inputs. On held libraries the single partition contrast still discriminated source better than the multivariate decision. The assigned probability of absence was similar on reached vs unreached owners. Learn from more independent source competitions and test the within-source conditional energy jointly with search.
