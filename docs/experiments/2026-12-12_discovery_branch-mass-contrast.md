---
date: 2026-12-12
line: discovery
arm: branch-mass-contrast
status: running
result: unknown
topics: inverse, training-recipe, architecture
code: scripts/discovery/branch_mass_contrast.py
---

## 2026-12-12 · Does an unseen branch lose its address?

Read [the idea](../ideas/branch-mass-contrast.md). Searches for fingerprint collision, count fingerprint, positional isomers, long chains, lipid, aldehyde and acyclic found [38456](2026-12-12_discovery_structure-envelope.md), [the positional response forecast](2026-12-11_v33_response-forecast.md), [rare prior](2026-12-12_discovery_fit-rare-prior.md) and the [any-acyclic-bond composition study](2026-11-09_legacy_two-part-generator-with-a-network-free-composed-spectrum.md). Full fingerprint equality was rare among TRAIN catalogue alternatives. On the newly authorized [B4 training source](2026-12-12_discovery_deployment-measurements.md), 1,009 close measured N-free pairs assign correctly .4965, far below the .6864 for 3,259 close pairs with N in the [exchange census](2026-12-12_discovery_measurement-assignment.md). Is that lack of input separation, target ambiguity, chemical covariates or missing training support?

Aggregate analysis of the same deployment-only B4 measurements and assignments. No other chemistry populations, protected or exposed judgments, new split, evaluation, inference or model fits. Use 39783 authenticated direct graph addresses, 40012 direct four-channel targets, signed 39735 sparse input and 39750 issued probabilities' original logits. Use the same exact physical address join and component exclusion as 40019. Any analysis of similarity is diagnostic only. Preserve the difference between direct depositor drawing and the catalogue drawing that receives the score.

**Observations and contrasts.** Tabulate acyclic carbon-rich (≥16 C, no ring), aromatic and other cyclic N-free support and N-bearing comparators. Include a subgroup having C(=O)–O–C motifs. These classes are operational, with no assumptions about source or natural origin. Report inactive supply and first errors separately. For exact same-formula disjoint measured pairs tabulate channel equality, per-channel Hamming distances, true charge-independent assignment and directional score margins, and cosine similarity on the signed normalized fine-mass plus neutral-loss CSR channels. Exclude zero-norm spectra from cosine comparisons and count them. Report both unrestricted and ≥.65 Morgan-2 close cohorts. For close comparisons gather the original sparse Morgan-3, atom-pair and torsion count fingerprints from cache, verify presence exactly reproduces 40012, and quantify how many ties or near-ties counts would resolve. Test whether the bit contrast is uncommon elsewhere on the same production-only assignments. When evaluating counterpart support, exclude both owners and all other assignments sharing that exact composition. Frequency alone is not supervision of the needed sign.
 
Predict at least 60% of N-free close pairs have two acyclic long structures, and ≥20% have identical Morgan-2 presence. Under 5% of N-bearing close pairs do. Predict a smaller median 9,216-bit Hamming distance for N-free close pairs, a higher median fine-mass cosine, and fewer than 15% exactly tied across all channels. Expect at least half of full ties to be resolvable using existing count channels. An exact tie at the input can force a tie in the learned score only for the same drawing law. Plan a separate test of the actual offered pair if the supplied representations differ or ambiguity remains. No public inference.

**Cost.** Unit fixtures 1 CPU, 3 GiB, 34s. Estimate .0015 CPU-h and .9 GiB peak RSS vs .0007 CPU-h and .5 GiB torch import floor. Census 2 CPUs, 6 GiB, 67s. Estimate .005–.012 CPU-h, 4.3 GiB RSS, 2.2 GiB anon. Floor .003 CPU-h, 3.3 GiB RSS and 1.5 GiB anon given the measured 40019 physical check, ~71 MB cached fingerprint reads, direct sparse row gathers and authentication. Use bounded mmap requests and disjoint pair arithmetic, zero GPU and no new per-structure cache values. Retain one aggregate report. A single correction with the same estimates allowed if a binding check fails before measurement.
