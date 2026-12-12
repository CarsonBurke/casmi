---
date: 2026-12-12
line: discovery
arm: branch-mass-contrast
status: completed
result: "40098 1,303 of 1,485 close N-free B4 pairs are long esters. 40203 mutual offers 266 close matched-source carrier N-free ≥4 O pairs, Structure assignment .4925, broad cut .8233, directional .8289."
topics: inverse, training-recipe, architecture
code: scripts/discovery/branch_mass_contrast.py
---

## 2026-12-12 · Does an unseen branch lose its address?

Read [the idea](../ideas/branch-mass-contrast.md). Searches for fingerprint collision, count fingerprint, positional isomers, long chains, lipid, aldehyde and acyclic found [38456](2026-12-12_discovery_structure-envelope.md), [the positional response forecast](2026-12-11_v33_response-forecast.md), [rare prior](2026-12-12_discovery_fit-rare-prior.md) and the [any-acyclic-bond composition study](2026-11-09_legacy_two-part-generator-with-a-network-free-composed-spectrum.md). Full fingerprint equality was rare among TRAIN catalogue alternatives. On the newly authorized [B4 training source](2026-12-12_discovery_deployment-measurements.md), 1,009 close measured N-free pairs assign correctly .4965, far below the .6864 for 3,259 close pairs with N in the [exchange census](2026-12-12_discovery_measurement-assignment.md). Is that lack of input separation, target ambiguity, chemical covariates or missing training support?

Aggregate analysis of the same deployment-only B4 measurements and assignments. No other chemistry populations, protected or exposed judgments, new split, evaluation, inference or model fits. Use 39783 authenticated direct graph addresses, 40012 direct four-channel targets, signed 39735 sparse input and 39750 issued probabilities' original logits. Use the same exact physical address join and component exclusion as 40019. Any analysis of similarity is diagnostic only. Preserve the difference between direct depositor drawing and the catalogue drawing that receives the score.

**Observations and contrasts.** Tabulate acyclic carbon-rich (≥16 C, no ring), aromatic and other cyclic N-free support and N-bearing comparators. Include a subgroup having C(=O)–O–C motifs. These classes are operational, with no assumptions about source or natural origin. Report inactive supply and first errors separately. For exact same-formula disjoint measured pairs tabulate channel equality, per-channel Hamming distances, true charge-independent assignment and directional score margins, and cosine similarity on the signed normalized fine-mass plus neutral-loss CSR channels. Exclude zero-norm spectra from cosine comparisons and count them. Report both unrestricted and ≥.65 Morgan-2 close cohorts. For close comparisons gather the original sparse Morgan-3, atom-pair and torsion count fingerprints from cache, verify presence exactly reproduces 40012, and quantify how many ties or near-ties counts would resolve. Test whether the bit contrast is uncommon elsewhere on the same production-only assignments. When evaluating counterpart support, exclude both owners and all other assignments sharing that exact composition. Frequency alone is not supervision of the needed sign.
 
Predict at least 60% of N-free close pairs have two acyclic long structures, and ≥20% have identical Morgan-2 presence. Under 5% of N-bearing close pairs do. Predict a smaller median 9,216-bit Hamming distance for N-free close pairs, a higher median fine-mass cosine, and fewer than 15% exactly tied across all channels. Expect at least half of full ties to be resolvable using existing count channels. An exact tie at the input can force a tie in the learned score only for the same drawing law. Plan a separate test of the actual offered pair if the supplied representations differ or ambiguity remains. No public inference.

**Cost.** Unit fixtures 1 CPU, 3 GiB, 34s. Estimate .0015 CPU-h and .9 GiB peak RSS vs .0007 CPU-h and .5 GiB torch import floor. Census 2 CPUs, 6 GiB, 67s. Estimate .005–.012 CPU-h, 4.3 GiB RSS, 2.2 GiB anon. Floor .003 CPU-h, 3.3 GiB RSS and 1.5 GiB anon given the measured 40019 physical check, ~71 MB cached fingerprint reads, direct sparse row gathers and authentication. Use bounded mmap requests and disjoint pair arithmetic, zero GPU and no new per-structure cache values. Retain one aggregate report. A single correction with the same estimates allowed if a binding check fails before measurement.

### 2026-12-12 · 40098 available distinctions

40097 passed five fixtures including orientation, absent graphs, multiplicity-only changes, outside-composition counts and normalized cosine. 6.83 pytest seconds and .57 GB anonymous. [40098 aggregate](../../data/tmp/discovery_branch_mass_contrast_20261212/contrast.json), f518677ab1dc9803b108a42130bc2dabdaee96936c22dd87dcfb60d531669d72. 16.09 process CPU-s, 3.33 GiB peak RSS, 1.58 GiB sampled anonymous and 5.39 GiB with page cache. The assignment metric is the conditional sign under native physical scores as in 40019. The term “charge-independent” in the prediction refers only to including both polarities. The spectra themselves carry charge and adduct.

| Measured group | Owners | Full CE | Inactive | Indexed | Correct first |
|---|---:|---:|---:|---:|---:|
| N-free | 3,112 | 390 | 1,072 | 2,619 | 205 |
| N-free ≥4 O | 2,614 | 207 | 912 | 2,167 | 124 |
| N-free ≥4 O acyclic long ester | 1,510 | 23 | 652 | 1,164 | 28 |
| N-free acyclic long ester | 1,518 | 23 | 659 | 1,172 | 28 |
| N-bearing acyclic long ester | 988 | 10 | 125 | 902 | 16 |
| N-bearing aromatic | 63,053 | 57,339 | 5,344 | 60,490 | 29,430 |
| N-free aromatic | 813 | 279 | 237 | 730 | 94 |

Long ester here means no ring, ≥16 C and at least one C(=O)–O–C. This permits some carbonates or related linkages. 652/912 inactive N-free oxygen-rich controls are long esters. The donor distribution across these groups would change sharply under an upweighting based on N alone. Only 33/2,506 long esters have all energy settings. Spectral conditions and chemistry covary. Existing experiments should retain their planned weights.

| Close pairs | Count | Median bit changes by channel | Equal Morgan-2 | Same through Morgan-3 | Median count-only changes | Median fine cosine | Both indexed | Assignment |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| N-free | 1,485 | 1 / 6 / 51 / 0 | 698 | 359 | 106 | .373 | 1,009 | .497 |
| N-free long ester | 1,303 | 1 / 4 / 50 / 0 | 639 | 338 | 110 | .362 | 863 | .491 |
| N-bearing | 3,620 | 15 / 28 / 60 / 8 | 424 | 279 | 50 | .715 | 3,259 | .686 |
| N-bearing long ester | 668 | 10 / 23 / 83 / 5 | 140 | 60 | 143.5 | .596 | 570 | .589 |
| N-bearing aromatic | 1,907 | 16 / 29 / 47 / 9 | 4 | 0 | 35 | .803 | 1,765 | .804 |
| N-free aromatic | 45 | 13 / 27 / 40 / 4 | 2 | 0 | 43 | .620 | 26 | .500 |

All direct comparison drawings differed on atom-pair bits, including the 496,881 same-composition pairs before the closeness restriction. No full ties remained for counts to resolve. Counts add more new positions than the existing binary changes on 1,155 of 1,303 close N-free long ester pairs. Only 34 of 83,224 differing binary positions occur in fewer than 100 other-composition holders, none in fewer than ten. The distinction can exist in a ubiquitous atom-pair bit whose meaning varies with context. Its marginal frequency does not establish sufficient fitting support for a directionally correct composition-local contrast.

The long-ester, N-free equality and lower Hamming forecasts held. Predictions of few N-bearing radius-2 ties and greater N-free spectral similarity failed. The .362 versus .803 cosine among long N-free esters versus N-bearing aromatics both includes noise and is confounded by missing settings and acquisition and source differences. The reverse association with pairing accuracy leaves room for a chemistry-specific observation mismatch. Fewer product tokens or more varied instruments could also lower cosine. On the long cases the median changes occur mainly outside the heavily weighted Morgan channels identified in [38456](2026-12-12_discovery_structure-envelope.md). A controlled representation contrast can test whether exact side inventories put the chemically relevant products at accessible addresses.

### 2026-12-12 · An offered-candidate contrast

Searches for ketene, acyl, carboxylate, ester cleavage and triacylglycerol located [the W1 allocation study](2026-11-28_ideate-chem_ester-chain-allocation.md) with only five discordant native W1 losses and no eligible negative-mode scans. Do not infer its opportunity from 40098. The [neutral-lipid fragmentation review](https://pmc.ncbi.nlm.nih.gov/articles/PMC6483396/) describes loss of a fatty acid plus ammonia in ammoniated glyceryl lipids. Use both product carriers supported by the [39823](2026-12-12_discovery_deployment-menu.md) signed single-boundary coordinate release and both polarities on its own approved production supply only. This is a local structural-evidence assay. No training, protected queries, changes to offers or comparison with other populations.

For each 39810 reached bag with at least two positions, compare the actual physical target and highest-ranked other representative. First require a single bond split RCO versus O, where RCO is a neutral C/H/O side of ≥8 C, one oxygen and an odd hydrogen count, with terminal carbonyl O at the cut endpoint. Require another single bond at the other endpoint isolating exactly the same C and H plus one further oxygen. Thus the stored cut topology ties the RCO and RCOO representations to one attachment. Keep distinct chain composition signatures. These are operational acyl-like branches. Equal branch compositions cannot distinguish which position is substituted. Quantify equal compositions, unmatched branches and competing different branches.

Use indexed K1 hits from 39823, preserving its exact mass and adduct rules. Compare three attested mechanisms. A broad single-boundary match is the coverage control. A branch match requires a hit at either boundary of a recognized branch. A directed assignment additionally requires one of four channels, acylium on the acyl side, carboxylate on the acyloxy side, loss of ketene, or loss of acid. The last two permit the retained charge on the residual skeleton via proton or deposited carrier, including ammonia departure on ammoniated precursors. Check product error within max(.002 Da, 8 ppm) and measure off-center coincidences at ±3 tolerance separately. A retained measured peak contributes its power fraction at most once per mechanism. Exclude peaks at or above precursor minus 1.6 Da and normalize the remaining measured product power per bag. Report no-product cases. Compare power fraction and probability of strict positive, tied and strict negative contrasts, including wrong and correct top choices separately. Report neutral-loss and product sides separately in the same matched context. Corresponding formulas, settings and existing ranks stay fixed.

The primary read is the mean directed support difference on N-free ≥4 O wrong first choices where both drawings have a positive equal number of eligible branch signatures and the signatures differ. Report broad and directed contrast for every eligible and informative first pair including those differing in branch count, where design availability can inflate performance. Expect ≥100 primary examples with Δ≥.08 normalized product and above-center contrast >.04. If signature overlap dominates, simple cleavage masses cannot locate unsaturation or distinguish chain attachment. If one-sided matches dominate, prefer training the mechanism across all substituents while explicitly testing unmatched chemical inventory opportunity. Either outcome is an opportunity read, with no test transfer claim.

Use scripts/discovery/branch_mass_support.py. Unit fixtures 1 CPU, 3 GiB, 38s expected .002 CPU-h, 1 GiB RSS vs .0007 CPU-h and .5 GiB import floor. Signed menu and selected K1 columns use 2 CPUs, 6 GiB, 68s. Estimate .005–.010 CPU-h, 3 GiB RSS / 1.7 GiB anon, floor .003 CPU-h and .95 GiB anon for hashing 2.8 GB K1 plus signed menu, first-pair gathers, 96-token and signature census. Stream only the selected five K1 columns. Reuse the physical address release and shared identity keys without new scans, graph values or model prices. Retain an aggregate report only. A pre-measurement correction to bindings or indexing uses the same forecasts.

### 2026-12-12 · 40161 direct versus residual support

40158 passed five fixtures in 6.58 pytest seconds, .65 GB sampled anonymous including orientation, endpoint, precursor filtering, off-center and branch-signature checks. [40161 aggregate](../../data/tmp/discovery_branch_mass_contrast_20261212/support.json), 1ffcaf47406d258d0bce0ba01e1838258385806767ba9982dd2e63024f70f55a. 9.74 process CPU-s, 2.19 GiB peak RSS and 1.21 GiB sampled anonymous. Among all 63,190 entered competitions four owners had no measured subprecursor product by this rule. The branch test is based on the actual proposed drawing, independently of the identity used for 40098. “Exchange” means both sides have an equal positive number of distinct qualifying signatures with differing compositions. A complementary product assignment encompasses the loss of the carrier difference together with the neutral acid or ketene on proton-transfer paths. This need not be a unique reaction pathway.

| Ordered comparison | Bags with product | Broad Δ | Branch Δ | Directed Δ | Off-center | Small product | Residual | Directed + / = / − |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| N-free ≥4 O wrong, exchange | 381 | .1576 | .1441 | .1423 | .0325 | .1000 | .0423 | 249 / 120 / 12 |
| N-free ≥4 O wrong, target only | 501 | .1959 | .1719 | .1570 | .0250 | .0752 | .0818 | 356 / 145 / 0 |
| N-free ≥4 O wrong, equal signatures | 55 | .0681 | .0000 | .0000 | .0000 | .0000 | .0000 | 0 / 55 / 0 |
| N-free ≥4 O wrong, all | 1,586 | .1647 | .1056 | .1006 | .0189 | .0563 | .0443 | 742 / 828 / 16 |
| N-free ≥4 O correct, all | 115 | .0692 | .0237 | .0236 | .0079 | .0207 | .0029 | 16 / 99 / 0 |
| N-bearing wrong, exchange | 481 | .1275 | .0990 | .1016 | .0272 | .0832 | .0184 | 330 / 146 / 5 |
| N-bearing wrong, all | 31,064 | .0921 | .0032 | .0032 | .0006 | .0022 | .0011 | 544 / 30,510 / 10 |

The primary prediction held, corrected .1098. Broad K1 support is at least as great on average as the narrow chemistry rule. Tight chemical criteria could improve specificity when other structures offer many incidental cuts. A substantial number of apparent wins concern one answer with eligible branches versus another with none. Assignment and presence remain entangled. Even in the equal-count group where both are feasible, 120/381 paired spectra have equal support. A class-specific preference cannot establish local mass assignment and cannot resolve an equal acyl inventory. The same peak can be shared with other explanations. The signed menus select both competing structures by a reader already evaluated on this supply. These comparisons do not estimate gains from changing that reader.

### 2026-12-12 · Same-composition crossover

Following 40161, test reciprocal support with only the existing 39735–39823 release, no additional model exposure. Searches for reciprocal and coverage find [39205](2026-12-12_discovery_path-alias.md), [39912](2026-12-12_discovery_crossfit-mass-reciprocal.md), and the [40019 diagnostics](2026-12-12_discovery_measurement-assignment.md). Restrict each comparison to an exact same formula on two disjoint owners, with both labels in both ordered menus. Existing menu prices are a control. Preserve 40161 definitions and the ±3 tolerance checks.

Measure contrast on each of the two spectra, each comparing its own genuine structure to the other, and average the differences. A constant favoring a single drawing cancels. Report positive, zero and negative totals, simultaneous positive directions, and mean difference for each contrast on N-bearing and N-free groups. Primary subset is N-free ≥4 O, ≥.65 Morgan similarity by 40012, sharing a within-source carrier, both eligible with equally many distinct signatures and differing acyl compositions. Additional report for owners with identical acyl inventories and for full and matched-energy pools. Keep the exact 39810 physical address conventions, no missing or inserted answers. Directed pressure is valuable as a representation if performance survives comparable chemistry and measurement. Expect at least 40 eligible primary pairs, mean directed Δ>.07 and >.70 assignment with half ties, but a small gain over unrestricted K1 assignment (<.03). No evidence of independent site resolution if matching inventories yield no directed contrast.

Scripts/discovery/branch_mass_exchange.py. Unit cases 1 CPU 3 GiB 31s, .0015 CPU-h, .75 GiB RSS above .5 GiB import floor. Full 2 CPU 6 GiB 69s, .004–.010 CPU-h, 3.4 GiB RSS/1.8 GiB anonymous, floor .0025 CPU-h and 1.2 GiB anonymous based on 40161. Deduplicate each actual query and slot, reuse existing signed sparse columns, no processing outside mutually observed choices and no GPU. If an indexing fixture fails before reading, repair under the same estimate.

### 2026-12-12 · 40203 measured reciprocal coverage

40199 passed three fixtures in 7.38 pytest seconds, .58 GB sampled anonymous. [Aggregate exchange report](../../data/tmp/discovery_branch_mass_contrast_20261212/exchange.json), 515bbb125af7c7082e7aae5c98a6357345d34ba37aa8fec1899b6bb16b171a82. 20,731 reciprocal comparisons, 65,505 unique measured positions and 24,043 distinct actual catalogue drawings. 9.92 process CPU-s with 3.41 GiB peak RSS and 1.24 GiB sampled anonymous. Two pairs lack usable products. No model was executed. Archived FIT-only inverse prices for both structures on both spectra are the sole learned comparison.

| Reciprocal subset | Comparisons | Structure | Broad K1 | Branch | Directed | Small product | Residual | Mean Δ | Off-center | Both strict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| N-free ≥4 O close exchanges with carrier | 266 | .4925 | .8233 | .8289 | .8289 | .7143 | .7895 | .0934 | .0168 | 113 |
| N-free ≥4 O all close exchanges | 311 | .4984 | .8280 | .8232 | .8312 | .7315 | .7878 | .0970 | .0173 | 130 |
| N-free ≥4 O equal signatures | 16 | .6875 | .6250 | .5000 | .5000 | .5000 | .5000 | .0000 | .0000 | 0 |
| N-bearing close exchanges with carrier | 308 | .5260 | .8620 | .9334 | .9383 | .9026 | .5795 | .0962 | .0318 | 236 |
| N-bearing close exchanges with energy | 204 | .5637 | .8824 | .9706 | .9755 | .9755 | .5000 | .0785 | .0357 | 194 |
| N-bearing equal signatures | 316 | .5411 | .5222 | .5000 | .5000 | .5000 | .5000 | .0000 | .0000 | 0 |

Assignments use half credit for zero summed contrast. Mean Δ, off-center and both strict are on the directed rule. Among the primary 266 pairs 201 are strictly positive, 39 tie and 26 are negative. Only 113 favor the true structure in both individual decisions. No primary pair additionally had a known shared energy. The reciprocal rule guards against a constant per-drawing advantage. It is conditional on both spectra being measured and both proposals having survived truncation twice. There is no evidence that the 266 are independent, and no estimate of transfer to a novel family.

The primary forecasts held. The measured assignment difference against broad K1 is only .0056 on this primary subset. Greater benefit appears on the N-bearing examples, particularly among measured energy overlaps where all the directional evidence comes from the small product. Marginal response to a physical likelihood already trained on these channels remains unknown. Neither the chain proxy nor a budget to improve only it is justified for deployment. For multiple structures with the same branch inventory it guarantees identical scores on the selected signal. Investigate actual cleavage contexts of the general reader, with original contact-clean FIT supply and signed exposed comparisons, in a separate line.
