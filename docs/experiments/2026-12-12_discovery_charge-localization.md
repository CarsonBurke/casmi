---
date: 2026-12-12
line: discovery
arm: charge-localization
status: completed
topics: inverse, forward-model, formula-adduct, architecture
result: "40659,40665,40670. Exact additive flux recovers 245037 of 245037 product inventories. Of 928 clean equal-support pairs, 390 share formula, carrier and multiplicity. Fixed charge probes separate only 39 of those by >.05."
---

## 2026-12-12: charge-localization (discovery)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

### 2026-12-12 · Where could an ion carry its charge?

Records find 'charge localization', 'proton affinity', 'charge migration', 'tree flux', 'common power', 'same K1'. [H1 heavy adducts](2026-11-25_iso-rag_h1-adduct-physics.md) found .0025 heavy truth-only fragment support versus .0110 hard rival-only and tighter mass failed. [39784](2026-12-12_discovery_trajectory-site-alias.md) found 33.6/7.9/25.3% of matched K1/tree-pair/ring assignments in heavy close leaders alias on older local inputs, partly separated by six native hops. [40099](2026-12-12_discovery_conditional-cleavage-grade.md) saw 45 first-place rescues to 44 losses at equal support. [40470–72](2026-12-12_discovery_conditional-product-power.md) verified 95% of normalized power displaced under rotations but the real ordering signal rarely distinguished equal-coverage rivals. No earlier exact assignment of a shared precursor population to every charged product found.

[A 12-compound simulation](https://pmc.ncbi.nlm.nih.gov/articles/PMC11492807/) motivates multiple protomers contributing to the same spectrum. [Seven-compound measurements](https://analyticalsciencejournals.onlinelibrary.wiley.com/doi/10.1002/rcm.7521) caution against making proton transport solely a distance or energy rule. [ESI fragmentation overview](https://pmc.ncbi.nlm.nih.gov/articles/PMC6099382/) includes both retaining and migrating charge at cleavage. These motivate testing several occupations and transfer. No measurements imported.

[Proposal and exact construction](../ideas/charge-localization.md). Probe which same-composition rival pairs with identical typed support still permit distinct retained charge. Use only the same highest rival selected by the already frozen prior, acquisition, product threshold, ≥2 in one scan, signed roster, post-issue answers and clean mask as 40470–72. Supplied receiver, raw exposed history and prospective only. Do not select probes on answers. Report progressive agreement in typed supported peaks, route multiplicity, transfer and carrier, retained product formula and elemental counts, and full normalized probe occupancy. Sum charges over sites with integer weights then normalize by the full drawing. Use element-only and uniform controls, nitrogen and oxygen state probes (protonation and loss), coordination, nearest heteroatom and longer neighborhood sensitivities. These are tests of information availability. They do not assert ionization probabilities. Multiple assignments per peak may themselves differ. Compare their complete multiset including signed inventory and route as well as equal-weight mean retained charge by peak. Verify exact K1 and K2 retained atom inventory by divergence against independently cached records. Non-tree ring bonds have no centered flux but contribute when paired with a tree boundary. Null, disconnected and single-atom cases have no valid products. Test spanning-tree and orientation invariance and first-order derivatives against literal atom masks.

I predict ≥55% of 928 clean equal-typed rivals also have identical product elemental inventory after collapsing repeated routes, ≥25% retain identical complete assignment multiplicities including hydrogen transfers and retained adduct, and among these at least 20% differ by >.05 in some peak's charge retention under a chemical probe beyond elemental counts. Where that distinction survives on multiple products within a scan, consistent ordering of predicted charge and actual power should differ between truth and rival, but sign accuracy under a fixed probe is a separate question. If most openings reflect different products or route counts, inverse calibration and path weighting may dominate this new term. A failure on synthetic probes would leave learned localization unresolved.

Cost before work, 0 GPU-s. CPU fixtures .003 CPU-h, minimal .0009 imports and sparse fixture, 1 GiB RSS expected, .5 minimum, 3GiB cap. Immutable drawing extension once per native graph in the signed trajectory-site releases, including the 39845 FIT virtual route basis if approved. Single four-byte record per bond, no molecular parsing. Forecast .014–.030 CPU-h vs .006 for authentication of ~5 GiB and a single linear traversal of ~250M bonds. Expected mapped RSS 3.8 GiB and .9 GiB anonymous, minimum .6 GiB anonymous for runtime and bounded blocks. Two CPUs under 4 GiB. Each of three anonymous censuses .006–.012 CPU-h versus .003–.005 for the already measured 40470–72 authentication and sparse support. RSS 3.4–4.4 GiB, anonymous 1.5–2.3 GiB vs 1.1 GiB for the issuer plus sparse drawing slices. One CPU, 5 GiB cap, no new labels, no inference release or training. Separate record for a learned comparison.

### 2026-12-12 · Geometry checks

40605 four CPU fixtures verify the theorem on every atom subset of a multiply cyclic drawing under six bond permutations, adjoint equality, a 128-site chain, invalid stars and disconnected inputs. 2s, .09GiB anonymous. 40622 two projection fixtures, 6s, .49GiB. 40624 stopped at the first dimension check before any projection. Both native and routed index manifests count the address-zero null drawing in n. Only physical offset vectors have length n+1. Corrected the index check and excluded that drawing from reported shared counts. Re-submit under the registered cost.

### 2026-12-12 · Exact retention separates some rivals, simple chemical priors separate few

40628 [projection](../../scripts/discovery/charge_tree_archive.py) [algorithm](../../src/casmi/inverse/charge_tree.py) over existing ordered native words. Four aligned columns in data/tmp/discovery_charge_localization_20261212/tree, receipt 1a8dc9722fe058a6bb8b85147186251a1411514e6413f05a524a3b44348d7907. Routed FIT (149,139,576 bonds) first, then receiver (50,596,567), history (4,259,946), prospective (5,902,130). 839,592,876 B plus receipt. 883,435 reused drawing projections under their previous physical SID, checked against the prior exact overlap contracts. Zero disconnected graphs among the traversed bonds, longest 96 atoms. Each nonroot vertex stores the child-to-parent directed address in ten bits, subtree width, depth and a postorder permutation in seven each. Other slots are invalid. Drawings without bonds cannot infer atom count or connectivity from the directed tape, so product consumers require a connected parent with at least two atoms. The projection took 15.75 CPU-s, 3.97GiB RSS, .68GiB anonymous. No side, membership, target or scan data in the extension.

40657 three [fixtures](../../tests/test_discovery_charge_localization.py) pass. 40659/65/70 [census](../../scripts/discovery/charge_localization.py) paired identical typed K1, K2 tree, K2 ring support, ≥2 common products in a scan. Each comparison uses the signed 40470–72 rivals, all subprecursor assignments and a separate clean filter on supplied data. Recovered every assignment inventory from integer subtree sums, including charge, aromatic atoms, implicit H and all sixteen element counts. Verification also checks parent-child topology on reused trees.

| Product requirement per owner | Clean supplied | Exposed prospective | Exposed history |
|---|---:|---:|---:|
| Distinct observed positions | 58,080 | 5,366 | 1,549 |
| K1 / two bridges / ring assignments | 54,426 / 80,830 / 78,365 | 5,028 / 7,625 / 8,529 | 1,401 / 6,154 / 2,679 |
| Identical typed support | 928 | 104 | 39 |
| Same route counts at each typed position | 429 | 58 | 13 |
| Same set of elemental products per typed peak | 679 | 75 | 22 |
| Also same H transfer and adduct set | 679 | 75 | 22 |
| Also exact multiplicity | 390 | 54 | 10 |
| Also aromatic atom counts | 389 | 54 | 10 |
| Also same full native atom and bond fields at both directed endpoints | 191 | 26 | 6 |

Average over all explanations of an observed position. Uniform and element-only probes have identical charge retention through every peak at matched multiplicity as required. Chemically selective integer preferences include nonamide N, OH, carbonyl coordination, fixed formal charge and nearby donor motifs. See atoms() for the exact values. Across these probes the maximum truth-rival retention gap exceeded .05 on 329/928, 35/104 and 14/39. Conditioning on matched product formula alone, 137/679, 12/75 and 5/22. With matched multiplicity, 39/390, 6/54 and 1/10, below forecast. Only 16/191, 2/26 and 1/6 at matched native endpoints. Of the 390, 37 vary by >.05 within a scan with the neighborhood probe, 33 with coordination, just four with the N probe and one with the OH probe. The simple rule using oxygen loss on negative, N on positive, coordination on alkali varied that much on only four. Applying twice this rule's signed deviation from the uniform fraction to a peak's log power, genuine versus rotated observed allocation favored truth on 50.7% of 220 clean typed rivals with a within-scan variation >.05. These are synthetic sensitivity checks.

At matched inventory, the 40386 power arm's genuine versus rotated log score moved +2.24652 for truth and +2.24614 rival, mean absolute margin .01883 and 48.8% half-tie accuracy. Prospective +1.81476/+1.80248, history +1.31257/+1.30245. Repeated acquisitions responding together are expected if the hypothesis families coincide at the assignment level. Peak thresholds and weak occupancy priors alone cannot explain away the 499 clean pairs with different assignment counts. Test whether deeper chemical environments alter the charge accounting enough to matter.

Aggregate artifacts data/tmp/discovery_charge_localization_20261212/receiver.json 2254788d, history.json 20983bce, prospective.json 57017dbc. 19,413 / 16,418 / 17,362 B. 12.96 / 13.32 / 13.47 CPU-s, 3.31 / 3.07 / 3.00 GiB RSS and 1.32 / 1.34 / 1.39 GiB anonymous. Zero GPU use. No new fit or validation authority.
