---
idea: charge-localization
title: Infer precursor charge localization and where the products carry it
status: open
since: 2026-12-12
pitch: Represent a candidate's mobile charge as a distribution over atom environments and carry its normalized mass through directed losses, recombination and competing fragments.
topics: architecture, inverse, forward-model, formula-adduct
---

# Infer precursor charge localization and where the products carry it

## Claim

A measured precursor is a population of ions. Different sites can carry a proton, lose one, coordinate an adduct or carry a structural charge. Several cleavages can produce the same measured neutral inventory while preserving very different places to hold the charge. Site preferences depend on the local neighborhood and on alternatives elsewhere in the structure. A candidate whose only strongly favored site sits across the lost bond needs a transfer mechanism to explain the measured product. Which sites remain near the cleavage, which survive in a ring or central fragment and how accessible the others are can distinguish isomers even when the observed product mass sets agree exactly.

Infer normalized latent charge occupancy across the original atom graph for each acquisition and candidate. Give fixed charge, adduct binding and mobile charge separate mechanisms. Propagate occupation through energy-dependent migration on the intact and product graphs, allowing transfer and charge exchange with neutral partners. Aggregate the posterior mass that each directed product retains from that same precursor population, as well as the distance traversed and competition from the departing side. Condition fragmentation rates, post-cleavage routes and the partition of observed power on these states. Competing explanations share probability within a peak. Across the scan a consistent precursor population must explain the entire family of products, including intensity and absent evidence.

This directly ties discriminating evidence to where an atom or substituent can be attached. Train reaction and localization jointly on measured precursor/fragment outcomes and structural alternatives. Carry those site states into the search for additional candidates so the same observations propose an attachment and test it.

## Attempts

## Revision 2026-12-12

For any atom occupancy, choose an arbitrary spanning tree rooted at one atom. Center each atom's charge by its mean over the drawing. Each directed boundary from a child to its parent carries the sum of centered occupation in the child subtree, the reverse carries its negative, every non-tree bond carries zero. For a retained product of m of n atoms, its probability equals m/n plus the flux of its outward boundaries. Every internal edge cancels and every atom contributes exactly its centered charge. Thus the choice of root and spanning tree disappears. The product can be a ring arc, central segment or a union of components. The construction applies to any additive atom statistic.

Store children in preorder. Each subtree is one interval, giving all signed occupancy sums from a prefix pass. A backward pass for vertex j adds gradients from all intervals opened through j then subtracts all closed before j. The latter occupy a prefix of postorder of length j minus the depth of j, counting the root. Both passes are linear in atoms and bonds. No product by atom incidence is needed even for thousands of assignments. Compute the retained population once per explanation and vary mobility by collision, transfer, adduct and polarity. Preserve exact atom-site and total-occupancy controls.

### 2026-12-12: Are the openings chemically distinct?

[Charge localization census](../experiments/2026-12-12_discovery_charge-localization.md). Test this exact transform against archived natural inventories, then examine progressively closer rival assignments including identical coverage.

Failure locus: pending

### 2026-12-12: Fixed electrostatic site probes

[40628, 40659/65/70](../experiments/2026-12-12_discovery_charge-localization.md) establish linear, exact charge accounting for every measured K1 and K2 assignment. 390 of 928 equal-support clean pairs shared every product, transfer, carrier and multiplicity. Only 39 of those 390 exceeded .05 in retained probability under fixed site probes. Conditional power evidence still responded almost identically to both candidates.

Failure locus: inputs. Fixed local weights often leave the normalized charge mass exactly the same. Test longer chemistry and cooperative activation.

### 2026-12-12: Do native learned environments open a directional product channel?

[Charge resolution](../experiments/2026-12-12_discovery_charge-resolution.md). Test the derivative of product charge mass for arbitrary atom environment classes and learned physical projections over graph depth.

Failure locus: pending

### 2026-12-12: All matched rivals structurally separable via charge, weak frozen response

[40710/13/14](../experiments/2026-12-12_discovery_charge-resolution.md). Among 389 clean pairs with identical inventory and route sets the site preference Jacobian splits all 389 at depth two, then even the frozen reader splits every pair at six updates. Its median maximum derivative per unit 16D projection was only .01505. The prior power gradient has mean pairwise cosine .00028.

Failure locus: training-signal. A shared frozen direction on prior power alone is poorly supported. Test joint activation under learned concentrated charge.

### 2026-12-12: Endpoints and retained product occupancy in the cooperative reader

[Charge flux](../experiments/2026-12-12_discovery_charge-flux.md). Jointly fit four concentrated precursor distributions and test event-wise transfer, local concentration, retained versus lost charge, physical displacement and erasure.

Failure locus: pending

### 2026-12-12: Learned atom distribution and observed fragment retention

[40819–40847](../experiments/2026-12-12_discovery_charge-flux.md). Products RR gain vs 40469 scalar +.00623 historical and +.00391 prospective with both simultaneous intervals spanning zero. Removing product retention costs .02174 [.00141,.04207] prospective within-formula NLL. Restricting comparisons to identical direct and paired supports gave +.00620/+.00845 NLL vs scalar, and both tims subsets lost .0015–.0016 RR.

Failure locus: unexplained. Learned occupancy changes local rates and transfer strongly in the erasures. It may improve interpretation of new spectral support more than localization at equal support. Four independent occupation profiles, conditioned on acquisition only at readout, do not establish whether the fine chemistry can transfer.

### 2026-12-12: Counterfactual attachment contrast at matched product opportunities

[Carrier contrast](../experiments/2026-12-12_discovery_carrier-contrast.md) trains a normalized charge population against the retained versus lost side and real isomers at fixed observed peak and exact K1/K2 route multiplicities.

Failure locus: pending

### 2026-12-12: Paired grade at matched product opportunities

[41117–53](../experiments/2026-12-12_discovery_carrier-contrast.md) gave RR change +.00387 historical and −.00377 prospective vs scalar, both bands spanning zero. Exact count-matched preference on strict errors was .4892/.5103.

Failure locus: training-signal. Validation NLL selected the first pass even as the paired and side objectives improved. That checkpoint showed little directional preference where the scalar needed correction. Exact-fraction recovery at inference changed little.
