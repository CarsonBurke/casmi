---
idea: rival-identity-invariance
title: Train on spectral distinctions while cancelling a rival's exposure prior
status: open
since: 2026-12-12
pitch: Make the extra gradient from a repeatedly selected catalogue rival depend entirely on spectral evidence by contrasting the same two identities under an appropriate control measurement.
topics: inverse, training-recipe, neural-ranker
---

# Train on spectral distinctions while cancelling a rival's exposure prior

## Claim

A plausible wrong structure for this query may be the correct answer on a future spectrum. A high-scoring catalogue alternative should identify which decision needs spectral evidence, without telling the network that the alternative itself is unlikely. For observed spectrum x, answer y, independently selected rival r and control measurement c, resolve how much more strongly x than c supports y against r. The contrast is s(x,y) − s(x,r) − s(c,y) + s(c,r). Any fixed preference for y over r cancels exactly, as does any additive preference for the query. Control the choice of c using the same measured composition and acquisition process. Integrate the discriminating evidence over the distribution of plausible controls. Where evidence is shared, preserve uncertainty and let separately supported occurrence odds decide.

Learn those interactions on top of a complete uniform-catalogue objective that still prices individual absolute choices. Give rare discriminating comparisons the attention of repeated training without making negative-only membership an improvement direction. Route the additional gradient selectively through the pathways that encode the query and the interaction. In the pure query treatment, the candidate representations used by this term are held fixed for the step, while the original objective still trains both towers. A single deployed scorer retains all individual capacities and requires no test-time lookup of training exposure.

[39872](../experiments/2026-12-12_discovery_crossfit-mass-grade.md) and [39870](../experiments/2026-12-12_discovery_crossfit-mass-pressure.md) provide a specific reason to test the mechanism. [Conditional joins](conditional-join.md) identified how independently priced decisions can diverge from reciprocal assignments. Their controls came from structural substitutions. Here the actual independent catalogue confusions specify the comparisons, and the training update must preserve unconditioned decisions.

## Attempts

### 2026-12-12: Reciprocal answer contrasts after persistent rival exposure

[39912](../experiments/2026-12-12_discovery_crossfit-mass-reciprocal.md) compared 7,807 pairs of indexed exposed and unexposed answers outside the shared uniform draw. Moving from uniform training to persistent leaders shifted mean preference for the exposed structure by −.216 over the two endpoint spectra and −.106 on other spectra of the same composition. Mean directional discrimination fell by 1.265 from 13.423. Accuracy on both endpoints changed .97712 to .97590.

Failure locus: comparison. These endpoint pairs were nearly saturated. They need not include the actual rival that displaced a correct choice. A common contraction of score scale reduces both the midpoint and discrimination when both start positive. One component held 86.35% of the exposed owners after linking shared compositions and families.

### 2026-12-12: Measure the full-inventory shift on different families

[39957](../experiments/2026-12-12_discovery_crossfit-mass-centering.md) aligned each leaders row to uniform spread and estimated the per-candidate residual from other families sharing the same composition. Full-strength removal lost .03233 RR on 12,195 eligible spectra. Reverse transport to uniform lost .03033. The estimated change on the target against its actual strongest rival was more adverse for extra leading-eight contacts by .08136 price units.

Failure locus: comparison. A noisy estimate of the full change in candidate prices can alter the winner even when the margin over the original rival improves. Training a discrimination loss whose additional gradient cancels any true identity offset is a different intervention.

## Revision 2026-12-12

Keep the normal catalogue loss as the source of absolute preferences. The extra gradient from replacing a random inventory by an independently predicted hard inventory should teach differences between real spectra, conditional on the same molecular formula. Retain unmodified deployed energies when evaluating both losses in training. Apply the extra pressure in the tangent space where any candidate's average change across that formula's observed spectra is zero. For a minibatch of matching compositions let P average all live rows of each composition. Let G₀ and G₁ denote the two losses' gradients with respect to the same, possibly implicit, matrix of query by structure prices. Train the extra comparison through (I−P)(G₁−G₀). A nontrivial price change then requires differences across spectra, and the effective local gradient on any spectrum-independent candidate offset remains the original G₀. There is no new prior at deployment. The additional gradient need not be conservative in the model parameters. Test on genuinely unseen owners and measure the effect on repeated-rival contacts, because cancellation at the price derivative does not imply global invariance of a trained nonlinear network.

### 2026-12-12: Zero extra derivative on spectrum-independent identity

[40527](../experiments/2026-12-12_discovery_rival-gradient.md) and [40584](../experiments/2026-12-12_discovery_rival-gradient-grade.md) projected out extra additive price gradients in each minibatch and formula, keeping the ordinary direct and random losses. Centered and query received .564246 and .565044 supplied RR@25 versus .565577 unprojected hard leaders and .572922 random. On 1,163 extra contacts query vs leaders changed log loss −.12179 nats, of which −.11941 was the exposure-class term and −.00238 the conditional order.

Failure locus: objective. Projection of a gradient on arbitrary additive prices has no guarantee about the induced update through the shared network or the exposure dependence of sampled denominators. It partly restored exposure-group mass but did not improve the ordering task.
