---
idea: acquisition-yield-check
title: Estimate channel reliability by checking measured support against the prior predictive
status: open
since: 2026-12-12
pitch: Assess which pathways are active by comparing expected signal with the observed assignments under the candidate distribution before pricing this evidence.
topics: inverse, architecture, forward-model
---

# Estimate channel reliability by checking measured support against the prior predictive

## Claim

Each acquisition contains evidence about both its molecule and whether a fragmentation process is active. Predict the total expected share of measured ions due to each reaction under the pre-reader distribution over candidates. Compare it with the measured amount each process can explain on those same candidates. If common, plausible structures all pay for chemistry that leaves weak evidence, reduce that pathway's apparent reliability when comparing formulas. Still distinguish the structures by the specific fragments the spectrum supports. Conversely an unexpectedly strong pathway should help localize a structure within a formula without multiplying the number of observations by the number of alternative reactions. Model the measurement and its posterior over activity jointly with competing chemical formulas, allowing the observed concentration of reaction support across candidates, polarity, energy and chemistry to adjust the prior. Marginalize this uncertainty and learn both calibration levels on competing physical inventories.

The ratio of earned to expected fragments at the pre-reader odds estimates activation before the reader selects its own favorite. For channel j and structure c, earned = sum_p w_p M_jcp/(1+M_cp) and expected = sum_p w_p I_jc/(1+I_c), with summed assignment odds M, integrated odds I, ion weight w and fixed acquisition scaling in both. Their difference is the log likelihood derivative wrt channel activity. A second observable is the change in that derivative under the model's reweighting of formulas. Both can be evaluated using exactly the same enumerated events, even when most measured ions have thousands of possible explanations. The pre-reader may already depend on the spectrum. A latent measurement model must account for that dependence and the search that provided its hypotheses.

## Attempts

### 2026-12-12: Visible channel pressure before and after evidence

[Path gradients](../experiments/2026-12-12_discovery_path-gradient.md) use the already released development event statistics to identify where prior-predictive disagreement coincides with excess or insufficient exposure within and across formulas.

Failure locus: pending

### 2026-12-12: Prior disagreement predicts between-formula pressure

[39453/54](../experiments/2026-12-12_discovery_path-gradient.md) used pre-reader formula mass to predict the effect of changing a primary pathway rate. The slope of divergence between pre- and post-reader formula odds exceeded .1 in 132/519 and 177/1,233 reached development cases. These account for 98.1% and 96.4% of positive primary slope of actual formula NLL. Within-formula pressure barely differs across that split. A simpler earned/expected ratio below .5 captures 99.2% and 98.8% while flagging 336/519 and 403/1,233.

Failure locus: comparison. These derivatives measure local disagreement in a fixed system. The proxy itself depends on upstream opinions and is algebraically related to the target when the pre-reader strongly favors its true formula. Train context calibration on competing formulas and compare against a two-temperature control. Preserve the ability to reverse an upstream mistake.
