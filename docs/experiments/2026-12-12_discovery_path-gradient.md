---
date: 2026-12-12
line: discovery
arm: path-gradient
status: completed
result: "39453/54 primary log-activity formula NLL derivative historical retained 519 +.371 simultaneous 95% [.067,.676], prospective 1233 +.026 [−.046,.098]. Observable prior KL slope ≥.1 captures 98.1/96.4% of gross positive pressure in 132/177 rows."
topics: inverse, architecture, eval-protocol, dev-panels
code: scripts/discovery/path_gradient.py, tests/test_discovery_path_gradient.py
scratch: data/tmp/discovery_path_gradient_20261212/
---

## 2026-12-12 · Which observables predict the direction of calibration?

Records search for gradient, activity, NLL, path reader and yield reader found [39347/48](2026-12-12_discovery_path-opportunity.md), [39338/39](2026-12-12_discovery_observed-yield.md) and the [formula audit](2026-12-12_discovery_observed-path-mass.md). The first used selected wrong leaders and revealed large primary overpricing on seven heavy losses versus insufficient coverage on prospective NP. The second reversed heavy formula and structure calibration effects after refitting. Check whether these mechanisms persist on *all* retained owners, with the [observable support check](../ideas/acquisition-yield-check.md). Diagnostic only on 519 retained of 845 and 1,233 retained of 1,438 exposed products-128 developments separately. No reserve, test, fitting, rank change or cross-role label join. Measurements are conditional on admission.

For each channel j, hold inference messages fixed, compute the signed log-activity slope G_j = earned minus expected via the published pressure. With model distribution p over candidates, the exact derivative of negative log probability of the true formula is E_p G minus E_p[G | true formula], conditional structure is E_p[G | true formula] minus G_true. Positive supports attenuating the channel at this operating point. Include signal-only and exposure-only controls, the physical temperature, upstream temperature and the score displacement of already-issued activity interventions. Compute pressure independent of relative temperatures by projecting channel gradients onto the two logit vectors in the Fisher metric and subtracting their components from the mean risk derivative. This is descriptive geometry with no parameter changes or per-owner score export. Count opposing derivatives over .05 in both terms.

Compute the following features before consulting the answer, from p0 over the same retained candidates using pre-reader prices. Main trigger R = E_p0 primary earned / E_p0 primary expected < .5, with expected > 0. Secondary trigger primary score derivative less than −1 under p0. Other observables include any negative mode, multiple scans, mean observed CE ≥40 when available, expected mass ≥550, oxygen ≥6, nitrogen ≥1, halogen or P expectation ≥.5, bridges ≥10, ring edges ≥12, at least 48 effective measurements, changed most probable formula, and a ≥.1 primary derivative inclination from KL(p0 formula || p formula). KL projection compares E_p G with E_{f~p0} E_p[G | f]. It may detect overcorrection but can also reward a badly wrong p0. Examine direct vs grouped changes in the previously issued common perturbation trial, without selecting any ranking policy by answer. Chemically conditioned readouts and source slices descriptive.

Predict positive mean primary derivative on historical formula NLL above +.08, within formula smaller than +.05. For prospective, mean closer to zero with weaker agreement. R<.5 accounts for at least half the positive historical primary formula pressure on <40% of retained owners and improves historical formula NLL by >.30 nats on that subset under the existing effiency mixture. Predict at least one third of owners with |G|>.05 in both gradient components have opposite signs. Predict that after removing both score temperatures a positive residual remains across historical formulas. Family bootstrap 8,192 draws. Simultaneous 95% for overall direction gradients and prespecified interactions across the role, descriptive point summaries elsewhere. Do not interpret agreement of overlapping populations as validation.

CPU fixtures via cpujob 1 CPU 3G 27s .002 CPU-h, expected .65 anonymous 1.1 GiB RSS vs 2s imports and .45 GiB. Actual development read 2 CPUs 5G 41s each, forecast 12–20 process CPU-s (.0056 CPU-h), 3.3 GiB mapped RSS, 1.5 anonymous, vs ~6s for signed releases, role remapping and grade anchors plus .6 GiB imports and under .15 GiB arithmetic. Reuse fixed tapes and authenticate formula vectors via registered group_formula. Upper reference 39347 17.54 CPU-s and 1.4 GiB anonymous including all 40 rank outcomes. No GPU. Scope and process via casmi.usage.

### 2026-12-12 · Derivative fixtures

39450 four CPU checks passed with matched centered finite differences for formula, conditional and summed energies, an exact linear combination removed by the two-temperature Fisher projection, underflow in a weak formula group without loss of conditional logits and an acquisition-only split. 6 s elapsed, .59 GiB anonymous. The signed source grader `path_opportunity_grade.py` has a local function closing over the current case index, invoked synchronously and discarded before leaving its loop. Ruff B023 flags a possible deferred capture. Preserve its authenticated source bytes (digest `91f2821d235a25ab0e554a929c07234b51f485804b89ce24019f82f488a383d0`) and verify them at read.

### 2026-12-12 · 39453/54 results

[Historical](../../data/tmp/discovery_path_gradient_20261212/history/report.json) `c68f7737fcdaba7c5f61862d381e3e5adcc326ca0bedf4815669cc4c88702e24`, [prospective](../../data/tmp/discovery_path_gradient_20261212/prospective/report.json) `66a8fb310b4e77eb2c429943a37dab624c30ec41714aa82ae0f1c9cac0c5530e`. 16.62/15.46 CPU-s process, 12.22/11.04 under scope after imports, 3.17/3.16 GiB RSS and 1.39/1.49 GiB sampled anonymous. All independently reconstructed formula and conditional losses matched the earlier signed grades to 1e−10. Nothing was refit or issued for ranking.

The following are derivatives of NLL in nats per unit increase in log activity for the reached set, or per unit multiplier on logits for the two temperature rows. Directions with positive gradients favor local attenuation. Intervals use one simultaneous 95% maximum-standardized-deviation band over all derivative, residual and trigger terms within role. Both cases of a response may involve the same molecules across roles. These terms are calculated under each existing search.

| Quantity | Historical 519 formula | Historical structure | Prospective 1,233 formula | Prospective structure |
|---|---:|---:|---:|---:|
| Primary | +.371 [.067,.676] | +.229 [.048,.411] | +.026 [−.046,.098] | +.028 [−.029,.086] |
| Chain | +.086 [−.068,.240] | +.022 [−.057,.101] | +.010 [−.013,.032] | +.011 [−.026,.048] |
| Ring | +.024 [−.147,.195] | +.093 [−.032,.217] | +.029 [−.039,.096] | +.028 [−.024,.079] |
| Total activity | +.481 [.184,.778] | +.344 [.155,.533] | +.064 [−.007,.136] | +.067 [.005,.129] |
| Upstream logits | −.268 [−.522,−.015] | +.295 [−.048,.638] | −.030 [−.100,.039] | +.131 [.013,.250] |
| Physical logits | +.848 [.338,1.359] | +.691 [.290,1.092] | +.147 [−.008,.303] | +.122 [.013,.231] |
| Primary orthogonal to both temperatures | −.028 [−.318,.261] | +.022 [−.109,.152] | −.012 [−.087,.063] | −.005 [−.054,.044] |

Primary pressure across formulas splits into exposure charge +.381 and earned −.009 historical, +.025 and +.001 prospective. Within formulas these are +.098 and +.132, +.006 and +.022. On 58 historical and 28 prospective answers both primary terms exceed .05 in absolute value, and 24 and 11 of those have opposing signs. A shared correction can disfavor a valid structure decision while repairing the formula. The forecast underestimated the historical structure gradient and overestimated the residual after temperature projection. The model's excessive relative confidence explains a substantial part of the average pressure. A re-estimated relative temperature can in principle change an ordering, but a multiplier on both components together preserves that ordering. The projection itself only characterizes the observed slope.

An observable separates high-pressure formulas. Let p0 and p be pre- and post-reader candidate probabilities, G the primary log-likelihood slope. D = E_p G − sum_f p0(f) E_p[G | f] is the derivative of KL(p0 formula || p formula) with respect to primary log activity. It uses the candidate prices and physical branch statistics without labels and asks whether increasing primary yield would pull the formula recommendation further away from the upstream evidence. Measured values of D were not tuned. A second indicator is whether the formula with the highest *summed probability* changed. R is the prespecified ratio of prior-expected earned vs charged primary signal.

| Observable | n reached | Gross positive formula pressure captured | Mean formula derivative inside / outside | Mean structure derivative inside / outside | Change in formula NLL from existing marginalization inside / outside |
|---|---:|---:|---:|---:|---:|
| History D ≥ .1 | 132 | 98.1% | +1.614 / −.052 | +.218 / +.233 | −.795 / −.009 |
| Prospective D ≥ .1 | 177 | 96.4% | +.300 / −.020 | +.040 / +.026 | −.196 / −.012 |
| History most likely formula changed | 83 | 91.7% | +2.126 / +.037 | +.222 / +.231 | −1.242 / −.012 |
| Prospective most likely formula changed | 73 | 77.6% | +.327 / +.007 | +.182 / +.019 | −.602 / −.003 |
| History R < .5 | 336 | 99.2% | +.605 / −.057 | +.313 / +.076 | −.332 / +.017 |
| Prospective R < .5 | 403 | 98.8% | +.089 / −.005 | +.053 / +.016 | −.109 / −.004 |

Gross positive pressure sums max(gradient,0) across retained answers. A high share does not measure classification precision and can be dominated by a few large mistakes. R flags many more historical queries than predicted. The D covariance with the true formula slope, computed as mean((indicator − frequency) × slope), is +.316 [+.103,+.529] and +.039 [−.016,+.094] in simultaneous intervals, while for conditional structure it is −.003 and +.002. The primary direction disagreement is much clearer in historical data. Prior-expected mass ≥550 changes the mean primary formula gradient to +.650 historical and −.112 prospective, oxygen ≥6 to +.798 and −.125. The prospective oxygen group only has 68 owners. An intervention based on mass or oxygen alone could move in opposite directions. In prospective negative scans mean primary slope sums to −.063 vs +.120 otherwise, whereas on historical negatives it sums to +.488.

The KL diagnostic uses the same physics as the slope being evaluated. A large derivative is possible only if competitors have materially different predicted activities, and D can agree by construction when an upstream forecast assigns near-unit mass to the correct formula. Success should therefore be tested by learning a context-dependent calibration on genuine competing formulas and holding out complete acquisition families, with a control that also measures displaced correct decisions. The results neither select a hard routing rule nor estimate board response. They favor training a conditional correction to group probabilities separately from within-group discrimination.
