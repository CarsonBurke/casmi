---
date: 2026-12-12
line: discovery
arm: charge-resolution
status: completed
topics: inverse, forward-model, formula-adduct, architecture
result: "40710,40713,40714. Inventory ties 389 of 928 supplied equal-typed pairs. Two site updates separate all 389 by occupation derivative, but 40469 six-hop median maximum unit projection is .01505."
---

## 2026-12-12: Can the learned site distribution distinguish products?

Records find 'Weisfeiler', 'charge occupancy', 'tree flux'. [38579](2026-12-12_discovery_rel-collision.md) found only one complete rooted answer alias, [40522](2026-12-12_discovery_trajectory-site-memory.md) found short-range support shared in 13,134 / 14,787 raw co-witnesses with weak transmission at long distances. [40659/65/70](2026-12-12_discovery_charge-localization.md) found 390 of 928 clean equal-typed rival pairs with identical retained product assignments by formula and multiplicity, only 39 differed by >.05 under fixed charge probes. [40469](2026-12-12_discovery_conditional-innovation.md) scalar is the reference learned physical network.

New aggregate-only read on the same public 40659/65/70 pairs, predeclared typed, matched multiplicity, matched endpoint strata. No model fitting. Project one site log-propensity onto 40469's averaged outgoing state at propagation depths 0 to 6. At a uniform distribution the derivative of mean retained probability per observed product equals the sum of centered site features on its surviving atoms, divided by parent atom count and averaged over assignments. Use [the same exact flux](../ideas/charge-localization.md). Compare the two candidates’ derivatives. Report maximum gap under a unit-norm logit vector separately from projected gaps for channels selected independently of truth. Report the maximum difference of the derivative between scans' products, normalized for scans of different sizes. Test the idealized upper capacity of a discrete class per indistinguishable outgoing multiset of exact chemical neighborhoods at each step. Any learned choice of site preference constant in a class then has the same first-order effect. This first-order diagnostic is local to uniform propensities, the nonlinear large-score case can split classes differently.

Forecast among clean matched-multiplicity rivals <35% have distinct derivatives under exact outgoing multisets without message passing, >75% after six steps. Among pairs split only beyond one step, median maximum gap for the learned 16D state <.05, and among all 390, >.02. If theoretically many but actual variation tiny, sharpen and open the site projection. If both small, test a broader contextualization before relying on occupation alone. Earlier answers only attached after the control issue, no label-dependent selection, no deployment evidence.

CPU fixtures .003 CPU-h versus .001 for imports, .8 GiB anonymous vs .5, 3 GiB cap. Per existing raw/supplied role .005–.011 CPU-h vs ~.0037 for the measured 40659/65/70 authentication and accounting. Intermediate storage O(atoms × measured positions) rather than O(assignments × atoms), aggregated by site before class lookup. Expected peak 3.5GiB RSS and 1.6GiB anonymous, minimum 1.3 for confirmed controls. 5 GiB cap and 55 s each. Zero GPU-s and no persistent individual decisions.

### 2026-12-12 · Measurement conventions before scores

For the inventory-only upper comparison, two candidates with identical complete assignment multisets have the same input to every permutation-invariant response depending only on observed product inventories and transfer fields. With different multisets an arbitrary learned function can separate them, without implying a correct direction. Count distinguishable pairs and grant half credit to ties. This capacity does not condition on local endpoints, parent-specific cleavage priors or all theoretically absent ions. Check adding charge in the tied subset. Summarize within-scan separability by the maximum across eligible scans of the RMS of pair differences (with replacement), avoiding pair-size weighting. The learned-state unit projection is the Euclidean norm, a randomly oriented unit vector's RMS is a quarter of that in 16 dimensions. Check whether genuine versus power-rotated directional gradients agree by averaging their normalized pairwise cosine, without fitting a direction.

### 2026-12-12 · Occupation can separate every tied pair but suffers weak projection

[40702](../../tests/test_discovery_charge_resolution.py) passes three CPU fixtures including explicit retained sets over the two ring orientations, opposite assignments per peak, symbolic aliases, and within-scan dispersion. [40710, 40713, 40714](../../scripts/discovery/charge_resolution.py) use exactly the previous exposed receiver, prospective and history pairs. Each vertex's log propensity is the average over its outgoing bond representations. Model-free classes are exact multisets of directed nonbacktracking rooted neighborhoods, refining edge atom/bond labels by the sorted multiset of incoming states at each previous depth, with no digest collisions. Numerical features are the 40469 scalar FIT checkpoint, CPU FP32 computation with BF16 rounding at the same stages as 40522. No claim of GPU bitwise equivalence.

| Quantity | Clean supplied | Prospective | History |
|---|---:|---:|---:|
| Identical typed supported peaks | 928 | 104 | 39 |
| Different full assignment multiset | 539 | 50 | 29 |
| Inventory-only pairwise upper accuracy with ties split | .790 | .740 | .872 |
| Identical full assignments | 389 | 54 | 10 |
| Above ties split by arbitrary site class at depth 0 / 1 / 2 | 42 / 360 / 389 | 18 / 52 / 54 | 3 / 10 / 10 |
| Also identical endpoints, split depth 0 / 1 / 2 | 4 / 162 / 191 of 191 | 5 / 24 / 26 of 26 | 3 / 6 / 6 of 6 |
| Median maximum ideal derivative, 6 updates, inventory ties | .571 | .544 | .545 |
| Median maximum frozen unit projection derivative | .01505 | .01884 | .01337 |
| Pairs with max derivative >.05 | 22 | 5 | 0 |
| Median maximum in-scan derivative dispersion | .01131 | .01388 | .01224 |
| Mean cosine between power-rotation gradients | .00028 | −.00180 | −.02849 |

All 389 / 54 / 10 item pairs split numerically at six updates, but 100 / 8 / 4 have a maximum derivative below .01. On the exact predeclared transfer-count stratum the clean median .01508 over 390 falls below the predicted .02, 43/361/390 split depth 0/1/2. Among the 29 delayed until after one step, median frozen derivative .00977. The ideal derivative allows an arbitrary logit for each exact rooted type in [−1,1] per measured position. The frozen bound takes a unit Euclidean vector per position on one already trained representation. They use different norms. A separation is a strict input difference. It does not imply generalization or a recoverable direction shared across candidates, let alone a public score gain.

The result explains a specific bottleneck. Product atom sets change among apparently identical hypotheses and a shallow occupation model can express this distinction. Simple elemental weights suppress it. A linear readout of the previously trained site representation at unit scale gives small perturbations even after all six rounds. A common projection aligned to measured rather than rotated power has little support in this sample. Test a jointly trained, normalized, concentrated charge population feeding cleavage and transfer decisions.

Data under data/tmp/discovery_charge_localization_20261212/resolution_receiver.json ec34509d, resolution_prospective.json b855457a, resolution_history.json 611bcd4d, 10,587 / 10,401 / 8,841 B. 40702 8s and .56GiB anonymous. 40710/13/14 11.92 / 15.52 / 15.59 CPU-s, 3.26 / 3.08 / 3.06 GiB mapped RSS and 1.18 / 1.48 / 1.36 GiB anonymous. No persisted individual Jacobian or fitted direction.
