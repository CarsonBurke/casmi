---
date: 2026-12-12
line: discovery
arm: carrier-contrast
status: running
result: unknown
topics: inverse, neural-ranker, architecture, e180, eval-protocol, forward-model, formula-adduct
code: src/casmi/inverse/carrier_contrast.py, scripts/discovery/carrier_contrast_fit.py
scratch: data/tmp/discovery_carrier_contrast_20261212/
---

## 2026-12-12 · Can a local counterfactual loss identify retained charge?

Records searches for charge localization, positional contrast, component occupancy, identical K1 and charge transfer identified [40847](2026-12-12_discovery_charge-flux.md), [40937/38](2026-12-12_discovery_product-site-attention.md), [40802](2026-12-12_discovery_trajectory-contrast.md), [41009](2026-12-12_discovery_directed-peak-competition.md), [40906](2026-12-12_discovery_biosynthesis-positions.md) and [41063](2026-12-12_discovery_peak-duplex.md). Charge occupation improved within-formula NLL in a fixed-weight erasure, with little clear evidence for correct ordering at equal support. Whole-menu direct or full support equivalence classes cover only 226/420 retained raw owners for exact classes. Physical states differ on >90% of shared occupied peaks at equal multiplicity codes among close competitors but the causal contribution of each chemical assignment is unresolved.

Learn a [normalized charge distribution](../ideas/charge-localization.md) over chemical sites, and ask two questions. Does the retained side of an occupied assignment preferentially carry charge relative to the complementary side, conditional on size? At the same observed peak and fixed exact K1/K2 multiplicities, does the *relative* enrichment support the true structural alternative over another retained isomer? Supply a differentiable contrast over real same-formula rivals as additional training signal, changing which neighbors survive at corresponding peaks while holding the observations fixed. Similar route counts alone do not prove that a rival is an atom-local positional isomer. Never expose label-conditioned filters at inference. Treat precursor occupations as latent effective affinities, with no direct site labels.

Use [40783](2026-12-12_discovery_reader-fit-gap.md) and signed 40515/16 products as frozen priors, family split as 40858. Preserve candidate order and every formula's mass. Primary endpoint historical weighted RR vs scalar and prospective all. Report N-free O≥4, C2 NP and NP38, Enveda-180, and fixed-weight displacement of learned charge among sites. Predict +.006 historical and +.003 prospective, at least half of actionable FIT answers with two matched occupied peaks vs a strong rival. If both panels improve, carry to Duplex 384 with the same final finite aliases. No held training, protected role or promotion. Preregister implementation, budget and controls before each run.

### 2026-12-12 · Protocol

Build a fresh six-step site graph, initialized from 40469, and learn four normalized occupations with 10% mobile charge. Predict asymmetric evidence by comparing a retained branch to its exact complement at fixed hydrogen transfer, charge channel, acquisition and physical boundary. Include a learned signed change in the boundary environment between adjacent atoms. Weight each second boundary route half as much as each single, then average within peak, clip softly at three, multiply by 0.5 plus twice the square root of scan power fraction on subprecursor products (loss >1 Da) and divide the sum by the square root of occupied peak count. Learn on conditional NLL over all same-composition competitors, with or without 0.5 times the mean matched switch loss against the eight highest-priced other same-composition alternatives sharing ≥2 eligible count-matched observations (compare top eight first, omit any without two coincidences). The intervention also adds 0.25 times the mean logistic loss of reversing the retained state with all acquisition information held fixed over true occupied products. No direct site labels or assessment of causal charge. Test additional fixed-weight removal of retention, local signed boundary and displacement using the intervention's checkpoint.

Keep 61,952 reached teaching and 4,008 check owners from 40858. Use the same authenticated load-balanced ragged schedule for both arms. Aggregate pre-update validation performance over each pass while masking those owners from every gradient. Choose minimum prequential conditional NLL, stop after five stale epochs with deterioration >.01, maximum 14. This is a selection signal over a moving trajectory. The prior was trained on all FIT and the same exposed historical and prospective panels have been used repeatedly.

One-file fixture .002 CPU-h / .75 GiB RSS vs imports .001 and .5, cap 2G 22s. Profile 2×32 update slices, signed full geometry as 40931 plus tree, amount and full backward. Expected 24–38 GPU-s / .011 CPU-h, 3.4 GiB RSS, 2.0 GiB anonymous, 23 GiB reserved vs ~14s staging, ~.7s real updates, 18.39 GiB base device, 1.7 GiB anonymous. 4G / 26 GiB 55s. Profile before full runs.
