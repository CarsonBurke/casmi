---
date: 2026-12-12
line: discovery
arm: path-reader
status: running
result: unknown
topics: architecture, inverse, training-recipe, dev-panels
code: scripts/discovery/path_reader_fit.py
scratch: data/tmp/discovery_path_reader_20261212/
---

## 2026-12-12 · Complete competing chain and ring fragments

Search for ion-two-cut, second boundary and point process found [38945](2026-12-12_discovery_ion-two-cut.md), [39013](2026-12-12_discovery_cleavage-two-pack.md), [38954](2026-12-12_discovery_cleavage-audit.md) and [38973](2026-12-12_discovery_context-reader.md). A bridge-only physical witness cannot address the positional isomer if every peak can be explained by a common cut. Among 47,436 profiled offers 47,301 gain support with two boundaries. The number of available higher-order products also grows quadratically. Comparing hit counts cannot solve assignment.

Extend the [conditional rate model](../ideas/integrated-fragment-hazard.md) to simultaneous uncertainty about single breaks, the internal product from two bridge cleavages and two complementary segments of any pair of bonds separating a cycle. Integrate all rate products using the squared-sums identity per graph or ring class, including completely unobserved products. Include the same fragment or loss measurements only once per path. Let observed first cleavages inform the subsequent combined channel. Couple both latent hypotheses at every peak. Negative controls at fixed parameters remove secondary products by type and break endpoint correspondence while preserving observed masses. Independent refit ablates posterior feedback between the two kinds of fragmentation. No hashed dictionaries. Same 70,902 FIT, same outcomes and 4-pass budget. No extra library terms. Evaluate on 18,038 and historical 845 using the same ordered keys and outside-odds policy as [38852](2026-12-12_discovery_cleavage-reader.md).

Before fitting predict coupled .735 without public and .770 with on supplied formulas, at least .008 above single-break models among exact peak aliases. Independent within .005 of coupled, removing ring opening costs .010 vs .006 for chain, reversing step orientation costs .020. Historical expect .265 transfer and .545 joint, with +.035 on natural-product C2 over 38853. Additional false channels are especially concerning if the fit population learns nitrogen-rich aromatic priors instead of the chemistry of an oxygenated scaffold. Pre-register primary paired contrast versus 38852 on all 18,038 with simultaneous intervals. Distinguish natural-product, equal-coverage and source effects where measured. No reserve, raw score or public extrapolation.

CPU fixtures and planning .008 CPU-h, minimum .002 and .5 GiB framework, projected .9 GiB anonymous. Profile real FIT path before full. 70,902 × 128 slots, about 740M extra events per pass, 4 passes × two matched fits; at least ~2 TB per pass forward and gradients, ~9s ideal device traffic for all, ~32s for hashing, reading, upload and compilation. Forecast 44–62 GPU-s profile, 135–210 GPU-s total. Aim device 18 GiB at 64–128 owners per graph vs ~12 GiB irreducible packed state, host 3 GiB vs 1.4 GiB minimum anonymous, 10–18 mapped RSS. Cost guard profile first, remove stalls and revise estimates. Issuance ~25s GPU, at least 10s in released inputs and inference, 4GiB host, 8 device. Verification and grade .01 CPU-h, 3 GiB expected vs .003 and 1 import + family minimum.

### 2026-12-12 · Real profile before fit

39103 plan and 39110 unit checks precede 39112. Two 96-step profiles used 17.84 GiB device reserved, 14.83 allocated, 7.26 GiB host mapped, 1.52 anonymous, 26.8 CPU-s. Measured 20.72s verified load, second 48-step blocks 2.120 and 1.705s. Full 2,216 steps per arm implies 176.6s device at these speeds, 205–221s with verification and compilation. Bounded 292s including ~30% shared load variation. The four spaces have 94.0%, 89.0%, 96.4%, 98.0% useful work. Aggregate first two channels and measured events >99.9%. Launch paired fits on this layout, then profile the largest kernels. A single four-pass arm still costs almost 10 times the hazard model.
