---
date: 2026-12-12
line: discovery
arm: multiplex-gradient
status: completed
result: "39889 isolated 87 singleton pairs. Centroid energy +.00707 ±.00149 and common bits +.00802 ±.00159, sign wins +.0230 ±.0321 both. Local donor swap +.0460 wins despite energy −.00748. No demonstrated order advantage."
topics: inverse, training-recipe, data-sources
code: scripts/discovery/multiplex_gradient.py
scratch: data/tmp/discovery_multiplex_transfer_20261212/
---

## 2026-12-12 · What does one ambiguous acquisition teach beyond singleton chemistry?

Records search for ridge, transfer, kernel and same formula located [the 39853 physical assay](2026-12-12_discovery_multiplex-transfer.md), [the joint contrast](2026-12-11_discovery_refit-model.md) and [motif objective](2026-12-12_discovery_motif.md). A transferable change to marginal motif supervision requires differential evidence on actual competing structures to improve identification. Here, the multi-label events carry substantial measured support shared by all of their plausible products. [Source-conditional measurements](../ideas/source-conditional-measurements.md) would extract that shared signal without inventing independent measurements for each label.

Use only the previously approved, permanently isolated GNPS transfer role [39276](2026-12-12_discovery_multiplex-transfer.md), with mandatory 39822 residual clearance. Preserve its five complete acquisition, heavy skeleton, same-formula and ≥.65 Morgan neighbourhood folds. No outside comparator, candidate inventory, protected or deployment rows in training or evaluation. Restrict the primary read to the 87 disjoint same-formula, equal-carrier, singleton pairs in 39853. Secondary read on all 128 pairs including ambiguous alternatives. This is a small transfer mechanism diagnostic. No model or gradient will enter a promoted product.

Use normalized fine product and neutral-loss channels exclusively, with the squared cosine kernel sensitive to pairs of coincident features. Labels are L2-normalized 9,216-bit structural fingerprints. First fit a kernel ridge inverse with .1 diagonal regularization in unit diagonal coordinates on singleton acquisitions. Then derive an exact Schur complement update from the additional ambiguous measurements, preserving the same regularization. This removes the singleton prediction from the candidate labels and from the recipient kernels before estimating each incremental contribution. Compare (a) normalized centroid of plausible label directions per measurement, (b) normalized common-bit direction per measurement with zero when the intersection is empty, (c) every label independently repeated at its own direction, algebraically represented by the label mean and diagonal divided by count. Control (d) assign the normalized centroid labels to different spectra with nearby precursors within carrier and cardinality inside the training fold. Pair mass-nearest adjacent records by stable sorted order and swap directions, rotating the last three on odd counts. Leave an isolated record unchanged. Count actual composition and custody changes in this control. No tuning or subset selection.

Measure the sign and magnitude of half the inner product of predicted fingerprint difference and held difference. Static priors or identical spectra give zero. Read held ambiguous sets against their centroid identically in all arms. Compare each incremental energy to singletons alone and to a local swap. Include tie-split wins, chemistry-unit conditional standard errors and the norm of the incremental update. Expect singleton sign accuracy >.60, true centroids to improve mean paired energy ≥.005 on the primary read, and permuted centroids to show a smaller gain. A loss on this kernel would leave partial-label likelihood and richer learned graph transfer open.

No GPU. Factor two regularized training systems per fold and reuse intermediate weights across targets. Apply to pair differences only, without building owner×candidate tables. Expected CPU 6–14s (.004 CPU-h) and 1.3 GiB anonymous / 1.7 GiB RSS on 2 CPUs, 4 GiB cap 49s. Floor 3 CPU-s/.52 GiB for imports and authentication, ~40 million dense system entries, 38M unpacked label bits and sparse overlap. Test against direct repeated-row regression and held-label invariance, 1 CPU 3 GiB 32s expected .002 CPU-h/.6 GiB vs 2 CPU-s/.3 GiB imports.

### 2026-12-12 · 39889 source transfer

39887 direct repeated-row regression and prospective-label invariance fixtures passed. [39889](../../data/tmp/discovery_multiplex_transfer_20261212/gradient.json) SHA `e084bae2fb61a68a51fae1e37df3e0b391bf68e68de442db4c7b9b711a439ea8`. Every ambiguous label set has at least one shared bit. The additional fit is an exact regularized block update on the 39276 folds. Primary pair count 87 across 70 acquisition and chemistry units. Standard errors condition on the same training releases, without independent refits.

| Training direction | Paired energy | Change ± SE | Above swap ± SE | Sign accuracy | Improvements / regressions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Singleton | .08534 | — | .00748 ±.00138 | .8621 | — |
| Normalized centroid | .09241 | +.00707 ±.00149 | .01454 ±.00211 | .8851 | 4 / 2 |
| Common bits | .09336 | +.00802 ±.00159 | .01550 ±.00224 | .8851 | 4 / 2 |
| Repeated labels | .09153 | +.00619 ±.00143 | .01367 ±.00201 | .8851 | 4 / 2 |
| Mass-local centroid exchange | .07787 | −.00748 ±.00138 | — | .9080 | 5 / 1 |

The three true-label additions have identical primary sign change +.0230 ±.0321 SE. Among held ambiguous pairs, singleton baseline .6341, centroid .6341, shared .6585, repeated .6585 and swapped .7317. Across all 128 pairs, corresponding sign results .7891, .8047, .8125, .8125 and .8516. Centroid versus singleton raises energy +.00738 ±.00146 SE. Greater alignment on average therefore coexists with little evidence of an ordinal advantage. Consistent relabeling improves margins, while even a mismatched control can flip some small-margin decisions in the favorable direction. The control changes labels conditional on carrier and source-declared multiplicity, preserving local mass with some equal-composition substitutions. Only the held contrasts are strictly same-formula. The kernel includes attenuated intact peaks as well as measured products and losses. No model from this role may transfer to a competition system or any protected evaluation.

Independent review traced physical custody in [39822](2026-12-12_discovery_multiplex-transfer.md), the assignment order, reciprocal matching and algebraic repeated-label equivalence. No cross-fold label flow identified. Conditioning on acquisition settings and precursor agreement would address another possible shortcut. 11.81 CPU-s, 1.63 GiB RSS, 1.16 GiB anonymous. Five exact folds used .63–1.49 CPU-s each.
