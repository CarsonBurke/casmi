---
date: 2026-12-12
line: discovery
arm: selection-capture
status: running
result: unknown
topics: catalogue-prior, generation, np-chemistry, dev-panels
code: src/casmi/inverse/selection_capture.py, scripts/discovery/selection_capture*.py
scratch: data/tmp/discovery_selection_capture_20261212/
---

## 2026-12-12 · Which compositions should spend more on writing?

Records search for capture-recapture, unseen species, Good-Turing and source ascertainment found no independent registry intersection estimate. [Registry transfer](2026-11-28_ideate-prior_registry-transfer.md) tested known individual membership and found unstable H1 transfer. [38801](2026-12-12_discovery_rel-source-calibration.md) estimated missingness by source and reach. [39445](2026-12-12_discovery_rel-raw-k2.md) finds global equal odds cost 87 additional prospective indexed firsts. [39565](2026-12-12_discovery_selection-chemistry.md) finds historical reached answers have 94 written truths where 29 are predicted, prospective 17 where 30 are predicted. One way to allocate unknown probability selectively is [registry coincidence](../ideas/registry-coincidence.md).

Use all visible catalogue representatives, globally excluding masked physical and alias addresses as in [39398](2026-12-12_discovery_selection-prior.md). No role label, feedback, measured or masked key, new data or held chemistry model in the intervention. Among records absent from PubChem, count visible in COCONUT alone (a), LOTUS alone (b) and both (d) per composition. Under two independent collection opportunities, expected absent from both equals the product of expected singleton counts divided by the expected overlap. Pool one global overlap as the strength of the composition prior. With A and B the corresponding global single-list counts per global overlap, U = (ab + aB + bA)/(d+1). The numerator omits a global pseudo-count product, so unsupported formulas have no extra evidence. Shared public deposits and heterogeneous source coverage can bias this estimate. Compare the observable control U = a+b+d, and U = any COCONUT or LOTUS regardless of PubChem.

The visible reference Q is the equal public mass mixture of all, literature and NP addresses. Compare U/Q after normalizing U and Q separately over the entire visible inventory. Integrate equal probability of the original TRAIN reach law and this composition-shifted law. Add log[(1+U/Q)/2] only to priced written positions. This preserves the original likelihood, acquisition and coverage terms and the visible base model. Compare also adding the original extra abundance tilt and using the density ratio correction below. Primary is source-only U from overlap. No change at all to catalogue-only logits under the source-only policy.

Correct [39398](2026-12-12_discovery_selection-prior.md)'s interpretation. The existing per-address prior at equal precursor evidence is uniform before metadata and graph. Let n be the visible representative count and W the complete sum of exp(public) in the occupied formula. Test extra density log(Q/n), replacing aggregate public mass with log(Q/W), and replacing individual public terms with log(equal-measure address weight) − public, preserving the original writer calibration plus log(Q/W) for unknown addresses. These are exactly the three earlier interventions minus log n. Verify count cancellation on every active raw route. Prices after top-128 only, with the same alias-aware K2 free TRAIN reader and every zero. Seal before grade.

Predict 10–30k visible NP addresses lacking PubChem and 1–7k of these jointly captured. Forecast source-only writer +.002 historical, ±.001 prospective, >5 additional expected historical written answers among reached, ≤1 indexed first lost on 700 Enveda-180. Expect density +.004/−.001, aggregate public replacement −.003/−.006 and individual replacement below control by ≥.025. Historical .85/.15 and broad prospective, same writer-source calibration and conditional losses as 39565, 8,192 family draws simultaneous over all predeclared comparisons separately within population. This is a repeated development read. No private or protected populations, no submission.

One linear pass over ~90M flags plus the authenticated public intervention, no chemistry inference. Tests, issuance and grade CPU .013 CPU-h total estimate, .005 minimum (source authentication, sparse counting, grade). Costs via cpujob, 2 CPUs 4 GiB cap, expected 1.1 GiB anonymous and 2.1 GiB mapped vs .6 and 1.3 minimum, 38s issuance and 49s grading limits. No GPU. Fitted parameters from the public matched diagnostic are permanently unused.
