---
date: 2026-12-12
line: discovery
arm: selection-capture
status: completed
result: "39643 registry overlap writer shifts −.00085 historical and +.00033 prospective. Corrected compositional density improves .49273→.50104 and .72018→.72100, historical heavy +.03897, prospective NP +.01481."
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

### 2026-12-12 · Source intersection is highly asymmetric

39627 three synthetic tests passed. [39631](../../data/tmp/discovery_selection_capture_20261212/receipt.json) 711ab51f sealed all effects. 12,311 visible NP addresses absent from PubChem across 8,603 formulas. Among these, 11,117 COCONUT only, 52 LOTUS only and 1,142 both. A nearly nested view, with 95.6% of this LOTUS subset also in COCONUT. Under the prescribed model U sums to 982.18 with positive mass across 7,968 formulas. Strong dependence makes this highly uncertain. 7.42 CPU-s, 1.50 GiB RSS and .75 anonymous. Before grade, additionally count owners with any retained written composition supported by one of the 52 rare single-list observations and read the primary contrast excluding them.

### 2026-12-12 · Composition reliability is stronger than two-source prediction of missingness

[39643](../../data/tmp/discovery_selection_capture_20261212/grade.json) grade e8278033 took 9.79 CPU-s, 1.60 GiB RSS and .84 anonymous. 16,493 of 107,147 written positions historical and 14,833 of 175,247 prospective have any positive local U. None of the 52 rare single-list observations supported an offered written key's composition. Over 1,644,550 active routes the address-count cancellation holds to 7.2e−15 nats. Table is with the same free TRAIN writer in every arm. Intervals simultaneous 95% over all comparisons to control in the respective population. Historical .85/.15, prospective empirical. Counts in the last column are sums of predicted probabilities of a written truth over 613/1,250 reached, where respective outcomes are 94 and 17.

| Intervention | Historical | Δ interval | Prospective | Δ interval | Predicted written |
|---|---:|---|---:|---|---|
| Existing | .49273 | — | .72018 | — | 29.08 / 29.50 |
| Overlap | .49189 | [−.00203,.00034] | .72051 | [−.00007,.00074] | 23.94 / 21.12 |
| Non-PubChem NP count | .49062 | [−.00540,.00119] | .72036 | [−.00033,.00069] | 25.10 / 21.87 |
| All NP count | .49193 | [−.00184,.00023] | .72041 | [−.00015,.00061] | 26.82 / 25.26 |
| Extra abundance | .50109 | [−.00034,.01706] | .71867 | [−.00528,.00226] | 28.10 / 31.06 |
| **Corrected density** | **.50104** | [−.00013,.01674] | **.72100** | [−.00158,.00322] | 27.93 / 29.59 |
| Replace aggregate public | .49370 | [−.00394,.00588] | .71836 | [−.00477,.00115] | 28.44 / 29.63 |
| Replace individual public | .46149 | [−.05113,−.01134] | .67449 | [−.06036,−.03101] | 33.63 / 49.33 |
| Extra abundance and overlap | .50028 | [−.00121,.01630] | .71934 | [−.00450,.00283] | 23.30 / 22.45 |
| Corrected density and overlap | .50015 | [−.00109,.01592] | .72130 | [−.00130,.00356] | 23.14 / 21.23 |

The overlap model's main effect is to downweight unknowns almost everywhere. Written-truth binary NLL .559→.631 historical, .058→.055 prospective. Asymmetric overlap, absent coverage and historical masking each challenge this prior shift.

The evidence-backed candidate for a *separate* gate test is D = log[1 + (90445889/3761895) L/n + (90445889/458377) NP/n] with L published addresses and NP occupied COCONUT or LOTUS addresses. It rewards density and does not put a second size factor on each isomer. This is extra evidence in addition to individual metadata and can still duplicate their information. Catalogue-only .48120→.48862 and .71807→.71886. Reached writer formula NLL .578→.450 and .145→.140. Writer top corrections/spoils 7/2 historical, 3/2 prospective. Historical heavy +.03897 (2/0), C2 NP +.01478 (5/0), C2 non-NP −.00667 (0/2), np250 +.01872 (3/0), tims +.00131, other +.01518, masked +.00015. Prospective tims +.00069, NP examples +.01481 (1/0), Enveda-180 −.00007, unindexed .00000, GNPS +.00062, MassBank +.00141. This result was secondary on reused data.
