---
date: 2026-12-12
line: discovery
arm: observed-cooperative-cleavage
status: completed
result: "40251/50. Products affinity vs geometry .73878 vs .73717 (+.00160 simultaneous 95% [−.00455,.00776]) on 1,438 prospective, .51467 vs .51692 (−.00225 [−.01149,.00699]) on 845 historical. Removing geometry costs .01777/.03025, tied roles .73985/.51961."
topics: inverse, architecture, eval-protocol, dev-panels, formula-adduct, training-recipe
code: scripts/discovery/observed_event_direct.py, scripts/discovery/observed_cooperative_cleavage_grade.py
scratch: data/tmp/discovery_observed_event_20261212/cooperative_cleavage_issue/
---

## 2026-12-12 · Does joint chemistry distinguish close rivals after accounting for geometry?

Searches for cooperative-cleavage, 40107 and 39862 found [the complementary-role integral](2026-12-12_discovery_cooperative-cleavage.md), [40136/37 activation](2026-12-12_discovery_observed-conditional-cleavage.md), [39862 cross](2026-12-12_discovery_observed-cross.md) and [prior site propagation](2026-12-12_discovery_trajectory-site-context.md). 40137 found a substantial part of prospective transition gain under the simpler marginal. Here the independent geometry treatment carries that marginal and all site propagation. Affinity changes both rates on observed pairs and the payment for unobserved pairs.

Issue 40205 `72d84a2e5782c11747a0f2895637305b914bcae1b59154d225e09b5e81308e56` via observed_event_direct on full and products for both 845 historical and 1,438 prospective development owners. Before any label check reproduce factor and cross bitwise on all four projections against 40107 and cross independently against 39862. Preserve masked C3 and other omissions at zero. Use .85 members and .15 masked historical score and unweighted prospective. No protected roles or changes to the model. Primary products affinity vs geometry. Use the nine raw contrasts from cooperative_cleavage_issue, plus mark vs geometry and like vs geometry. Include affinity and geometry products − full for 24 simultaneous RR@25 comparisons per role. Estimate conditional NLL differences for formula, structure within formula and total over 33 simultaneous contrasts per policy and role. Use 8,192 family draws.

Measure products physical evidence and posterior preference over all same-formula isomers and the strongest symmetric competitor for each of the eleven pairs. Report 44 simultaneous isomer intervals per role over two scores × two selectors × eleven comparisons. Include formula competitors descriptively. Also describe isomers with equal K1 peak support but different K2, and isomers with both equal, per the [39802/03 support maps](2026-12-12_discovery_observed-internal-loss.md). Keep roles, direct assignments and candidate support identical. A difference in K2 peak support can reflect other chemistry besides central connectivity. Use frozen independent, no_span and local controls for removing pair affinity, learned central segment features and all propagation. Include multi-scan, low-literature, heavy, C2 NP and source cells.

The model author predicts .738/.518 for geometry and .743/.526 for affinity. I predict .736/.516 and .738/.518 on prospective/historical products. Expect ≥.003 physical preference gain on strongest symmetric isomers in at least one role, ≤.002 on all isomers, and a larger dependence on local geometry than latent role interaction. Expect mark without the matching integral to worsen total conditional NLL by .01/.03 vs affinity. The chief risks are additive features absorbing the pair interaction, tied latent roles and an opportunity penalty that changes confidence without distinguishing isomers.

Priority 2 mlq gpuscope 4 CPUs, 4 GiB host 6 device and 49s cap. Forecast 23–35 GPU-s and .008 CPU-h, RSS 3.5 GiB, 2.6 anonymous and 2.5 device reserved. 40107 with ten responses used 19.30 CPU-s and 3.26 GiB RSS, 2.18 anonymous and 1.69 device. Here nine responses with additional propagation, measured 40176 .344–.428s per 48 FIT steps. CPU fixtures 2 CPUs 3 GiB cap 33s .002 CPU-h .65 GiB anonymous vs .48 imports. Grades per role cpujob 2 CPUs 5 GiB 52s .007 CPU-h, RSS 3.4 anonymous 1.8 vs 40136/37 at 14.85–16.59 CPU-s, 2.96 RSS and 1.42 anonymous, adding authenticated K1/K2 masks from existing assignments, sparse rival reductions and bootstrap intervals. No fresh matching.

### 2026-12-12 · Signed physical issue

40226 [receipt](../../data/tmp/discovery_observed_event_20261212/cooperative_cleavage_issue/issue/receipt.json) `062186b345e290bbb20e36e397d2e67afeef3d022ba18e82996228614082f913`. 18.05 CPU-s in process, 14.34 in scope, 3.21 GiB RSS, 2.22 anonymous and 2.55 device reserved. Among 88,947 historical and 146,790 prospective shared placements independently batched, affinity differences ≤2.87e−6. The largest nominal difference was 1.12e−5 in like on prospective. Compare 40107 and 39862 at identical batching without tolerance. Resolve observed K1 and K2 coverage on the primary products competition only, using the signed physical projection. An equal-coverage cell counts only actual same-formula rivals, averages ties at 1e−5 within each owner and then averages over eligible owners. Each grade is consumer-only.

### 2026-12-12 · Joint rates and geometry under raw competition

40245 passed six fixtures including bitwise alignment of both controls, symmetric pair selection, half ties, owner weighting, support partitions and forbidden roles. [40251 prospective](../../data/tmp/discovery_observed_event_20261212/cooperative_cleavage_issue/prospective_grade.json) `04dcfb01dcd282ac51d7ac726a15d1e595db525d4e7cbe73f43c392cab60be92` and [40250 historical](../../data/tmp/discovery_observed_event_20261212/cooperative_cleavage_issue/history_grade.json) `1fdea6d0ca595aabd7ea19fbf2902b15d403c3a39efab7db7888081f659ef9fc` reproduced 40107 factor and cross plus 39862 cross exactly. Intervals below are simultaneous within the registered families on repeated development panels.

| RR@25 | Factor | Geometry | Affinity | Like | Mark | Independent | Local | No span |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prospective 1,438 products | .73053 | .73717 | .73878 | .73985 | .73865 | .72718 | .72100 | .73490 |
| Prospective full | .72672 | .73286 | .73401 | .73572 | .73442 | .72279 | .71572 | .73092 |
| Historical 845 products | .51193 | .51692 | .51467 | .51961 | .51730 | .50838 | .48442 | .51727 |
| Historical full | .50641 | .51865 | .51458 | .51976 | .51837 | .50701 | .48132 | .51742 |

| RR contrast | Prospective | Historical |
|---|---:|---:|
| Products affinity − geometry | +.00160 [−.00455,.00776] | −.00225 [−.01149,.00699] |
| Full affinity − geometry | +.00114 [−.00509,.00737] | −.00407 [−.01339,.00526] |
| Products geometry − factor | +.00665 [−.00171,.01500] | +.00500 [−.00883,.01882] |
| Products like − geometry | +.00268 [−.00278,.00813] | +.00269 [−.00733,.01271] |
| Products mark − geometry | +.00148 [−.00439,.00734] | +.00037 [−.00684,.00758] |
| Products affinity − independent | +.01160 [.00357,.01963] | +.00629 [−.00359,.01618] |
| Products affinity − local | +.01777 [.00416,.03139] | +.03025 [.01065,.04985] |
| Products affinity − no_span | +.00388 [−.00147,.00923] | −.00259 [−.00964,.00446] |
| Products affinity − cross | +.01443 [.00199,.02686] | +.01400 [−.00852,.03652] |

Affinity vs geometry on products recovered 14 first positions and lost 13 prospective. Only one recovery and no losses crossed formulas. History recovered 6 and lost 10 with two recoveries and zero losses across formulas. On full the first-place counts were 14/14 and 6/11. The primary prediction failed in history. Tied roles (like) had the largest point estimate in each cell, but the comparisons against geometry and affinity include zero. The separately trained geometry reader retained most of affinity's score. The learned interaction nevertheless changes the behavior of the fitted affinity reader. In particular, the independent control suppresses its pair term at fixed weights.

| Retained products NLL difference | Prospective 1,233 | Historical 519 |
|---|---:|---:|
| Affinity − geometry, formula | +.00103 [−.00272,.00479] | −.00409 [−.02152,.01334] |
| Structure given formula | −.00735 [−.02981,.01512] | −.01012 [−.05623,.03600] |
| Total | −.00631 [−.02876,.01614] | −.01421 [−.06209,.03367] |
| Affinity − mark, total | −.00333 [−.02570,.01903] | −.01761 [−.06068,.02545] |
| Affinity − local, total | −.11213 [−.18246,−.04180] | −.19663 [−.33882,−.05444] |
| Affinity − independent, total | −.02744 [−.06563,.01075] | −.02307 [−.10529,.05915] |
| Affinity − cross, total | −.10879 [−.19089,−.02669] | −.31720 [−.52574,−.10866] |

Full retained 1,226 and 517. Total affinity vs geometry NLL −.00622/−.00540. The mark penalty forecast was larger than observed. The largest change in the local ablation was structure given formula on products, −.10216 [−.16973,−.03458] and −.15486 [−.29955,−.01017]. These interventions can change hidden states outside the conditions encountered in training.

### 2026-12-12 · Isomers, support and sources

Use 1,227 prospective and 511 historical owners with 128,452 and 45,849 same-formula rivals, respectively. For physical preference subtract the previous log prices, for posterior use final log prices. The single strongest competitor maximizes the larger of the two conditional posterior probabilities. Selection is symmetric in the models compared but can differ among comparisons.

| Products preference, affinity − geometry | Prospective | Historical |
|---|---:|---:|
| Physical all isomers | +.00153 [−.00170,.00475] | +.00124 [−.00473,.00720] |
| Posterior all isomers | +.00021 [−.00071,.00112] | +.00173 [−.00161,.00508] |
| Physical strongest | +.00245 [−.02304,.02793] | −.00587 [−.04763,.03589] |
| Posterior strongest | +.00163 [−.01268,.01594] | −.01370 [−.03707,.00967] |

Neither role achieved the predicted ≥.003 strongest physical advantage. Affinity vs local improved physical preference on the strongest +.05094 [.00679,.09509] and +.06067 [−.01180,.13313]. Geometry vs factor moved it +.02201 and +.00978. Against all offered formula competitors (720 / 362 owners), physical formula preference moved .98455 → .98334 and .94445 → .94250 from geometry to affinity. Posterior formula preference moved .99574 → .99592 and .98647 → .98655.

| Products physical same-formula preference | Owners / pairs | Factor | Geometry | Affinity | Like |
|---|---:|---:|---:|---:|---:|
| Prospective different K1 | 1,220 / 121,862 | .97078 | .97271 | .97351 | .97365 |
| Equal K1, different K2 | 607 / 5,156 | .77361 | .78197 | .78629 | .78706 |
| Both equal | 420 / 1,434 | .57421 | .62482 | .60716 | .60715 |
| Historical different K1 | 503 / 41,987 | .92874 | .93018 | .93127 | .93509 |
| Equal K1, different K2 | 286 / 2,817 | .71262 | .73196 | .73487 | .73764 |
| Both equal | 226 / 1,045 | .54768 | .57140 | .58591 | .57589 |

Each physical pair occurs once. One owner may appear in several cells. Geometry improved the ability to rank alternatives with identical coverage on both panels. Affinity gave a further small same-direction change on equal K1 with differing K2, but inconsistent changes on both equal. Matching the measured peak masks leaves the molecular paths, relative intensity evidence and missed-ion opportunities free to differ.

| Products RR cell | n / retained | Factor | Geometry | Affinity | Like |
|---|---:|---:|---:|---:|---:|
| Enveda-180 | 700 / 651 | .82135 | .83654 | .83768 | .83991 |
| GNPS | 400 / 313 | .66550 | .66441 | .66735 | .66500 |
| MassBank | 300 / 232 | .61147 | .61041 | .61218 | .61514 |
| train_and_v13_clear | 1,367 / 1,168 | .73216 | .73928 | .74075 | .74206 |
| Prospective heavy_pmz | 87 / 69 | .67796 | .66130 | .66375 | .66931 |
| Prospective multiple | 1,228 / 1,094 | .76426 | .77330 | .77437 | .77547 |
| Prospective single | 210 / 139 | .53325 | .52591 | .53062 | .53158 |
| History heavy550_notwin | 79 / 70 | .59751 | .64597 | .65175 | .65511 |
| v13_C2_np | 381 / 318 | .52722 | .54019 | .53722 | .54107 |
| np250 | 99 / 93 | .65784 | .64298 | .64765 | .65736 |
| np_lowlit | 79 / 54 | .38562 | .42852 | .41100 | .40777 |
| History multiple | 620 / 378 | .45367 | .45477 | .45441 | .45953 |
| History single | 225 / 141 | .37468 | .38749 | .38136 | .38293 |

Descriptive cells are unweighted and overlapping. The historical heavy subgroup showed a much larger geometry improvement than prospective owners at precursor ≥550. These cells have different selection. 40251/50 consumed 17.13/18.43 CPU-s in process and 12.87/13.75 in scope, 2.96/2.88 GiB RSS, 1.37/1.25 anonymous. Hold 22,469,585 bytes of issues and grades. No promotion.
