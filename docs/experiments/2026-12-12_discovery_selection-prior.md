---
date: 2026-12-12
line: discovery
arm: selection-prior
status: completed
result: "39398 equal public population mass K2+writer .49273→.50109 historical (+.00836 simultaneous [.00031,.01641]), heavy +.0394, prospective .72018→.71867 (−.00151 [−.00507,.00205])."
topics: catalogue-prior, np-chemistry, formula-adduct, generation, dev-panels
code: scripts/discovery/selection_prior.py, scripts/discovery/selection_prior_grade.py
scratch: data/tmp/discovery_selection_prior_20261212/
---

## 2026-12-12 · A molecular sample against the formula-uniform prior

Search for formula-census, acquisition selection, nominal-mass density, prior transfer and physical-sample returned [registry odds](../ideas/formula-local-prior.md), [fixed-shelf controls](2026-11-28_ideate-prior_fixed-shelf.md) and [39283/84](2026-12-12_discovery_observed-path-mass.md). The earlier +.00748 equal-class W1 estimate and its −.03309 H1 reversal were within-formula tests on nominated structures. Under [39213/14](2026-12-12_discovery_observed-path.md) two-boundary pricing improves historical within-formula NLL but worsens cross-formula pricing by 140 nats. Singleton market positions can outweigh populated formulas.

[Population selection](../ideas/source-population-selection.md) starts from the first principle that the analyte is one structure selected from a population. Recorded spectra, publications and registrations are separate observations of that selection. No fitting in this experiment. Use the candidate-only public inventory, all 264 historical withdrawals removed before any counts, on both exposed menus. Count each representative once. Use equal total mass across three nested public measures, uniform visible representative, any literature and COCONUT or LOTUS. For each formula let q be the sum of its three masses. Add log q to existing log odds (primary). This is the tilt that a uniform formula reference needs to describe a specimen with the same prior class mix before the other evidence. Apply it equally to visible and newly written structures under the same formula. Under complete public-channel replacement subtract the existing mean public odds over *all* eligible formula members, retaining old relative odds within a formula. As standalone chemical controls use log visible count, log one plus NP count, and log one plus paper count. As an alternative replace the public channel for each visible position by its sample class odds. An unwritten structure receives the corresponding average formula term, retaining its preexisting writer prior. A composition with no eligible structure receives one uniform unknown representative. No query, spectrum, domain or candidate label sets these odds.

Freeze all prices before opening both supplied sets of prior decisions. Compare to K2 independent alone (.718066 prospective and .481198 historical) and the same K2 with [free writer](2026-12-12_discovery_rel-raw-k2.md) at its TRAIN rate. Same 128+128 support with deduplicated aliases and no answer injection. Primary is the tilted writer. Predict .724 prospective and .505 historical vs .720/.493 control. Predict historical heavy ≥550 +.03 and Enveda-180 within .005. Composition-only terms cannot change conditional isomer order except by ties. Full per-entry replacement probably costs .02 or more overall by destroying the synonym signal, with greater challenge for natural C3. Charge 26 prospective empty menus, 89 natural absences and 238 historical masked. Paired 8,192 draws and simultaneous intervals over all contrasts by role. Outcome decomposition before and after structure writing, and no claims about the public leaderboard, private panels or retrained search.

Fixtures and issuance via 2 CPUs 4 GiB anon, .006 CPU-h expected, floor .002 to import and verify signed raw and public prices. Expected 1.3 GiB anonymous, 3.1 mapped vs .65 and 1.4 minimum. Both grade reports and alias checks under cpujob 2 CPUs, 4 GiB, .008 CPU-h expected vs .002, 1.4 anon, 2.8 mapped vs .65 and 1.2 minimum. Store only input and output fingerprints, selected formula statistics and grades. No GPU.

### 2026-12-12 · One formula shift per occupied public population

39387 five passing tests for eligibility, overlap, replacement conservation and corruption. [39392](../../data/tmp/discovery_selection_prior_20261212/receipt.json) signed 215,243 historical and 355,827 prospective valid decisions, 16,602 represented formulas and all twelve comparisons before reshuffling. Global census 90,445,889 visible representatives, 3,761,895 with PubChem literature references, 458,377 in COCONUT or LOTUS. The latter differs from 39360's nonradical source axis. Four exceptional alias addresses and all historical withdrawals remain excluded before every count. Twenty-one older withdrawn positions in the prospective control remain denominators without reading their individual public term for any intervention, none in history. 5.05 CPU-s, 1.57 GiB mapped and .68 anonymous. [39398](../../data/tmp/discovery_selection_prior_20261212/grade.json) reverified all signed prices before opening 39334, 7.51 CPU-s, 1.60 GiB mapped and .71 anonymous.

| Prior | 845 historical catalogue | With writer | 1,438 prospective catalogue | With writer |
|---|---:|---:|---:|---:|
| Existing | .48120 | .49273 | .71807 | .72018 |
| Equal public population masses | .48870 | .50109 | .71693 | .71867 |
| Formula size | .47961 | .49148 | .71634 | .71840 |
| Paper support +1 | .48342 | .49533 | .71765 | .71945 |
| NP support +1 | .48567 | .49783 | .71760 | .71972 |
| Replace formula mass | .48111 | .49321 | .71519 | .71708 |
| Replace individual prior | .44782 | .46000 | .67350 | .67237 |

The primary equal-mass update adds log(n + 24.044 n_paper + 197.318 n_np) to every structure under the formula, including proposals. These coefficients are ratios of public counts. The historical .85/.15 change +.00836 has 8,192-draw simultaneous family interval [.00031,.01641]. Prospective −.00151 [−.00507,.00205]. Catalogue-only +.00751 [−.00065,.01567], −.00114 [−.00457,.00229]. Differences survive all fourteen scores within each arm group and broad coverage remains identical. Lack of NP support is not an exclusion.

| With writer | n | RR change | Same-cell simultaneous 95% | Firsts won/lost | Formula NLL, reached |
|---|---:|---:|---:|---:|---:|
| Historical, unweighted | 845 | +.0071 | [.0004,.0138] | 6/1 | .578→.472 |
| C1 | 48 | +.0301 | [−.0063,.0665] | 2/0 | .896→.572 |
| C2 NP | 381 | +.0137 | [−.0002,.0277] | 4/0 | .915→.756 |
| np250 | 99 | +.0131 | [−.0072,.0333] | 2/0 | .612→.502 |
| np_lowlit | 79 | +.0047 | [−.0028,.0123] | 0/0 | .707→.734 |
| np_highlit | 349 | +.0180 | [.0017,.0345] | 6/0 | .948→.732 |
| heavy550_notwin | 79 | +.0394 | [.0017,.0772] | 1/0 | 1.682→.999 |
| pub | 234 | +.0144 | [−.0030,.0319] | 3/0 | 1.107→.923 |
| e180 | 300 | −.0026 | [−.0086,.0034] | 0/1 | .070→.077 |
| masked C3 | 238 | +.0002 | [−.0004,.0007] | 0/0 | .072→.050 |
| Prospective | 1,438 | −.0015 | [−.0051,.0021] | 3/7 | .145→.165 |
| train+v13 clear | 1,367 | −.0020 | [−.0057,.0016] | 2/7 | .109→.138 |
| timsTOF | 738 | +.0002 | [−.0024,.0027] | 1/1 | .047→.036 |
| Enveda NP | 38 | +.0163 | [−.0169,.0494] | 1/0 | .716→.483 |
| Enveda-180 | 700 | −.0007 | [−.0023,.0009] | 0/1 | .009→.011 |
| GNPS | 400 | −.0022 | [−.0106,.0063] | 1/3 | .307→.311 |
| MassBank | 300 | −.0048 | [−.0156,.0061] | 1/3 | .224→.353 |
| unindexed | 89 | .0000 | [.0000,.0000] | 0/0 | .313→.839 |

The exposure is most useful on heavy and high-literature historical chemistry. Five of the six historical first reversals live outside the older panel's training-contact designation. The original per-entry signal matters even within a single formula. The untouched formula law is safer on the broader exposed acquisitions. Formula odds alone cannot affect same-composition isomer order or tell two equally unregistered isomers apart. The support estimate uses complete physical groups here, before opening labels, but pricing came after the 128-slot gate. This experiment does not establish the effect of a changed gate or transfer to the board.

### 2026-12-12 · Count ratio precision

The reported literature multiplier rounds to 24.043 (90,445,889/3,761,895). All software used the exact ratio.

### 2026-12-12 · Interpretation correction after tracing precursor normalization

The earlier prediction assumed a uniform formula reference. In [enumerate_routes](../../src/casmi/inverse/observed_search.py) the precursor law already includes the visible address count. [prices](../../scripts/discovery/observed_early_rank.py) subtracts log visible while expanding each route, yielding the same pre-metadata, pre-graph prior per visible address at equal precursor likelihood. Thus the measured 39398 tilt imposes **extra formula abundance** on the model. The 39398 formula and individual replacements also carry an extra log n. The numbers and the held supports are unchanged. Removing log n from those three interventions is registered separately [here](2026-12-12_discovery_selection-capture.md).
