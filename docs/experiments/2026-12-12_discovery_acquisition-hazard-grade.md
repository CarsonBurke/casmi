---
date: 2026-12-12
line: discovery
arm: acquisition-hazard-grade
status: completed
result: "39667–68 scan vs repeat +.00314 [+.00114,+.00514] supplied 18,038, +.00446 [−.00792,+.01685] historical 845. Scan vs pooled +.00024/+.00130. Dominant regime changes within 92%/70% of multiscan owners."
topics: inverse, architecture, eval-protocol, dev-panels
code: scripts/discovery/event_grade.py, scripts/discovery/acquisition_hazard_grade.py
scratch: data/tmp/discovery_event_grade_20261212/acquisition_hazard/
---

## 2026-12-12 · Does the reader use which acquisition produced each fragment?

Search for acquisition-hazard and scan-count found [the 39644 training protocol](2026-12-12_discovery_acquisition-hazard.md), [the mechanism](../ideas/acquisition-hazard.md) and previous scan weighting experiments. Use the locked [event judge](../../scripts/discovery/event_grade.py) on both 39658 issued menus and compare the [39313–14 repeat reference](2026-12-12_discovery_yield-grade.md). Primary scan vs repeat, specificity scan vs bundle, pooled and scan-specific vs metadata, fixed uniform erasure and source-offset training as registered. Predict .752 scan vs .746 bundle on supplied, .786 joint, historical joint .55, multi-scan gain .017 over repeat and near zero single. Test whether polarity, carrier or recorded energy changes within owner strengthen any scan−bundle advantage. Single represented scan is a negative control for direct use of scan identity. Separately trained weights can still differ there. No protected data, scoring refit or promotion.

Primary grades 2 CPUs 4 GiB cap 53s per role through cpujob. Predict 13–22 CPU-s each, 3.1 GiB mapped RSS vs 39589/90 13–14s and 1.1–1.3 GiB anonymous. Supplementary reissue, scan condition and fixture diagnostics 2 CPUs 4 GiB 46s per role, 3 GiB 34s fixtures. Predict 9–15 CPU-s, 2.4 GiB RSS and 1.1 anonymous for diagnostics vs 39649/50 10–11s, 5–7s and .55 GiB anonymous fixtures vs .45 GiB imports. Read only signed labels and spectra on exposed offered lists. No new persistent arrays.

### 2026-12-12 · 39667/68 and scope of follow-up

Both [supplied](../../data/tmp/discovery_event_grade_20261212/acquisition_hazard/receiver/grade.json) 51e119ec74c83f26eb532b565477b7cf026938a8a2532451f5d46a3a5010f586 and [historical](../../data/tmp/discovery_event_grade_20261212/acquisition_hazard/historical/grade.json) 198b575ce070b71602126084156d2a02a33487ba4838fd1493f111ac2e27cbc7 grade receipts verify original menus, outside odds and corrections at both offsets. Primary scan−repeat +.003141 simultaneous 95% [+.001139,+.005142] on supplied, +.004464 [−.007919,+.016847] on historical. Scan−bundle +.000243 [−.001206,+.001691] and +.001298 [−.007229,+.009825]. The +.010 supplied forecast exceeds these bounds. Historical uses fixed .85 member / .15 masked C3 for the primary metric. Subgroups and NLL average by owner. Costs 15.06/12.77 CPU-s, 2.96/2.46 GiB RSS and 1.20/1.08 GiB anonymous.

For specificity, measure differences of scan−bundle RR25 and NLL across single vs multiple scans, changes in polarity, carrier, recorded energy with carrier fixed, and differences in retained precursor depletion. On same-carrier measurements with energy reported throughout, compare a visible precursor at low energy and none at high energy against a visible precursor at both extremes. Use the mean of reported energy steps, and |loss| < .03 Da as in the model. Keep zero-energy readings distinct from missing entries. These are diagnostics on retained ions only. Compare uniform erasure at the scan weights. Use within-family clustered uncertainty across interactions if both groups have at least twenty families.

Read only the signed selector weights on CPU. Reproduce BF16 input features and inspect probabilities with FP32 linear layers. Measure within-owner variation by total variation distance to the mean regime probabilities weighted by retained ion count. Replace one context block at a time by the next represented scan's values, retaining duplicate fields for carrier/polarity, energy and precursor information in their own groups. Values recombine correlated inputs. This tests selector sensitivity and cannot identify a causal response to a physical manipulation. Predict within-owner total variation below .10 on average, with a stronger response on mixed carriers. No new candidate prices.

### 2026-12-12 · 39718 and 39720/22, scan conditions and response

| Reader | Supplied RR25 | Joint | Historical RR25 | Joint | NLL supplied | NLL historical |
|---|---:|---:|---:|---:|---:|---:|
| Repeat | .741944 | .778920 | .267572 | .537477 | 1.1142 | 4.4337 |
| Metadata only | .744196 | .780968 | .273461 | .543237 | 1.0975 | 4.3239 |
| Bundle | .744842 | .780469 | .270738 | .548820 | 1.0955 | 4.2244 |
| Scan | .745085 | .780783 | .272036 | .546496 | 1.0922 | 4.2624 |
| Public-trained | .743766 | .781016 | .267022 | .545144 | 1.1015 | 4.2917 |
| Uniform mixture at scan weights | .741268 | | .272182 | | 1.1178 | 4.8007 |

Scan rescued 286 firsts at a cost of 218 supplied, 19 vs 8 historical. Same K1 peak coverage AUC Δ+.00311 [+.00027,+.00595] and −.00560 [−.01623,+.00504]. Exact aliases Δ−.00039 and −.01136. Joint vs repeat RR25 Δ+.00186 [+.00007,+.00366] supplied and +.00902 [−.00387,+.02190] historical. Historical joint improvement +.00766 on heavy, +.01460 np250, +.01104 masked C3. Joint vs bundle +.00031 [−.00107,+.00170] supplied, −.00232 [−.01260,+.00795] historical. Scan reduced NLL vs repeat by .02208 [.01542,.02875] and .17132 [.01465,.32799]. Versus bundle, NLL changed −.00338 [−.00714,+.00038] and +.03795 [−.07197,+.14787]. These are simultaneous 95% family bands across the registered contrasts per role and metric.

[Scan diagnostic](../../scripts/discovery/acquisition_hazard_grade.py) 2bd0f5bb uses 105,827/106,004 supplied and all 2,053 historical scans represented in the original 96 ions. It reopens the signed grades and checks the prior 39313–14 repeat. Peak numerical difference .01246/.00110, no resulting top-25 order or answer rank changed. For the scan selector it reads the scan model on CPU and uses the selector alone. TV is mean within-owner total variation to the retained-ion weighted regime mean. The mode change column is the fraction of owners whose most probable regime differs across scans.

| Retained observations | Owners | Scan−repeat | Scan−bundle | TV | Mode changes |
|---|---:|---:|---:|---:|---:|
| Supplied single | 506 | +.00180 | −.00036 | .000 | .000 |
| Supplied multi | 17,532 | +.00318 | +.00026 | .387 | .923 |
| Mixed polarity | 6,270 | +.00323 | +.00159 | .476 | .990 |
| Mixed carrier | 6,978 | +.00308 | +.00167 | .463 | .976 |
| One carrier, energy changes | 9,954 | +.00350 | −.00048 | .351 | .924 |
| Of these, precursor depleted | 9,370 | +.00327 | −.00078 | .359 | .943 |
| Of these, precursor retained | 296 | +.01092 | +.01075 | .181 | .449 |
| Historical single | 225 | −.00806 | −.00301 | .000 | .000 |
| Historical multi | 620 | +.00939 | +.00118 | .278 | .695 |
| Mixed polarity | 206 | +.02054 | +.00492 | .336 | .816 |
| Mixed carrier | 289 | +.01736 | +.00068 | .297 | .737 |
| One carrier, energy changes | 260 | +.00391 | +.00250 | .321 | .819 |
| Of these, precursor depleted | 186 | +.00631 | +.00353 | .370 | .941 |
| Of these, precursor retained | 27 | −.00191 | −.00642 | .114 | .296 |

The selector changes far more than predicted. Across multiscan owners, substituting the next scan's energy features changes probabilities by .398/.347 mean TV, measured ion summaries .153/.129, carrier and polarity .089/.173. With fixed carrier and varying energy the energy-block change alone is .484/.529. These blocks interact. The energy block includes precursor-normalized energy, and equal mean energy can still have different step counts or dispersion. Seven supplied owners lost scans at the 96-ion cap. No precursor detected among retained peaks does not establish its absence in the original measurement.

The scan−bundle RR difference for multi minus single is +.00062 [−.01051,+.01176] supplied and +.00419 [−.01287,+.02125] historical. All five RR interaction bands include zero on both roles. Supplied multi minus single NLL interaction −.06819 [−.11694,−.01944] chiefly reflects higher single-scan loss vs bundle (+.06290) with a small multi-scan reduction (−.00529). Historical +.03170 [−.21639,+.27980]. Resampling shared families and recomputing both group means, simultaneous across the five interactions per metric. Changed top choices vs bundle even on 59/506 supplied and 30/225 historical singles demonstrate a separate effect of refitting. The [raw 39687–88 comparison](2026-12-12_discovery_observed-acquisition.md) also measured singleton turnover, with eight net historical firsts lost across formulas. A fixed-weight test that replaces each scan's probabilities with their owner mean would isolate the benefit from assigning specific ions to these varying regimes. The existing results support better conditional likelihood than repeat and leave this assignment question open.

[Fixtures](../../tests/test_discovery_acquisition_hazard_grade.py) 39716 had an incorrect expectation for a tie at 25/50. Correcting the expected argmax gave 9/9 in 3.90s, .51 GiB anonymous. Diagnostics used 10.65/9.95 CPU-s, 1.48/2.43 GiB RSS, 1.00/1.05 GiB anonymous.
