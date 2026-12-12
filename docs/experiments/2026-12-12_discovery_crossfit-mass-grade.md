---
date: 2026-12-12
line: discovery
arm: crossfit-mass-grade
status: completed
result: "39872 exposed TRAIN 18,038 supplied-formula RR@25. Structure .576972, uniform .572922, leaders .565577, uncertainty .567240, stratified .563319. Leaders −.007345 [−.012889,−.001801] vs uniform, −.041696 on 1,163 additional head answers."
topics: inverse, eval-protocol, training-recipe
code: scripts/discovery/crossfit_mass_grade.py, tests/test_discovery_crossfit_mass_grade.py
scratch: data/tmp/discovery_crossfit_mass_20261212/grade/
---

## 2026-12-12 · Do held-family rivals improve full-list placement?

Records search for 38350, 38360, 38364 and 39573 located the [original inverse](2026-12-12_discovery_adaptive-fit.md), [control tape](2026-12-12_discovery_adaptive-issue.md), [development result](2026-12-12_discovery_adaptive-grade.md) and [direct-only proposals](2026-12-12_discovery_fit-structure.md). [38318](2026-12-12_discovery_risk.md) found ordinary draws supply less than 1% of the strongest-rival gradient on paid wide lists. [38350](2026-12-12_discovery_adaptive-fit.md) replayed prices discovered among existing draws. [Crossfit catalogue mass](../ideas/crossfit-catalogue-mass.md) supplies competitors from the complete physical inventory, drawn by a different family-excluded model.

Predict RR@25 .577 uniform, .584 leaders, .585 uncertainty against the archived .576972 Structure. Expect the largest leaders minus uniform gains above 10,000 candidates (+.014). Expect uncertainty minus leaders below .003 in magnitude, because keeping eight high-mass competitors in view should already lower residual variance. Risk of sign reversal comes from teaching the network to suppress unmeasured candidates that strongly resemble future answers or to recognize quirks of one search policy. Predict 52–64 matched pairs with both correct directions and 26–33 with both sole first, against 57 and 27 of 169 for Structure.

Use the [signed issue](2026-12-12_discovery_crossfit-mass-issue.md) and archived 38360 Structure row, on all 18,038 TRAIN development owners with supplied formula. Include 446 inventory misses at zero. Validate the Structure top 25 physical IDs and corresponding tie counts against 38364. Primary contrasts are all six pairwise differences with two-sided simultaneous 95% intervals over the six RR@25 effects using the same 4,096 family-cluster draws. Report first and paid credit with corresponding bands. Uniform vs Structure measures a draw change. Leaders vs uniform tests persistent high-priced alternatives. Uncertainty vs leaders isolates the residual variance correction. No board estimate, promotion, new panel, model selection or reserve access.

Report contact with archived negatives, new uniform negatives, exact head entries, and the ancestor proposals. Include ranking changes on exposed answers and on complete non-contact subsets without omitting any owners from the main result. These are descriptive, conditional on exposure, with per-subset simultaneous contrasts. Additional diagnostics include width bands, exact matches, close alternatives, 438 reciprocal pairs and 169 acquisition-matched pairs checked against the independent raw-score verifier. Pairwise improvement alone does not establish an ordering gain.

### Cost forecast

CPU only via cpujob, one CPU, 3 GiB, 24s fixtures. Predict .0015 CPU-h and 1 GiB RSS against .43 GiB and 1.5s for imports. Full grade via cpujob one CPU, 5 GiB, 37s at 38420's 6.7s and 38693's 9.5s plus ancestry and exposure accounting. Predict 10–19 CPU-s (.0053 CPU-h), 1.8 GiB RSS and 1.0 GiB anonymous. Minimum one authentication per tape, four complete ranking reads and local cluster calculations, ~6 CPU-s and .65 GiB anonymous for bounded arrays. Retain only top-25 positions, count matrices and receipts.

### 2026-12-12 · Exposure and transfer diagnosis before issue

For each indexed answer with a competitor, inspect its raw score margin over the highest-priced wrong candidate. Reuse the retained order to locate the winner or second candidate exactly. Report leader minus uniform RR and margin shifts among answers that were unlabelled head negatives vs those that were not. Also compare within compositions containing both exposure states by weighting each formula's difference by its exposed count. Repeat after excluding overlap with fresh uniform draws. Predict an adverse margin shift on exposed answers compared with others, and a larger RR gain on wide compositions than on small ones. These exposure contrasts are descriptive. Training can change the scale of every logit, and chemically selected head matches differ from other answers before training.

### 2026-12-12 · Fourth contrast before issue

Include a fourth trained model, stratified. Allocate eight projected slots across the leading 31 candidate identities. Predict .582 against .584 for fixed leaders, with some attenuation on the strongest rival and possible improvement when a model's omitted alternatives matter. Compare all ten pairwise differences of the five models, using 4,096 shared family bootstrap draws with simultaneous coverage across the ten per metric. Include the leading 31 any-pass exposure mask. Preserve the other diagnostics including leader vs uniform within composition. Additional 353 MB price row, unchanged CPU grants and time limits. Forecast 12–21 CPU-s (.006 CPU-h), 1.8 GiB RSS, .9 GiB anonymous vs 6–8 CPU-s and .65 GiB minimum.

### 2026-12-12 · Grading conventions and initial fixtures

39730 passed all 12 four-arm issuer and grader fixtures in 2.78 pytest seconds at .48 GB sampled anonymous. In light of [39757](2026-12-12_discovery_crossfit-mass-audit.md), count additional head or prefix exposure only for active groups with more than 32 eligible alternatives. All smaller inventories already receive the exact denominator from the shared draw. Bind the exact proposal receipt to both scripts. Repeat the CPU fixtures on the same grants.
