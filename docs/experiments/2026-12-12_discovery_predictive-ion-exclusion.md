---
date: 2026-12-12
line: discovery
arm: predictive-ion-exclusion
status: completed
result: "41259/61/63/64 Duplex external predictive + list vs 40469 845 +.00053 simultaneous95 [−.02426,.02532], 1438 +.01193 [.00241,.02145]. Retained DB isomer NLL −.14061/−.10378. Predictive vs list alone +.00105/+.00022."
topics: architecture, inverse, neural-ranker, dev-panels
code: scripts/discovery/predictive_ion*.py, src/casmi/inverse/predictive_ion.py
scratch: data/tmp/discovery_predictive_ion_20261212/
---

## 2026-12-12 · Measure a peak against the competition before it spoke

Search leave-one-peak (no match), peakdiff, competitive. [IsoDiff](2026-12-06_isodiff_v3-fwd6v2-peakdiff.md) uses per-rival peak differences. [41057/63](2026-12-12_discovery_peak-duplex.md) measured +.00550 H / +.00102 P on Duplex external with a learned directional allocation and count terms on fixed chemistry. [41187](2026-12-12_discovery_physical-list-calibration.md) improved prospective +.01272 and lowered retained structure NLL on both, with historical −.00363 and historical N-free O≥4 −.02165 even with full list calibration. The changed physical trajectory is entangled with that intervention. Test [predictive ion exclusion](../ideas/predictive-ion-exclusion.md) while protecting an unmodified 40469 trajectory.

h = direct ion log likelihood contribution including its share of the opportunity penalty with fixed scan normalization. q = scalar posterior inside the formula, q_minus = normalize(q exp(−h)). Compute D = h + log E_q exp(−h), exactly log(q/q_minus) in the scalar model excluding only that direct contribution. The peak can still influence retrieval, transition pairs and intensity reliability. Hold them fixed. Distinguish high-leverage corroboration from a signal opposing the independently supported assignment. Contrast inclusive D = h − log E_q exp(h), where the normalized candidate weighting already contains h. Learn separate functions of the leverage, posterior movement, and matched acquisition context with zero correction at no contrast. Use the whole observed menu in the loss. Fit in parallel with scalar chemistry and full 41187-style calibration. Each receives its own gradient only. The correction learns against pre-update predictions on each pass, a coupled learning trajectory, with family-held proposals and statistics identical to 41148. Neither 40783 nor 41187 trained FIT predictions are features. Test scalar replay explicitly.

Primary predictive plus list head vs 41019 external. Forecast +.006 H / +.013 P and +.003 H / +.002 P vs same-trajectory list. Controls list alone, predictive without list, inclusive plus list, all independently learned. Include DB, fixed formula DB and C/W-preserving external, reused 845/1438 exactly as 41217/18. Add paired external predictive vs inclusive, solo and list. Simultaneous bands on 15 contrasts per panel, retained structure NLL, oxygen-rich, C2 NP and E180 descriptive. Exposed diagnostic only. No promotion.

Budget plan CPUjob 1 CPU 2G 24s, .002 CPU-h / 1.2 GiB RSS vs imports .001/.6. Fixtures 1 CPU 2G 24s same estimate. Profile 96 steps gpuscope 4 CPUs, 4G, 26 GiB device 49s, estimate .008 CPU-h, 3.0 GiB RSS 2.4 anonymous, 22 GiB allocated vs base 21.54 and live ion tensors 1.57M × 8 basis × 2 bytes per arm. 21–31 GPU-s incl prior verified loads 15.2–18.8s and measured base .45s per 48-step window, analytic floor just above 41171 since only one replay with all estimates. Lock full cost after profile.

### 2026-12-12 · Pre-profile review

41236 fixture originally asserted gradient storage must be absent. A fused multi-head multiplication writes exact zeros for its inactive columns. 41240 fixed the assertion to test nonzero sensitivity and passed four fixtures. 41237 plan, 41241 profile cancelled before start to synchronize the three independent sensor initializations following review. Repeat plan and fixture budgets as above. The conditional distribution with one direct factor removed also retains messages from the mark into other peak rates via path_primary.Reader.primary. The test manipulates the single direct factor only, with all other outputs held fixed. If the concurrent scalar differs numerically from 40469 at the end of training, report that explicitly and restore original 40469 scalar parameters for all held arms before issuance.

### 2026-12-12 · 41247/48/49 locked plan, fixtures and throughput

Plan 04d290ce, sources f6aea148, four fixtures passed. Profile 19.19s, 31.50 scope CPU-s, 3.05 GiB RSS / 2.19 anonymous, 21.53 allocated and 22.10 GiB reserved. 16.82s staging, 48 warm steps .50083s, only .053s beyond the previous single head. Full 2,216 steps measured floor 23.1s + 16.8s loading plus 1.3 graph setup. Predict 45–55 GPU-s with isolated parent signing, .020 CPU-h, 3.2 GiB RSS / 2.85 anonymous. 4 CPUs 4G 24 GiB gpuscope 74s. Issue 3 CPUs 4G 5 GiB device 39s, about 12–20 GPU-s, .006 CPU-h, 3.2 GiB RSS / 2.5 anonymous vs 41210 11s loading and scoring three nets at 2.43 anonymous, 1.99 GiB reserved. Per 128 × 128 × 96 factors 6 MiB, step activation ~150 MiB. Restore archived scalar physically, require perfect replay and use only learned residuals on its signed FP64 outputs. Grade 2 CPUs 4G 33s per panel, .005 CPU-h, 2.6 GiB RSS and 1.1 anonymous vs 41217/18 measured 6.82/3.66 CPU-s within scope and .88/.92 anonymous.

### 2026-12-12 · The whole-list correction accounts for most of the prospective gain

[41259](../../data/tmp/discovery_predictive_ion_20261212/fit/fit.json) cc8bfb65, 49,506 parameters. 38.88s incl 14.62 staging, 24.17s learning, 56.38 scope CPU-s, 3.00 GiB worker RSS / 4.04 parent including preflight, 2.90 anonymous, 21.54 allocated / 22.10 reserved. Final pass NLL scalar .65671, list .60030, predictive .59992, inclusive .60013, solo .65528. The scalar followed the original objective with gradients isolated, but it did **not** reproduce the original training trajectory bitwise. Final calibration .55716/.38570 vs .55633/.38754. 46 tensors differed, largest absolute change .293 in observation.weight. Training replay alone does not establish why. As registered, [41261](../../data/tmp/discovery_predictive_ion_20261212/issue.json) 78713f21 restored the complete 40469 scalar before exposure, verified bitwise physical outputs on both menus, and recovered direct terms from the ion contributions within 7.11e-6 and 6.72e-6. Held grades are thus tests of the learned corrections applied to a separate fit of the same physics. 7.30 scope CPU-s, 3.22 GiB RSS / 2.50 anonymous, 1.47 allocated and 2.17 reserved, .99 CPUs peak.

[41263](../../data/tmp/discovery_predictive_ion_20261212/history_grade.json) 89f993eb and [41264](../../data/tmp/discovery_predictive_ion_20261212/prospective_grade.json) 5c387b73. Exact control credits and restored group probabilities. 5.73/3.85 scope CPU-s, 10.15/8.22 incl imports, 2.62/1.85 GiB RSS and .97/1.02 anonymous.

| Raw RR@25 | Scalar | List | Predictive | Inclusive | Solo |
|---|---:|---:|---:|---:|---:|
| Historical DB .85/.15 | .572633 | .572954 | .574691 | .572009 | .570489 |
| Historical DB fixed formula | .572633 | .571497 | .573304 | .571197 | .570487 |
| Historical external .85/.15 | .608591 | .608069 | .609122 | .606914 | .605789 |
| External C2 NP 381 | .617402 | .615079 | .614204 | .612861 | .611973 |
| External historical N-free O≥4 251 | .477472 | .464167 | .464682 | .460084 | .468079 |
| Prospective DB | .770387 | .783476 | .783923 | .783265 | .770866 |
| Prospective DB fixed formula | .770387 | .782495 | .782693 | .782058 | .770486 |
| Prospective external | .778364 | .790073 | .790290 | .789621 | .778141 |
| External Enveda-180 700 | .864865 | .875014 | .875037 | .873762 | .864145 |
| External prospective NP examples 38 | .746812 | .736435 | .749373 | .747180 | .742574 |
| External prospective N-free O≥4 90 | .543116 | .528267 | .528472 | .528657 | .541418 |

Family simultaneous95 across 15 contrasts. External primary vs 40469 +.00053 [−.02426,.02532] / +.01193 [.00241,.02145]. Predictive vs list +.00105 [−.00292,.00503] / +.00022 [−.00259,.00303]. Predictive vs inclusive +.00221 [−.00177,.00619] / +.00067 [−.00072,.00206]. DB primary vs 40469 +.00206 [−.02394,.02805] / +.01354 [.00398,.02309]. DB retained isomer NLL on 531/1,249 1.26655→1.12594 and .59061→.48683, simultaneous95 changes [−.25036,−.03087] and [−.14402,−.06355]. External retained isomer changes −.10667 [−.18633,−.02700] and −.10159 [−.13966,−.06351].

The anchored list correction retains most of the prospective gain, including Enveda-180. Single-ion learning barely changes that ordering. One key limitation is that redundancy already enters message passing, so the experiment does not isolate the prospective information in a whole ion family. The historical oxygen-rich weakness persists under exact original physics. The selection and chemical support of those candidates deserve a separate explanation. No promotion. Retained 16,648,470 bytes of signed receipts, weights, outputs and credits.
