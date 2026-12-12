---
date: 2026-12-11
line: discovery
arm: energy-grade
status: completed
result: "38118 TRAIN fold 0 with formula supplied, n=18,038. Aligned CE RR@25 .529735 vs catalogue .528454, Δ+.001281 [−.003135,+.005730]. Aligned vs sign-flipped +.015117 [.011483,.018622]. Nearest ≥.80 win Δ−.001453 [−.031971,.028357] vs catalogue."
topics: inverse, retrieval-recall, eval-protocol, metric-key, shortcut-leakage
code: scripts/discovery/energy_grade*.py
scratch: data/tmp/discovery_energy_grade_20261211/
---

## 2026-12-11 · Matched catalogue grade of collision-energy contrasts

### Before profile, issue or grading

Search found [refit-spectra](2026-12-11_board_refit-spectra.md) with 88,940 TRAIN owners and no exact byte-duplicate inputs. Its sum over scans can nonetheless discard the association between an ion and collision energy at common precursor, adduct and acquisition context. [38057](2026-12-11_discovery_isomer-fit.md) and [38066](2026-12-11_discovery_isomer-grade.md) give a catalogue baseline .528454 versus .50233 joint, with little established benefit on closest isomers. No earlier energy-grade record found. Test the [measured association](2026-12-11_discovery_energy-moments.md) on the same controls. This is a study of previously used TRAIN owners with the true formula supplied. No extrapolation to raw retrieval, protected evaluation, the board or chemistry beyond the signed catalogue.

Use the new two-arm training receipt only, same uniform 38043 support as 38057 with no hard bank, 70,902 fitting owners and 424,020 scans. Same catalogue architecture widened to 69,632 spectral coordinates for both arms. The 4,096 extra inputs encode the association between within-condition energy shifts and ion observations. Aligned retains their signed direction. Flipped multiplies all new entries by the issued owner sign ±1 in both training and inference. A gain over flipped supports the direction of association. Flipped can preserve activation support, magnitudes and some correlations. Neither comparison alone isolates a causal chemical effect. The previous model is an external control only.

**Custody.** Require authenticated producer, training roles, encoders, model state and observation projections. Pass only the corresponding measured sparse spectra to each query encoder and only cached candidate bits to each structure encoder. Use the same FP32 candidate comparison, 8,352 groups, 20,785,817 representatives and 88,171,434 slots per arm as 38066. Keep all 18,038 held TRAIN owners, 10,668 families and 446 missing answers at zero. Eligibility means at least one nonzero measured moment entry, fixed before score issuance. The same moments, signs and owners must bind both endpoints. Do not open the answer ledger or old grades until both score tapes are sealed and the lead separately authorizes the read. Never send answer, family or owner IDs to either network. No replacement, new fit, changed repertoire, candidate priors or held filtering.

**Comparisons.** Primary aligned minus the archived 38066 catalogue RR@25 across all owners. Mechanism check aligned minus flipped on all and on eligible owners. Report flipped minus catalogue as well. Keep ineligible owners distinct, including domains with no within-condition energy variation. Report first and top-25 expected credit, rotation and uniform controls where available and direct wins, near-only credit and near/far attribution for nearest Morgan-2 similarity ≥.65 and ≥.80, including eligibility intersections. Use original tolerance and representative rules. Require parity to the baseline signed order and controls. Use paired 4,096 whole-family resamples, conditional on fitted models and candidate support. Intervals on these preregistered contrasts are pointwise, not a selection procedure.

**Independent predictions.** Aligned .5310, flipped .5275, with +.0045 RR aligned minus flipped among eligible owners. Closest-rival wins at ≥.80 may improve .006. A substantial positive direction-specific difference recurring across all and eligible owners and a concordant near-rival effect would support the proposed mechanism. A change confined to distant rivals would leave near-isomer discrimination open. The ineligible group can move through changes to shared parameters or fitting noise despite zero inference input. It is a diagnostic only.

**Budget.** Up to 80 occupied GPU-s and .06 CPU-h across this study. CPUjob fixtures 1 CPU 3G 29s, estimate 2–6 CPU-s, .8 GiB RSS against 1.4 CPU-s and .4 GiB imports, small states and ragged fixtures. Allow separate issuer and judge checks. Streamed profile after model freeze and permission via mlq and gpuscope 3G host, 7G device, two CPUs, 21s cap. Three fixed 262,144-row windows as on 38061. Estimated 5–12 GPU-s, 4–11 CPU-s, 2.0 GiB RSS and 4.8 GiB reserved device memory. Floor ~4s / 1.2 GiB host / 3.4 GiB device for authentication, weighted projection and two Forward passes over those windows. A single production stream sharing the same 23.94 GB candidate tape and ~705 MB score destination, forecast 15–35 GPU-s, 12–36 CPU-s, 2.6 GiB RSS / 5 GiB reserved against ~11s, 2 GiB RSS and 3.5 GiB device from 38064. Recost after profile. CPU grade after separate GO, 2 CPUs 4G 52s, one BLAS thread, 7–24 CPU-s (.0067 CPU-h), 1.9 GiB RSS, plausible floor ~5 CPU-s / .9 GiB for three verified ranking tapes, the prior sparse nearest-rival ledger and joint family resampling. Keep only signed scores, eligibility binding, paired report and order hashes. No grading budget for adaptive variants. Allow one narrow correction to any failed mechanical checks within the total cap.

### 2026-12-11 · Custody and paired issuer checks

38095 passed all nine initial [fixtures](../../tests/test_discovery_energy_grade.py), 1.85 process CPU-s / .870 GiB RSS. 38106 passed the expanded ten tests with the final 1,680-step and 38043 uniform-support guard, 1.91 CPU-s / .842 GiB. The synthetic streamed two-model comparison matched direct dense manual projections on reordered spectra and candidate tiles, including the energy column at 65,536, formerly a padding index. The tests cover a true zero-contrast receiver, ±1 orientation, support and digest failures, nearest ties, misses, and aggregate reconciliation.

[38102](2026-12-11_discovery_energy-moments.md) measured 16,760 eligible receiver rows out of 18,038 before grade. Bind the exact role releases for fit 9b56a36c and receiver 9ffded56. The TRAIN-only authorization applies to the declared (0,) fit and TRAIN fold 0 receiver. Only the latter's moment values enter the [issuer](../../scripts/discovery/energy_grade_issue.py) 2c4ed004. The separate [judge](../../scripts/discovery/energy_grade.py) 9ee9f337 uses the paired [reference reader](../../scripts/discovery/isomer_grade_hard.py) e13c1eba and 38066 receipt d2df5e37. Its historical filename reflects a different experiment. This study does not load that experiment's weights, negative population or scores. The issuer restores the two independent catalogue encoders and shares the same unmodified candidate kernel a14c66f0. Eligible and complement cells must reconcile with all grades and the prior controls. Preserve all 446 misses and equal owner weighting.

Profile after fit receipt freeze via mlq priority 2, 3G host, 7G VRAM, two CPUs, gpuscope, 21s cap, single BLAS thread. Whole-catalogue issue after profile with the same receipt and controls. The projected total is 20–47 GPU-s within the 80s ceiling. No answer access until a separate post-issue GO.

### 2026-12-11 · Before issue, interpretation of the sign control

[38112](2026-12-11_discovery_energy-moments.md) reports 16,259 of 16,760 active receivers have recoverable control orientation from the sign of the added loss moments weighted by nominal loss alone. The corresponding fit count is 64,466 of 66,452. Neither estimate used molecular answer labels. This limits the mechanism claim. Positive transfer over flipped would indicate useful consistency of the orientation under this encoder, given that both retain cross-ion co-variation. A tie does not exclude a useful physical association because even a sign-correcting reader might recover most of the flipped channel. The orientations in training and inference remain as preregistered.

### 2026-12-11 · 38116 authenticated profile before publication

The lead authorized the profile, issue and independent read following a verified score freeze on [38115](2026-12-11_discovery_energy-fit.md) fit SHA-256 `145627f88fbac874d01854e20755b641d7b77d72dfcb8481c02d8e22b8ad4151`. Profile 38116 reproduced all three physical coverage counts. The 262,144-row windows took .225/.202/.167s, reads .059/.053/.052s. Process 4.04 CPU-s / 1.807 GiB peak RSS, 1.189 GiB anonymous, 3.781 GiB allocated and 4.998 reserved VRAM. Exactly 16,760 receivers had nonzero moments. Production estimate 16–29 GPU-s, 13–28 CPU-s, 2.6 GiB RSS and 5 GiB reserved. Lower bound ~12s from 38111. Keep 3G host, 7G VRAM, two CPUs, 49s cap for streaming variation. The combined cap remains below 80 GPU-s. Keep only the compact receipts after verified reuse of the price tape. Verify the two proofs and price hash independently before retiring the transient 705 MB payload, CPUjob 1 CPU 2G 16s, estimate 1–3 CPU-s / .35 GiB RSS vs .5 CPU-s / .08 GiB for streamed hashing. No repeat scoring or grading.

### 2026-12-11 · Independent catalogue grade

[38117](../../data/tmp/discovery_energy_grade_20261211/issue/scores.json) froze both ordered score rows before any answers or old grades were read. [38118](../../data/tmp/discovery_energy_grade_20261211/grade/grade.json) verified score, catalogue, model and observation hashes, then exactly reproduced 38066 counts, order, uniform null and both nearest-rival populations. All earlier cell means and tie counts were checked. The 10,668 families contain 17,592 covered answers and 446 zeros. Intervals below use paired 4,096-family bootstrap draws unless marked otherwise. They are pointwise and conditional on fixed models and candidates.

| Measure | Catalogue | Aligned | Flipped | Aligned − catalogue [95%] | Aligned − flipped [95%] |
|---|---:|---:|---:|---:|---:|
| RR@25, all 18,038 | .528454 | .529735 | .514617 | +.001281 [−.003135,.005730] | +.015117 [.011483,.018622] |
| RR@25, 16,760 active | .548709 | .549734 | .533927 | +.001025 [−.003880,.005796] | +.015807 [.011942,.019570] |
| RR@25, 1,278 inactive | .262825 | .267462 | .261386 | +.004637 [−.011276,.018730] | +.006076 [−.004889,.016087] |
| First, all | .402040 | .404313 | .388679 | +.002273 [−.004206,.008757] | +.015634 [.010285,.021001] |
| Recall@25, all | .846712 | .851120 | .842222 | +.004407 [.000327,.008334] | +.008898 [.005372,.012410] |
| Nearest win ≥.65, 6,343 | .648536 | .650060 | .646408 | +.001524 [−.009714,.012327] | +.003652 [−.005759,.012847] |
| Nearest win ≥.80, 1,032 | .588663 | .587209 | .570252 | −.001453 [−.031971,.028357] | +.016957 [−.005960,.041792] |
| Nearest win ≥.65, 5,692 active | .653754 | .656858 | .652056 | +.003104 [−.008325,.014731] | +.004802 [−.005253,.015218] |
| Nearest win ≥.80, 869 active | .593786 | .589758 | .574799 | −.004028 [−.039354,.029245] | +.014960 [−.011787,.041103] |

Against catalogue, aligned improved RR for 4,529 and harmed 4,408. Top-25 credit improved for 666 and fell for 587. The primary RR interval admits a small benefit and a small cost. The active-only recall change was +.003729 [−.000152,.007562]. The positive overall recall contrast is a secondary finding across several metrics.

The much larger than forecast orientation effect stems mainly from **flipped losing to catalogue**, −.013836 [−.018325,−.009089] all and −.014782 [−.019754,−.009831] active. Aligned's active advantage over flipped was .015807 versus the preregistered .0045. Even with 97% recoverability, a readout of the added coordinates would need to condition multiple ion features on a global estimate of sign. The result supports consistent direction for these encoders. Effects of fitting and added width remain in the comparison to the original narrower model.

On owners with a ≥.65 rival, aligned beat flipped by .013580 [.007532,.019496] RR@25. Splitting the interaction between close and distant rivals equally assigns +.013275 [.007764,.018896] to distant competition and +.000305 [−.003492,.004237] to close competition. For active owners this split is +.014433 distant and +.000165 close. Keeping only ≥.65 competitors gave .755870/.756737/.755266 for catalogue/aligned/flipped. Keeping only ≥.80 competitors gave .776744/.779102/.770010. Against all competitors in the ≥.80 population, aligned minus catalogue was −.003000 [−.019754,.014543]. There is no resolved improvement in the closest isomer decisions.

On the 12,750 sharing a formula, catalogue/aligned/flipped RR@25 was .528310/.530356/.514305. Forced rotation yielded .021156/.021614/.020956 and uniform owner reassignment .140333/.141576/.137015. Aligned minus catalogue excess over uniform was +.000804 [−.003539,.005147] and aligned minus flipped +.011491 [.008090,.014891] using the family sandwich intervals for this subgroup. This measures assignment within formula on exposed TRAIN. It does not estimate transfer to raw test queries.

### 2026-12-11 · Compute and custody closeout

38117 processed 20,785,817 representatives in 2,540 tiles. The shared kernel evaluated 234,695,464 rectangular positions for 88,171,434 paid comparisons per arm, preserving accumulation order and padding exactly as in the comparator. Core 12.922s, summed reads 3.831s. Scope 16s, 15.84 process CPU-s, 2.504 GiB RSS, 1.871 GiB anonymous and 3.781/4.340 GiB allocated/reserved VRAM. Together with 38116 that is about 20s in measured scopes, 30s of coarse GPU service samples. 38118 used 5.68 CPU-s / 1.491 GiB RSS / .431 GiB anonymous.

38119 independently verified both signed receipts, linked source digests, support, baseline and hashes and streamed the exact 705,371,472-byte score file. After authorization and file-identity checks it retired only that transient. .326 CPU-s and .020 GiB RSS. Process usage including both fixture runs and GPU jobs totals ~29.64 CPU-s (.00824 CPU-h). No new reads of candidate bits or other dense controls required. The permanent proofs are the 3,914-byte issue receipt and 85,743-byte paired grade above. No promotion.

- Issue SHA-256 `d515137bd78680775766ab8051c287ce1376134b472272e37e1f259aec6304c7`
- Grade SHA-256 `f08571d44741e330f15e4bb94920ba840a354133c965182b8119a0d6ed5ec90c`
- Retired score SHA-256 `5e9bdf11c5d002002bf52358052686d7d97ae8b62a0da071dd5df508652008fe`
