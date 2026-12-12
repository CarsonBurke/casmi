---
date: 2026-12-11
line: v33
arm: reference-ceiling
status: completed
result: "845 signed controls retrieve 36 exact keys and 472 T≥.50 neighbours. Key-disjoint analogue fit .6883 single on 239 near timsTOF pairs but harms 45 vs 12 recovered on 190 strict Direct comparisons. 19/111 historical C1 development payloads fail the raw copy check."
topics: library-matching, retrieval-recall, eval-protocol, shortcut-leakage
---

## 2026-12-11 · Which repeat evidence is available when the query is new?

[Response source](2026-12-11_v33_response-source.md) obtained .9422 on 225 near same-source pairs using measured alternate collision energy references for both sides. A new compound may have no reference at all. [Masked policy](2026-12-11_v33_masked-policy.md) deliberately allows independent exact matches only on 48 C1 controls and retains at least one on 46. [Reference reuse](2026-12-11_v33_reference-reuse.md) measured a warm .030 s per query. [Signed reference](2026-12-11_posterior_signed-reference.md) found harm on C2 and [the template probe](2026-12-11_v33_t245-af3-template-probe.md) suggests some transferable shifted signal.

The primary measurement uses all 845 exposed controls with their signed global masks intact. Count independently of rankings how often a matching key is allowed, how often a distinct Morgan neighbour at T ≥ .5 is available and how often the physical top eight return either. Distinguish polarity, single vs multiple scans and multiple precursors. Trace missing evidence to acquisition, validation design, or retrieval. Compare observable spectra-only match strength to public visible query inputs if authorized. Never assign those inputs a truth, use hidden inputs, or inspect the sealed controls. Count what the 35964 development-only templates actually retained relative to the reference inventory if the available metadata resolves that comparison. No scoring with a suppressed reference or self copy.

I predict fewer than 15% of top eights carry a distinct T ≥ .5 neighbour despite >40% library availability. In the 845 frozen Direct menus, measure the sign of a simple peak-conditioned transfer score on same-formula top rival pairs. Exclude exact references to either alternative and transfer observed similarity from analogue spectra to the candidate with closer structure. Report abstentions, wins and losses, without tuning or changing the ranker. I expect the resulting paired evidence to be weak (<.65 conditional accuracy where one alternative is correct). Record diagnostic denominators rather than extrapolating to the board.

CPU only via cpujob, 0 GPU-s. Inventory / schema and tests each estimated 6–18 CPU-s (.005 CPU-h) at 2 threads, peak 1.2 GiB including shared modules, floor .4 GiB + selected columns and synthetic fixtures, 3G cap. Retrieval and availability estimated 70–145 CPU-s (.040 CPU-h) at 2 threads with 6G cap and 190s limit, 4 GiB RSS including mmap, 1.8 GiB anon. Floor ~30 CPU-s for one fused lookup per query plus a single distinct-fingerprint comparison per eligible molecule per query at ~60 GB sequential traffic. Floor ~.9 GiB anon plus mapped index / peak pages. Reuse all existing chemical caches. No fitting or policy changes.

### 2026-12-11 · Identity inventory and a stricter control before measuring analogue performance

Schema 36853 (1.70 CPU-s, .83 GiB RSS, .36 GB anonymous). 36901 stopped on a typed development owner comparison. Comparing the textual ID as an integer to the pinned identity resolved it. 36906 took 9.56 CPU-s, 1.58 GiB RSS, .80 GB anonymous, dominated by imported PyTorch and mapped sketches. 36915 added duplicate payload resolution in 8.04 CPU-s, 1.57 GiB RSS, .80 GB anonymous. No scoring with unmasked references.

The 845 original acquisitions come from corpus. All 2,053 match the identical library_open_v2 index in source, domain, adduct, peak count and precursor. All 1,423 originals in the staged subset are blocked. Of 225 near timsTOF pairs in the earlier alternate-energy read, 222 have both selected CE alternatives staged and their mean one-sided accuracy is .94144. Zero such near pairs have both sides represented by a matched independent-library alternate. Of the two external singletons neither selected measurement survives staging.

For the separate analogue probe, compare two retrieval directions. In the spectrum-first arm, use squared observed similarities as weights on the difference between the two proposed structures' Tanimotos to each matched reference. In the structure-first arm, retrieve eight distinct keys per structure under same-polarity and signed exclusions. Pool overlapping nominations and compare the candidate-conditional average squared fragment/neutral-loss similarity with Tanimoto⁴ weights. Under this model, identically strong measurements for all donors give zero contrast even if library density differs across choices. Compare the sign of max T alone. Exclude both offered keys, skip physical copies and mark missing drawings as abstentions. Score each of 239 local near timsTOF pairs twice, with no held identities in the donor set. Include a stricter arm with no Enveda donors, and a same-source permitted arm with disjoint keys. The 845 probe uses the best distinct same-formula rival to the frozen first choice. All outcome labels are judge-only. No change to registration or role masks. Two additional structure-neighbour passes of ~35 GB reads each, largely cache-resident, budget ~30 CPU-s (.008 CPU-h), 0 GPU-s, 4 GiB RSS and 1.8 GiB anon within the 6G budget. Additional raw copy investigation costs ≤15 CPU-s (.004 CPU-h), 2 GiB RSS and .9 GB anon. It is triggered by 20 C1 owners with potential raw copies in the original development templates.

36938 (10.19 CPU-s, 1.52 GiB RSS, .75 GB anonymous) rechecked signed Arm A development exact templates against sanitize_scan raw and clean measurements under the same current predicate. Raw must reject ≥1 retained exact payload for 19/111 C1 owners, all outside timsTOF. All exact payloads are affected in four. The first four raws still reject 19, but the first four cleaned scans or all cleaned scans reject zero. This isolates representation from the scan cap in this measurement. One payload matched both an own row and another row. None forced own-row provenance. The [historical builder](../../scripts/v33/build_joint_bags_from_slates.py) uses the cleaned views. The [serving converter](../../src/casmi/v32/retrieval.py) uses raw MS2 scans. Do not interpret historical C1 templates as clean under the current production guard. This does not question the signed raw 845 guard.

36983 passed 6 synthetic tests, .49 GB anonymous. The visible-input statistics measure top-eight fragment entropy ≥.70 or ≥.90 at the same ion and polarity, also requiring ≥4 matched peaks as a stronger check. These are evidence opportunities, no inferred exact or analogue identities. For shifted opportunities use template similarity ≥.70 outside the precursor window. Store only aggregates for those inputs. All paired decisions remain on development data.

### 2026-12-11 · Search and paired assay, then a stricter source control

36994 stopped serializing missing neutral masses. Retain only the finite spectrum ID, molecule ID and score for the two votes. 36996 ran in 86.66 CPU-s, 3.62 GiB peak RSS, 1.35 GB anonymous. 37026 ran in 39.49 CPU-s, 3.17 GiB RSS and .74 GB anonymous. On 239 near pairs, key-disjoint structure-conditioned transfer gave .66736 single and .82008 assignment. There were 155 pairs preferring the same candidate on both measurements. Excluding Enveda and unverified external source rows reduced those to .59100 and .71130. Source-specific density and instrument similarity both change.

Visible official inputs have 225/400 fragment ≥.70 and ≥4 matched full-spectrum peaks in the top eight within a 10 ppm same-polarity window, versus 129/845 signed controls. The [training-copy audit](2026-12-11_board_acquisition-shift.md) found every visible spectrum was in training. Therefore these measurements are a negative control. They cannot estimate hidden library availability. The initial count of changed proposals included optional NaN masses, so discard it and compare actual spectrum IDs in a follow-up. For each measurement, take **all** 10 ppm same-polarity references after global and physical masks. Count any qualified match, matches under removing the entire Enveda source and unverified external extension, ambiguity by key, and matching the same key with two distinct query scans. Judge exact identity only for the 845 controls. Predict at least half the excess ≥.90 opportunities vanish. Estimate 10–25 CPU-s (.007 CPU-h), 0 GPU-s, floor one indexed precursor query per scan and a single comparison to each local record, ~5 CPU-s. Peak RSS ~2 GiB including mapped pages, anonymous ≤1 GiB, 3G cap, two CPUs.

[Prior analogue work](2026-12-05_specworld_specdelta-v2-fullcorpus.md) focuses on query-selected donors and sibling contrast. Test an inference-only centering estimate on the 239 pairs in the exposed training diagnostic. For each nominated analogue use one matching-ion representative close in measured energy as a pseudo-query. Estimate the expected score of each donor against the remaining pseudo-queries, excluding the same key. Subtract the shared reference response after normalizing each spectrum's average match strength. This should reduce same-side choices without requiring a second query. Prediction ≥.02 higher single accuracy or fewer than 135 same-side decisions. Controls include the original transfer, a non-Enveda donor arm, and fixed 36774 mixed single predictions for disagreement only. No fitting, parameter search or combinations selected by held performance. Conditional contrasts on the reused development sample are exploratory. Budget two additional retrieval passes and ~.5M similarity edges with shared donor comparisons, minimum ~12 CPU-s and .7 GiB anonymous. Estimate 35–75 CPU-s (.021 CPU-h), 0 GPU-s, 3.5 GiB RSS including mmap, 1.2 GiB anon, 5G cap and 2 CPUs.

### 2026-12-11 · The apparent exposure difference is a training-copy effect

37065 used 23.51 CPU-s, 1.77 GiB RSS and .73 GB anonymous. 392/400 visible arrivals have an excluded 10 ppm copy under the shared rule. The post-filter 259/400 at ≥.70 and 105/400 at ≥.90 fall to 3 and 0 after removing Enveda and unknown external sources. The corresponding 845 reads are 163 → 96 and 47 → 26. Only 27/163 and 6/47 have an actual answer reference among the qualifying matches under the signed regime. Even two distinct reference scans agreeing with multiple scans of a control on one key happen on 60/845 at ≥.70. [All counts](../../data/tmp/v33_reference_ceiling_20261211/windows.json). Use the window counts for the copy analysis. The optional metadata issue in the earlier diagnostic was fixed by comparing top-eight spectrum IDs directly in code.

37111 passed nine tests (.50 GB anonymous). 37115 applied donor baseline centering. Key-disjoint −.01464 [−.04380,+.01468] vs uncentered, with 154 same-side choices. Removing Enveda and unknown sources gives +.02092 [−.00196,+.04430]. 21.37 CPU-s, 1.83 GiB peak RSS, .76 GB anonymous. The uncentered reference vote corrects 92 and breaks 84 single decisions against 36774's matched mixed reader on 478 individual scans. Paired interval overlaps zero. The larger .82008 assignment requires both observations and cannot be used at inference.

### 2026-12-11 · Fit the analogue contrast under the paired response protocol

[Reference-free isomer tests](2026-11-22_omnirow_isomer-discriminator.md) have difficulty resolving close structures. The [paired response](2026-12-11_v34_response.md) protocol supports one targeted fit using the 1,064 near timsTOF training pairs only. Reuse the existing local component split, withhold all 6,408 diagnostic identities and aliases globally, plus the additional 2,128 fitting identities and aliases for this stricter analogue comparison. Preserve H2 and the signed 845 masks. Compare against the original T⁴ weighted average recomputed on this same smaller reference library. This is a mixed-source fit, separate from the earlier source-excluded training, and a new diagnostic on an already observed cohort.

Calibrate the sign of the change in spectral evidence across analogues. Include shared-neighbour adjusted and unadjusted associations with each structure's Tanimotos and unique fingerprint bits, structure-weighted evidence, nearest-template association and imbalance terms. All features reverse sign exactly when offered candidates exchange. A single ridge logistic fit without intercept, using both measurements with opposite targets, scale and parameters from fit only. No shared spectrum information at inference, no model selection or fit to 239. Expect +.02 to +.05 single accuracy over T⁴ if local response patterns are more stable than reference baselines. Require positive lower bound on a paired component bootstrap for evidence of an improvement in this exploratory measure. CPU only, 0 GPU-s. Lower bound one sparse lookup and ~190 GB streaming comparison per 2,606 structures in aggregate, plus one physical pass over each selected pair (estimate ~15 CPU-s). Budget 40–80 CPU-s (.022 CPU-h), 5G cap and 2 threads, 3.2 GiB RSS including mmap, 1.0 GB anonymous, lower bound .65 GB. Reuse the signed training caches.

### 2026-12-11 · Standalone fit and locked comparator

37160 passed ten tests (.52 GB anonymous). 37165 estimated the [18 coefficients](../../data/tmp/v33_reference_ceiling_20261211/fit.json), SHA256 3a14258c2c45a71a4c6228f4943e6bc5214b37bb27f6d1f18f2c31fdca20bd95. There were 1,221,395 eligible spectra. Time 25.82 CPU-s, 2.55 GiB RSS, .79 GB anonymous. Single .66318 → .68828, both .33473 → .40586 and assignment .82427 → .83264. 51 gains and 39 losses, paired Δ +.02510 [−.00420,+.05439]. The lower bound misses the stated criterion.

Check transfer of exactly these coefficients on the [frozen strict Forward comparisons](2026-12-11_v33_response-transfer.md), 190 cross-channel and 461 within-channel, same arrival scans, unmodified Direct scores, one unweighted mean per duel. Primary unconditional swap on negative margins, missing Morgan rows retain the original decision. Also grade the matched uncalibrated contrast. Same family bootstrap, no thresholding, no fit on these arms. Expect harm exceeding recovery despite the near-pair improvement. CPU only, minimum one nearest-neighbour lookup per supported (choice, polarity), one donor comparison per eligible scan and one Direct reconstruction. Estimate 15–48 CPU-s (.013 CPU-h), 0 GPU-s, 3 GiB RSS including mmap, 1.4 GiB anonymous vs .75 GB floor, 5G cap, 2 CPUs.

### 2026-12-11 · Coverage, eligibility and decision implications

The [845 coverage report](../../data/tmp/v33_reference_ceiling_20261211/coverage.json) uses **one** global signed exclusion set and same-polarity Morgan radius 2, 2048-bit fingerprints. All 845 target fingerprints were cached. The oracle takes the maximum T over all eligible distinct identities. Retrieval takes the maximum over the first eight pure-similarity templates. The reference operator checks the ion's polarity and canonical adduct-aware copy predicate. Cross-library here means the recorded library names differ. It cannot prove independent experimental batches or eliminate duplicate submissions to different libraries.

| Controls | n | Exact top 8 | Independent exact | Available T ≥ .50 | Retrieved T ≥ .50 | Cross-library T ≥ .50 | Available T ≥ .70 | Retrieved T ≥ .70 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 845 | 36 | 32 | 765 | 472 | 208 | 428 | 256 |
| Single | 225 | 7 | 7 | 199 | 119 | 65 | 117 | 72 |
| Multi-scan, ≤.05 Da spread | 330 | 9 | 7 | 302 | 192 | 50 | 153 | 94 |
| Multi-precursor | 290 | 20 | 18 | 264 | 161 | 93 | 158 | 90 |
| Positive | 545 | 20 | 20 | 492 | 296 | 114 | 259 | 154 |
| Negative | 94 | 3 | 1 | 83 | 52 | 27 | 58 | 34 |
| Mixed polarity | 206 | 13 | 11 | 190 | 124 | 67 | 111 | 68 |
| C1 | 48 | 36 | 32 | 43 | 27 | 25 | 33 | 21 |
| C2 | 559 | 0 | 0 | 493 | 292 | 121 | 268 | 169 |
| C3 | 238 | 0 | 0 | 229 | 153 | 62 | 127 | 66 |

The retrieval hypothesis was too pessimistic. 55.9% of controls already retrieve a ≥.50 analogue. 293 of the 765 with such a neighbour miss that threshold. Identity transfer is limited for a different reason. The signed policy retains an exact key on 46/48 C1, 45 with another source in the correct polarity and 44 with a corresponding 10 ppm ion. There are 36 exact hits among eight returns, 25 ranked first. Before masking, 402/559 C2 and 194/238 C3 have at least one other staged exact measurement. Adding those back would change the task.

The [development-only census](../../data/tmp/v33_reference_ceiling_20261211/inventory.json) finds no unnecessary whole-fold suppression of exact templates in the Arm A policy. The source was filtered by identity regime, own spectrum and copy criteria. Among 2,951 retained questions, 2,046 have an additional same-polarity staged measurement surviving the physical check, but just 420 have one in a different library. The timsTOF subset has 685 vs 14 of 1,126. Among 111 C1 examples the counts are 103 and 82. Compact exact-key template payloads match 92 C1 and zero C2/C3, with the raw-copy discrepancy noted above. These are catalogue inventory counts and comparisons to compact records. They do not establish unique reconstruction of each historical spectrum ID.

The [physical top-eight issuance](../../data/tmp/v33_reference_ceiling_20261211/issued.json) contains only signed offline rows and aggregate official input counts. In 835 queries there was a same-formula rival, in 822 both candidate fingerprints were available, and in 652 the answer was in one of the two positions. The spectrum-first vote got 410/596 decisive comparisons right but recovered 43 decisions while spoiling 157. Candidate-first got 384/599, recovered 43 and spoiled 185. Nearest-neighbour T alone got 409/581, recovered 38 and spoiled 143. Here the incumbent is highly informative, and the imbalance in possible damage vs recovery makes a standalone comparison essential.

The [paired analogue results](../../data/tmp/v33_reference_ceiling_20261211/pairs.json) clarify this result on matched measurements. There are 239 pairs in 196 components. Intervals resample components, keep both spectra together and weight each pair equally. In the key-disjoint regime, 234/239 have T ≥ .50 donors for both candidates. Excluding Enveda and unknown extension sources leaves 66. The T-only control has .50 single accuracy by construction. The score of each candidate is constant across the two inputs.

| Library | Rule | Single | 95% interval | Both | Assignment |
| --- | --- | ---: | --- | ---: | ---: |
| Disjoint keys | Spectrum first | .6611 | .6240 – .6974 | .3724 | .7573 |
| Disjoint keys | Candidate first | .6674 | .6349 – .6996 | .3431 | .8201 |
| Non-Enveda controls | Spectrum first | .5732 | .5390 – .6074 | .2092 | .6318 |
| Non-Enveda controls | Candidate first | .5910 | .5604 – .6214 | .2092 | .7113 |

The [centering control](../../data/tmp/v33_reference_ceiling_20261211/center.json) and [learned calibration](../../data/tmp/v33_reference_ceiling_20261211/fit.json) use different inventories. The latter excludes all fitting identities as well as diagnosis identities.

### 2026-12-11 · Strict finalist outcomes and a diagnostic coverage check

37193 read 1,625 votes in 19.64 CPU-s, 1.91 GiB RSS, 1.31 GB anonymous. A straightforward swap is harmful on both comparisons. Calibration fitted on near timsTOF makes the transfer worse.

| Policy | Rule | Recovered | Harmed | AUC | Mixed Δ | 95% family interval |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Cross | T⁴ | 14/22 | 29/130 | .7544 | −.01516 | −.02649 – −.00593 |
| Cross | Calibrated | 12/22 | 45/130 | .6703 | −.03198 | −.04825 – −.01882 |
| Within | T⁴ | 3/10 | 48/172 | .5942 | −.03185 | −.04549 – −.02078 |
| Within | Calibrated | 3/10 | 65/172 | .4808 | −.04136 | −.05693 – −.02861 |

Check whether the calibration domain is represented by the test above. Count comparisons with both resolved drawings, both candidates at mutual T ≥ .50, all scans timsTOF. Separately count comparisons with entirely zero analogue support and nonzero calibrated offsets, where density-only behaviour remains possible. Repeat with identical inputs and masks, requiring unchanged full-scope readout. This is descriptive, no policy or parameter changes. Reproduction check pins the coefficient payload and inventory independently of the fit process ID and RSS, SHA256 9830760c41963abdf076420f0d43057a05825e93d3c67dd74796e58208d82dc9. Estimate 18–30 CPU-s (.0083 CPU-h), 0 GPU-s under cpujob, peak 2 GiB RSS, 1.4 GB anonymous, 4G cap. Same minimum as the preceding measurement.

### 2026-12-11 · A silent-vote defect and its correction

37223 (19.70 CPU-s, 1.87 GiB RSS, 1.20 GB anonymous) exactly reproduced all four full-scope metrics. Of the 82 cross comparisons matching both timsTOF and candidate T ≥ .50, the calibrated model recovered 8/17 and harmed 21/61. Of the corresponding 166 within comparisons, it recovered 1/3 and harmed 39/82. Restricting instrument and chemical similarity does not recover transfer in this check.

The calibrated features have a flaw when no analogue is spectrally supported. They can still express structural offsets and choose a “strongest” neighbour by row order among exact ties. This produced nonzero total margins without positive evidence in 3/190 cross and 9/461 within decisions. Preserve original 37165 coefficients and original metrics for audit, but require a unique, positive strongest donor for new votes. Issue exact zeros on unsupported or tied scans before computing learner features and average over the original scan schedule. Measure as a corrective sensitivity only. Budget one shared replay of the historical and corrected votes as in 37223. CPU ≤30s (.0083 CPU-h), 0 GPU-s, 2 GiB mapped peak, 1.4 GB anonymous, 4G cap plus synthetic checks as above.

### 2026-12-11 · Final replay and disposition

37231 passed all 11 synthetic tests. 37232 verified every earlier metric exactly and produced the [corrected transfer decisions](../../data/tmp/v33_reference_ceiling_20261211/decisions.json) in 18.79 CPU-s, 1.92 GiB RSS, 1.07 GB anonymous. Unsupported nonzero votes fell to zero. The guarded application still recovers only 12/22 and harms 44/130 on the cross set, mixed Δ −.03046 [−.04565,−.01812]. Within-channel, it recovers 3/10 and harms 63/172, Δ −.03996 [−.05542,−.02722]. The calibration uses the original coefficients throughout. The guard is an inference correction.

Do not apply unconditional overrides or loosen the reference masks. The sizeable gap between .688 single and .833 assignment is evidence for a dependence on the incoming spectrum after controlling for structural preference. The second query and its opposite answer assignment are unavailable in a real decision. On the frozen finalists a raw contrast would have to preserve much more of the incumbent's advantage. The measured failure is specific to a nearest-neighbour vote or its near-timsTOF calibration acting as a stand-alone replacement. A reference representation conditioned directly on the actual contested edit remains open.

All inputs are exposed development, training-only or explicitly visible unlabelled controls. No sealed roster scoring or deployment changes. Reproduction uses the following CPU-only commands from the main tree. Each reader checks its own input scope. Generated files under `data/tmp/v33_reference_ceiling_20261211/` total approximately .45 MB, including the projected 845 top-eight rows. All raw competition-reference observations in the saved reports are aggregate counts or digests.

```sh
scripts/host/cpujob --mem 3G --threads 2 --time-limit 45s --name refs-check -- env CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q tests/test_v33_reference_ceiling.py
scripts/host/cpujob --mem 3G --threads 2 --time-limit 32s --name refs-inventory -- env CUDA_VISIBLE_DEVICES='' .venv/bin/python -m scripts.v33.reference_ceiling_inventory
scripts/host/cpujob --mem 6G --threads 2 --time-limit 110s --name refs-coverage -- env CUDA_VISIBLE_DEVICES='' .venv/bin/python -m scripts.v33.reference_ceiling
scripts/host/cpujob --mem 3G --threads 2 --time-limit 52s --name refs-windows -- env CUDA_VISIBLE_DEVICES='' .venv/bin/python -m scripts.v33.reference_ceiling_windows
scripts/host/cpujob --mem 5G --threads 2 --time-limit 72s --name refs-analogue -- env CUDA_VISIBLE_DEVICES='' .venv/bin/python -m scripts.v33.reference_ceiling_pairs
scripts/host/cpujob --mem 5G --threads 2 --time-limit 52s --name refs-center -- env CUDA_VISIBLE_DEVICES='' .venv/bin/python -m scripts.v33.reference_ceiling_center
scripts/host/cpujob --mem 5G --threads 2 --time-limit 52s --name refs-calibrate -- env CUDA_VISIBLE_DEVICES='' .venv/bin/python -m scripts.v33.reference_ceiling_fit
scripts/host/cpujob --mem 4G --threads 2 --time-limit 47s --name refs-transfer -- env CUDA_VISIBLE_DEVICES='' .venv/bin/python -m scripts.v33.reference_ceiling_decisions
```
