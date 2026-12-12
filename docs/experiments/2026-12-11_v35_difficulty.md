---
date: 2026-12-11
line: v35
arm: difficulty
status: completed
result: "At four choices with the raw leader, 1,001 matched Direct scans had gap ≤1 in .8456 of draws versus .2383 fit. Source-only guard covered 3/2,053 Direct and 2,530/2,998 local scans. No outcomes."
topics: eval-protocol, forward-model, instrument-shift, shortlist, prior-shift
code: scripts/v35/difficulty.py
scratch: data/tmp/v35_difficulty_20261211/
---

## 2026-12-11: difficulty (v35)

### 2026-12-11 · Locked observable competition controls

[37097](2026-12-11_v34_nomination-hold.md) reported raw FoldA .98939 MRR on 2,998 complete measured cells' scans with ≥4 choices. [37006 and 37032](2026-12-11_v34_slate-judge.md) used every acquisition on a stage-selected 845-owner proposal panel, allowed misses and initially supplied instrument zero. These experiments differ in label availability, retrieval, acquisition, competition and metric. The score gap cannot be attributed directly. Compare **unlabelled observations only** on the [fit](2026-12-11_v34_nomination-grid.md), local component 0 and [instrument-corrected 845](2026-12-11_v35_slates.md) grids. The [pair selection audit](2026-12-11_v34_nomination-bias.md) motivates counting whole cells without conditioning on partner identities. Records search for difficulty and uncertainty did not find the same equal-width comparison.

Use only raw Forward logits rounded to .001 nat, the top two's selected ion support intersection over union, number of selected ions, precursor m/z, signed charge, measured instrument and mean positive collision energy. Logit ambiguity means top gap ≤1 nat. Raw top softmax share characterizes concentration without implying calibrated probability. Include all 27,292 fit and 6,408 local-zero scans, and 2,053 scans over 845 owners. Primary comparison uses width ≥4, one decision per scan. Report full input summaries and both W1 scan and owner-weighted coverage. No grades, labels, assignment positions, identities, grouping identifiers, historical scores, proposal routes or mask predictions in any detector input. Candidate order cannot break evidence ties. Missing energy, empty support and ambiguous top-two membership are explicit.

Separate width through exact order statistics. On every eligible scan estimate the chance of gap ≤1 after keeping the highest raw logit and thinning to three uniform rivals without replacement. Also calculate the corresponding chance under four uniformly drawn candidates including no guaranteed leader. Neither operation can simulate recovery of a missing answer. For a covariate check use nearest scans in fit components 1–3 at the same charge and instrument, cap m/z ratio at 1.10, mean energy difference at 5 recorded units, selected peak count difference at 8 and top-two support overlap difference at .10. Report matched counts, reuse, original and width-four ambiguity. Additional overlap check includes the logit gap to within 1 nat. Matching the gap is a support diagnostic only.

Freeze a label-free scan guard using fit scans of width ≥4. Compute maximum scaled differences on the five continuous terms, then distance to the nearest fit reference in the same charge and instrument. Calibrate distance at the finite 95th percentile of fold 4, with folds 1–3 as reference. Require at least the reference 10th-percentile logit gap, complete acquisition support, a unique top pair of candidates and finite overlap. Report coverage at the distance and combined gates and raw top shares ≥.50 and ≥.90. No threshold selected on local zero or development. Report how many 845 owners have any, a majority or all scans covered. These counts flag unsupported inputs. No labels means no accuracy, risk calibration, paired-RR claim or deployment authority.

Predict higher W1 ambiguity than local zero, including at least .05 excess after leader-preserving width reduction for scans with matched acquisition and support, and at least 20 percentage points less combined guard coverage. Expect >70% guard coverage on the local ≥4 split. Fixed-population descriptive counts only. Run CPU-only under cpujob one CPU/3G/28s, 0 GPU. Lower bound one signed projection read ~700 MiB and 36k scan reductions, ~1 CPU-s, ~.4 GiB resident for imports and mapped support. Budget 3–12 CPU-s (<.004 CPU-h), ~1.3 GiB RSS. Tiny fixtures one CPU/2G/18s, predict 1–5 CPU-s, .45 GiB RSS against ~.8 CPU-s and .2 GiB import minimum. Persist only an aggregate diagnostic and the compact anonymous fit reference.

### 2026-12-11 · Measured gaps after width and support controls

37220 passed four tests including tie, permutation, exact subset enumeration, unsupported inputs and owner reduction. 37221 [report](../../data/tmp/v35_difficulty_20261211/report.json) SHA-256 `1bf92d3b9ef797b61a3b5cedcdf9011f95e06bdecd8925dcaa5020540a825303`, 2.45 CPU-s, 1.03 GiB process RSS, .317 GiB anonymous. No GPU. [Runner](../../scripts/v35/difficulty_read.py) authenticates measured-domain FoldA inputs. Raw here means `ll_fwd` at the scan level. Peak support requires match, positive predicted and observed weights and no missing flag. Inferences concern the fixed scans and the stated rival sampling schemes.

| Scan population | N | Median gap | Median raw top share | Gap ≤1 | Gap ≤1 retaining leader + three rivals | Gap ≤1 drawing four uniformly |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fit all | 27,292 | 2.981 | .9230 | .1532 | — | — |
| Local all | 6,408 | 3.057 | .9322 | .1517 | — | — |
| Fit K≥4 | 13,730 | 2.374 | .8154 | .1750 | .1081 | .3213 |
| Local K≥4 | 2,998 | 2.354 | .8172 | .1768 | .1165 | .3043 |
| Direct | 2,053 | .032 | .0516 | .9912 | .8361 | .8628 |

Direct has 499 negative scans, fit K≥4 only 234. Direct precursor m/z p90 is 762 versus 354. Both median energies equal 40, but 401 Direct scans lack positive energy, zero in the multiway source. Direct peak count p10 is 9 versus 48, top-pair overlap median 1 versus .923. 100 Direct scans have undefined overlap including 81 boundary ties. Leader-retained four-way ambiguity by Direct instrument is .8500/.7771/.8391 for domains 0/1/2.

| Target and cumulative matching requirements | Matched | Distinct fit | Effective fit by reuse | Leader + three, target | Leader + three, fit | Difference | Uniform four difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Local acquisition | 2,994 | 403 | 264 | .1167 | .1453 | −.0286 | +.0194 |
| Local with support | 2,964 | 2,073 | 1,499 | .1156 | .1037 | +.0119 | +.0120 |
| Local with gap | 2,930 | 2,375 | 2,019 | .1150 | .1127 | +.0023 | +.0001 |
| Direct acquisition | 1,051 | 613 | 282 | .8442 | .1250 | +.7192 | +.6157 |
| Direct with support | 1,001 | 631 | 337 | .8456 | .2383 | +.6073 | +.4948 |
| Direct with gap | 929 | 343 | 146 | .8464 | .7222 | +.1242 | +.1232 |

Direct's nearest fit scan repeats up to 24 times with the support match and 35 times after adding the gap. Median top gap after gap matching is .026 versus .049, with observed top shares .0529 versus .4928. The four-choice difference survives the exact width controls. This does not separate candidate quality, family structure, acquisition and answer omission or prove the source of an outcome gap.

The [anonymous reference](../../data/tmp/v35_difficulty_20261211/detector.npz) SHA-256 `c07f8a7a82639d7ca5b092e39a5b4c2a8962c2dfb5afa304e691dbdfe9502f9c` retains 10,265 complete scans. [Detector](../../scripts/v35/difficulty.py) uses maximum scaled distance ≤.62003 and gap ≥.5186. Fold 4 accepted 2,952/3,456. Local accepted 2,530/2,998 (84.39%), 2,313 at ≥.50 top share and 932 at ≥.90. On Direct, distance alone passed 754, gap alone 49, jointly **3/2,053** (.146%). Across 845 owners, three had any accepted scan, one a majority and one all. The equally weighted owner mean accepted fraction was .237%. Only five scans reached .50 top share and zero .90. None reached .50 and passed both requirements. Use rejection to flag extrapolation from measured choices. Success does not certify correctness. This guard has effectively no positive coverage here. The near-perfect internal separation cannot establish transfer.

### 2026-12-11 · Sensitivity to retaining the leading candidate

37221 leaves open whether most of the change comes from a single unusually strong leader in measured cells or a compressed distribution across Direct keys. Check uniform [provenance](2026-12-11_v35_provenance.md) scoring for both library roles. Bind the same acquisition and support matches as 37221. Recheck leader plus three and uniform-four ambiguity. At every K≥4 compare random subsets of exactly three scores retaining the raw leader and drawing two remaining uniformly versus drawing three uniformly after dropping a single maximal score. Also compare leader versus one rival, and two uniform nonleaders. Scores suffice even for ties. The omitted score's unknown identity cannot establish whether this simulates a true miss. No labels, no adjustment of guard or matching.

Predict uniform-schedule four-way values differ by <.01 absolute from 37221. Expect at least .30 more ambiguity without the leading key at width three on fit and local, versus <.10 absolute on Direct. This follow-up is exploratory. CPUjob 1 CPU/3G/24s, 0 GPU, predict ~3 CPU-s (.001 CPU-h), 1.1 GiB RSS versus measured 2.45 CPU-s/1.03 GiB for the original observations. Additional cost one anonymous score vector per role and two sorted reductions per scan, <.2s and 15 MiB. Fixtures 1 CPU/2G/18s, predict ~1 CPU-s and .25 GiB against imports near .8 CPU-s/.2 GiB.

### 2026-12-11 · A distinctive top score and compressed alternatives

37239 passed all five [fixtures](../../tests/test_v35_difficulty.py). 37240 [secondary read](../../data/tmp/v35_difficulty_20261211/leader.json) SHA-256 `f99bdc202f7fc3be41903d718bd96bd4fb85efcc2786f6a7e3ef6b98df2b7373`, 2.17 CPU-s, 1.05 GiB RSS, .475 GiB anonymous. Using uniform scoring schedules changes the four-way ambiguity estimates by ≤.0021, including the matched reads. All columns give the exact probability of a gap ≤1 nat after drawing uniformly without replacement subject to the indicated condition.

| K≥4 scan population | Leader + two | Three nonleaders | Leader + one | Two nonleaders |
| --- | ---: | ---: | ---: | ---: |
| Fit | .0770 | .6111 | .0422 | .4998 |
| Local | .0829 | .6157 | .0449 | .5064 |
| Direct | .7531 | .7830 | .5719 | .6052 |
| Direct matched on acquisition and support | .7533 | .7553 | .5537 | .5569 |
| Fit matched to the preceding 1,001 Direct scans | .1615 | .4721 | .0833 | .4106 |

Removing the top score increased three-way ambiguity .5341 in fit, .5328 in local and .0299 on Direct. Among matched observations the Direct excess over fit fell from .5918 to .2832. Thus a distinctive score in the measured choices explains part of the gap under this intervention. Among the remaining scores Direct alternatives still separate less. Neither a missing correct answer nor its presence was identified. For a more representative test, preserve actual retrieval competition and include scans without a distinctive peak in candidate likelihood. The source-only guard should accompany any result relying on measured nominations for transfer evidence.

Run [original](../../scripts/v35/difficulty_read.py) then [secondary](../../scripts/v35/difficulty_leader.py) via `scripts/host/cpujob --mem 3G --threads 1 --name v35-difficulty --time-limit 28s -- env CUDA_VISIBLE_DEVICES='' .venv/bin/python -u -m scripts.v35.difficulty_read` and the same wrapper with `--time-limit 24s` and module `scripts.v35.difficulty_leader`. Both protect existing output. The second consumes the signed first report, including its measured process usage, so a new independent run requires binding the new report digest. Scratch is 619,078 bytes for the three cited files.
