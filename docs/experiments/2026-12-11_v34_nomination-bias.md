---
date: 2026-12-11
line: v34
arm: nomination-bias
status: completed
result: "13,730 multiway fit queries. Candidate-only .16293 chance. Restricting to 1,252 near queries gives .42652 by order or Morgan alone. Residual low-bit accuracy .89798→.24111 with double arithmetic, Δ−.65687 [−.66826,−.64576]."
topics: eval-protocol, prior-shift, shortlist, instrument-shift
code: scripts/v34/nomination_bias.py
---

## 2026-12-11 · Preregistered measurement-only adversaries

[36921 nomination](2026-12-11_v34_nomination.md) gives every acquisition in each formula, acquisition and source cell every measured drawing in that cell exactly once. [The paired roster](2026-12-11_v33_paired-ion-teacher.md) selects pairs greedily by fingerprint similarity and stores them in decreasing similarity order. The [instrument study](2026-11-22_omni-scale_physics-keyed-omni-retrain-no-domain-token.md) found little chemistry prior from peak count in a different setup. [Selection calibration](2026-12-11_v33_response-confidence.md) found important task drift despite matched measurements. This check asks which parts of a multiway decision are predictable without matching the structure to the acquired peaks.

Use only local training folds 1–4 from d1911516, 13,730 queries in complete cells of width ≥4. No external scoring, local fold zero, historical labels or training on development outcomes. Report top-1 and reciprocal rank with fractional credit for exact ties. A fixed candidate preference shared across scans must have mean top-1 exactly cells/queries and mean reciprocal rank sum of the per-cell harmonic numbers divided by queries. Prove on the actual CSR, including lexical ordering of candidate keys, available path multiplicity, paired similarity, nearest Morgan neighbour and instrument-conditioned chemistry. A deliberate unsafe control reveals which two drawings have archived scores, with top-1 exactly .5. A second reveals the query index in the source order, recovering all targets. These channels are forbidden from real fitting.

Measure the same rules after selecting queries whose original pair has Morgan ≥.5, preserving every rival. Predict more than .10 gain over nominal top-1 chance from source order alone because some qualifying pairs share their cell with lower-similarity pairs. Also measure all queries in any qualifying cell to isolate the selection. Use an exact permutation null conditional on the retained labels in each cell. This averages over every assignment of those labels to the retained acquisitions. Any query-blind rule must have zero excess, even for selected queries. Report top-1 excess and 95% component bootstrap intervals for scan-aware comparisons. Randomized independently permuted query and candidate order must leave all nonpositional grades unchanged.

Train fixed small histogram-boosted adversaries across four component folds. One uses chemistry, candidate neighbourhood and shared conditions only, one adds scan peak count and intensity summary without matching individual masses. No scan ID, original position or pair similarity in these learned adversaries. Predict <.05 top-1 increment over chance for the latter. Compare instruments, width bands and out-of-fold variation. On the signed [nomination tape](2026-12-11_v34_nomination-grid.md), evaluate raw match count, raw Forward, and an adversary using least-significant floating-point bits only. Also predict the archived rival among incorrect columns only, testing a potential signature of reusing old BF16 scores. Such predictability alone does not identify a numerical leak because archived rivals were selected by chemistry. Predict match count improves on the scan summary and low bits alone stay within .03 of chance. Each bootstrap resamples connected components, conditioning on the fitted scores. No model promotion or calibration choices from this audit.

CPU only via cpujob. Fixtures one CPU 3G, ~2–8 CPU-s and .6 GiB RSS against ~1 CPU-s and .25 GiB minimum. Metadata and chemistry job two CPUs 4G. Minimum one verified roster, one graph lookup per distinct owner and 112,684 candidate slots, plus histogram fits, ~3 CPU-s and .7 GiB resident. Predict 7–30 CPU-s (.002–.009 CPU-h), 1.6 GiB RSS and <1 GiB anonymous. Incremental evidence check when available two CPUs 5G. Minimum one authenticated tape and one reduction over its ion slots, ~4 CPU-s and .9 GiB including imports. Predict 10–40 CPU-s (.003–.012 CPU-h), ~2.2 GiB RSS and <1.6 GiB anonymous. No persistent data products or GPU work.

### 2026-12-11 · Selection shortcut and numerical alarm

37072 passed four fixtures, 0.88 s and .15 GiB anonymous. 37075 took 7.02 CPU-s in scope, 1.49 GiB process RSS and .262 GiB anonymous. 37076 used authenticated 6e4de7cb from 37031 and took 9.84 CPU-s in scope, 1.15 GiB process RSS and .685 GiB anonymous. Complete cohort 13,730 queries, 2,237 cells, 1,230 components. Near 1,252 queries, 534 cells, 396 components. Closing those cells brings the query count to 4,306.

| Top-1 | All | Near | Near permutation null | All in near cells |
| --- | ---: | ---: | ---: | ---: |
| Uniform | .16293 | .15474 | .15474 | .12401 |
| First slot | .16293 | .42652 | .42652 | .12401 |
| First key | .16293 | .17173 | .17173 | .12401 |
| Most stored paths | .16293 | .10756 | .10756 | .12401 |
| Highest original-pair similarity | .16293 | .42652 | .42652 | .12401 |
| Closest Morgan neighbour | .16293 | .42652 | .42652 | .12401 |
| Forbidden archive flag | .50000 | .50000 | .42652 | .50000 |
| Forbidden query rank | 1 | 1 | .42652 | 1 |
| Matched peak count | .44949 | .29286 | .25710 | .36150 |
| Forward raw | .98128 | .87300 | .42183 | .95448 |
| Low mantissa bits | .91851 | .72611 | .41084 | .87380 |

Full top-1 gains [95% component bootstrap] over chance for count +.28656 [.27828,.29577], Forward +.81835 [.81215,.82457], low bits +.75558 [.74757,.76345]. Near count gain over its *conditional* null +.03576 [.02356,.04761]. The chemistry and chemistry plus scan-summary trees both returned chance. Every univariate feature is exactly balanced in this construction, so a greedy tree may never split to learn a real interaction. Predict scan summary can beat chance with explicit products. The archival-rival adversary among negatives gave .32389 vs .20388 chance, +.12000 [.11105,.12854].

### 2026-12-11 · Follow-up checks before execution

Add explicit products of candidate chemistry deviations from the competing set's mean with query-only peak and intensity summaries. Do not use other scans for feature normalization. Repeat the same folds and metrics, predicting a positive gain. Decompose the numerical alarm by channel and restrict the test to the two original archived columns of each query, where source provenance is identical. If numerical evidence is mostly due to the reuse flag, expect little discrimination within that pair. Alternatively saturated or clipped values from physical inference re-encode actual signal in their mantissas. Check low bits of globals alone, individual observed channels, physical clipping frequencies, and physical evidence alone vs adding low bits for identifying the archived rival among incorrect choices. Predict substantial signal remains within the archived pair, strongest on posterior or clipped log residual. Remaining numerical discrimination is not by itself evidence of leakage. Specify the mixed-provenance comparison as a sensitivity analysis.

Same caps. Metadata minimum ~7 CPU-s and 1.49 GiB, predict 8–22 CPU-s and 1.7 GiB. Numerical minimum ~10 CPU-s and 1.2 GiB, predict 17–58 CPU-s (.005–.017 CPU-h), 1.9 GiB RSS and <1.5 GiB anonymous. Fixtures as above. No new data outputs.

### 2026-12-11 · Low bits concentrate on intensity error

37135 passed five tests in .90 s, .15 GiB anonymous. 37141 took 16.65 CPU-s in scope, 1.48 GiB process RSS and .339 GiB anonymous. The explicit interactions produced .19170 top-1 vs .16293 uniform, +.02877 [.02297,.03415], .41477 reciprocal rank vs .38734. Near .18261 vs .16520 conditional null, +.01741 [.00601,.02905]. Width 4 .28765 vs .25000, width 6–8 .17506 vs .15046, width ≥10 .09871 vs .07569. timsTOF dominates with 13,202 queries, .18954 vs .16035. Orbitrap .24630 vs .22782 on 496. qTOF has only 28 and ITFT only four. Fold excesses were +.02725, +.02748, +.03551 and +.02556. The scan summary contains some genuine prediction signal without an individual ion assignment.

37138 took 23.90 CPU-s in scope, 1.15 GiB process RSS and .577 GiB anonymous. On full and paired-only columns respectively, raw Forward .98128 and .98576. The same low-bit predictions restricted to the two archived columns scored .95379 (full .91851). Individual low-bit classifiers scored .89798 full and .94257 pair on intensity residual alone, .40897 and .78023 global bits, .38888 and .70758 posterior bits, .54164 and .78358 likelihood-ratio bits. Individual bits for channels 3,4,5,8,13 scored .181–.214 full. Counts of clipping events reached .51794 and .77972. For recognizing the archived rival among negatives, physical summaries scored .38568, adding bits gave .38443, change −.00126 [−.00550,.00333]. These tests supply little evidence for a provenance advantage from residual bits. [37117](2026-12-11_v34_nomination-audit.md) independently found the measured weight vector sometimes varies across candidates for a single query. That separate channel still requires its own control.

### 2026-12-11 · Floating arithmetic control before execution

The [physical scorer](../../src/casmi/v33/joint_forward_pairformer.py) forms log observed intensity minus log predicted intensity at single precision. If two logs nearly coincide, their difference can have a small magnitude with exact trailing zero bits inherited from the larger operands. Recompute this residual from one candidate-invariant observed weight per scan and peak, averaging all offered copies, and the candidate's predicted probability. Preserve zero for missing predictions. Compare original residual low bits with CPU logs and subtraction in float32, double logs and subtraction rounded once to float32, and double without ±10 clipping. Check how often three low bits are zero in absolute-error bands below .5, .5–2, 2–5 and 5–10. Predict single-precision arithmetic reproduces most discrimination while double reduces top-1 by at least .15. Use the same training-only roster, component folds, probe and caps. CPU-only, minimum one authenticated tape and four small fits, ~4 CPU-s and 1.15 GiB process RSS. Predict 8–24 CPU-s (.002–.007 CPU-h), 1.65 GiB RSS, <1.2 GiB anonymous.

### 2026-12-11 · Arithmetic explains the dominant low-bit effect

37176 passed six tests, 1.01 s and .13 GiB anonymous. 37177 consumed 3.38 CPU-s in scope, 4.06 CPU-s process, 1.18 GiB process RSS and .619 GiB anonymous.

| Log-intensity error low-bit classifier | Full | Original two slots | Fraction low three bits zero at absolute error (0, .5) | At [5, 10) |
| --- | ---: | ---: | ---: | ---: |
| Stored residual | .89798 | .94257 | .99515 | .15144 |
| Common weights, CPU float32 logs and subtraction | .90144 | .94548 | .99547 | .15148 |
| Common weights, float64 until final storage | .24111 | .57910 | .12511 | .12509 |
| As above, no clipping | .20800 | .54829 | .12511 | .12509 |

Rounding only once lowered accuracy by .65687 [.64576,.66826] compared with stored values. The strong bit signal recurs with common measured weights and only single-precision arithmetic. Subtracting similar log probabilities preserves their coarse absolute spacing in a much smaller result, exposing its magnitude through trailing zeros. Clipping and support counts still affect the remaining bit probes. This result concerns a deliberately constructed adversary, not the utility of dropping accurate intensity residuals. Preserve the physical features and remove avoidable source distinctions. The separate weight-signature comparison belongs to the [independent audit](2026-12-11_v34_nomination-audit.md).

### 2026-12-11 · Same scoring schedule as a further negative control

[Uniform scoring](2026-12-11_v35_provenance.md) will reissue the multiway candidates under a common schedule. Rerun the frozen numerical probe design on its authenticated fit role only. Hold out the same local components in folds 1–4. Predict the residual bit classifier stays within .02, and a former paired rival remains predictable from physical evidence despite uniform scheduling. This would attribute that predictability to the measured task and pairing distribution. Confirm no local fold zero consumption. Budget ~15–44 CPU-s (.005–.013 CPU-h), 1.6 GiB RSS, <1.3 GiB anonymous in cpujob 5G / 2 CPUs, no GPU. Minimum near 14 CPU-s and .8 GiB RSS for one pass and the fixed classifiers. No scoring of development answers.

### 2026-12-11 · Uniform recomputation and use

37199 passed seven fixtures in 1.14 s, .10 GiB anonymous. 37207 took 22.78 CPU-s in scope, 23.53 CPU-s process, .828 GiB process RSS and .355 GiB anonymous on 01677907, the authenticated fit role. All 112,684 multiway candidate slots now used the same scheduling rule. Top-1 on raw Forward .98114, all low bits .92058 and residual low bits .89913. The rival of the original greedy training pair was still recognizable among incorrect candidates, .38669 from physical summaries vs .20388 chance. Adding low bits produced .38248, change −.00421 [−.00858,.00037]. Recognizing an originally paired rival therefore does not require mixed scoring schedules. None of this establishes absence of other shortcuts.

The exact null is useful for a selected cohort. Fix candidate predictions and permute the retained answer identities uniformly over retained scans within each matched cell. For each scan the expected score is its mean credit on those retained identities. This leaves the candidates in place and conditions out any fixed structure preference, including one that identifies exactly which candidates survived a filter. A query-independent top-1 rule can attain at most active cells divided by retained scans, since each identity appears once as the answer. On the near slice this is 534/1,252, exactly what the first position or closest Morgan neighbour achieves. On complete cells every such rule has the same expected top-1. The permutation test reindexes queries and scores together and checks tie handling. It does not establish order invariance of an unrelated model.

Keep complete matched cells as the primary experiment. If a question concerns close alternatives, activate cells containing a close pair and grade every scan in each, or add the retained-identity permutation null to the selected-scan read. Keep original pair identifiers and score source out of the reader. Randomize queries and candidate order separately, pool input weights consistently across candidates and retain physically meaningful intensity errors. Neither current aggregate accuracy nor the estimated prior is a transfer estimate to a menu with catalogue and generated alternatives.

[Runner](../../scripts/v34/nomination_bias.py), [feature readers](../../scripts/v34/nomination_bias_features.py), [fixtures](../../tests/test_v34_nomination_bias.py). Reproduce through `scripts/host/cpujob --mem 5G --threads 2 --name v34-bias-replay --time-limit 77s -- env CUDA_VISIBLE_DEVICES='' POLARS_MAX_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PWD/.venv/bin/python" -u -m scripts.v34.nomination_bias`. Omit flags for chemistry and acquisition controls. Use `--grid-sha 6e4de7cba2cfd365bbbc0dfbda08fd6e07ce2ef02b926698a80c49b74dc4b28c` for original evidence, add `--reconstruct` for precision, or use `--grid-sha 016779078d797e14abd91d26dd9d70cf68aa8566daa7fcdb818a59ec3cf74e4a` for uniform fit evidence.
