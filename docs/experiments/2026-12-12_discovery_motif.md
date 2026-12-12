---
date: 2026-12-12
line: discovery
arm: motif
status: completed
result: "Conditional motif objective on 18,038 supplied +.00062 [−.00335,+.00460], 1,438 raw −.00293 [−.01541,+.00956]. Marginal bit gain +79.39 nats but formula log loss rose .0677 on 1,310 admitted."
topics: inverse, training-recipe, retrieval-recall, dev-panels, eval-protocol
code: scripts/discovery/motif_bank.py, scripts/discovery/motif_fit.py, src/casmi/inverse/motif.py
scratch: data/tmp/discovery_motif_20261212/
---

## 2026-12-12 · Which structures remain plausible at the same formula?

Search for uncertainty, motifs, rival, variable bits and Fisher information found [the gradient estimator](2026-12-12_discovery_risk.md), [older formula priors](2026-11-27_specworld_substructure-v1.md) and [complete FIT inventories](2026-12-12_discovery_rel-bank.md). No exact census of variable coordinates for this FIT release was found. [39071](2026-12-12_discovery_observed-anatomy.md) measured how the explicit channel of one Structure reader loses 94% of its atom-pair target slope after centering on actual formula alternatives on 38 exposed natural products. The 670 offered Enveda-180 controls retain 60%. The model may be paying a large part of its supervision to predict broad chemistry while genuine structural distinctions remain unresolved.

### Frozen comparison

Test [the conditional motif idea](../ideas/motif-frequencies.md) against [the original Structure reader](2026-12-12_discovery_adaptive-grade.md), including every reported arm. Preserve the original spectra, architecture, optimizer, 24 passes and 1,680-step rotation schedule, in-batch and catalogue losses, same-formula measured pair loss, scoring geometry, candidate enumeration and tie policy. Both new models stand alone. Change only their auxiliary bit objective. No source, document, query, acquisition identifier or observed grade enters the network. Only the physical FIT complement of 70,902 owners and 424,020 scans trains it. Include every measured drawing in the objective, including the 1,790 whose keys are absent in the physical catalogue. An explicit target varying from an indexed drawing can add noise and is measured separately where possible.

For the 18,957 composition groups, count set bits of the current 31,835,794 native representatives after excluding the later member of the two known aliases in FIT (documented [certificate exceptions](../data.md)). Treat all candidates as equally eligible for this statistic. No negative sampling, observed test responses, retrieval outcomes or answer indices enter the census. Count a coordinate only when it varies. Any group with one structure contributes no conditional loss. Save exact uint16 counts because the authenticated layout's maximum width is 43,743. The 28 singleton inventories remain in the data and every retrieval loss.

Write p for the mean presence over distinct representatives, x for the reader's log-odds residual, y for the measured FIT bits and V_c for the sum of p(1−p) over channel c. Global loss is the existing Bernoulli cross entropy on FIT prior logits plus x. All bit losses sum over channels then divide by 9,216, retaining the weight of 64 in the original objective.

* **conditional** replaces the global loss by Bernoulli cross entropy on logit(p)+x, with every constant coordinate excluded.
* **balanced** takes half the original loss and half the same conditional loss, with each conditional channel weighted by (n−1)/n times sqrt(V_global / (4 × (V_c + 1))). V_global sums the global FIT prior variances and n is the number of distinct alternatives including any matching key. For a uniform candidate, V_c is the expected squared norm of the channel's logit gradient at x = 0. This matches four channel budgets to the starting global gradient scale. One extra natural unit of variance regularizes tiny groups and the prefactor accounts for drawing the same candidate twice. The two changes in this second arm are coupled, so a difference cannot attribute them independently.

### Predictions and gates before fitting

18,038 owners and all 88,171,434 supplied-formula positions, including 446 absences, paired family uncertainty as in [validation](../validation.md). Baseline and both treatments get exact standalone RR@25, paid and first counts. Report both with and without potential unlabeled rotation contacts and the additional limitation of FIT catalogue exposure. The complete candidate frequency statistic can expose unlabeled receiver structures whenever the formula was seen at FIT. Preserve these outcomes. This is development, with no access to the reserve or board claim. Predict conditional −.006 and balanced +.002 RR vs Structure. Predict balanced is better on the receiver and conditional has larger mismatch risk on raw search.

If either arm preserves overall retrieval within .004 RR or gains in a chemistry or close-rival subset by at least .005, test both on all 1,438 previously opened prospective raw owners with full original search. Otherwise send both results to the lead for a decision on transfer expense. Score the fixed evidence policy standalone before any conditioning and measure the same-formula diagnostic separately. Do not use any labels to form the menus. Expected raw change conditional −.004, balanced +.003 and NP within-formula +.011 for balanced, with substantial 38-owner uncertainty. No historical sealed access, no visible test or Kaggle use.

### CPU release and verification budget

Reuse [the two monotone FIT files](2026-12-12_discovery_rel-bank.md) and bounded descriptor reads, with independent workers owning disjoint groups, no replication. Read each eligible structure once. Analytic floor 36.68 GB input at 4.2 GB/s (~9s), 31.84M × ~1µs sparse counting per row (~32 CPU-s from 39071), 349.4 MB count output, verification and imports ~.4 GiB. Profile 1/16 interleaved real ranges and parity first. cpujob 4 CPUs 4G cap 43s, predict 5–15 CPU-s (.0042 CPU-h), 1.5 GiB RSS and 1.0 GiB anonymous. Full 4 CPUs 4G cap 74s, 35–58 CPU-s (.0162 CPU-h), 2.1 GiB RSS and 1.5 GiB anonymous. Isolated CPU train-policy validation, target support check, plan, fixtures and checks per job 2 CPUs, 3G cap 39s, 3–15 CPU-s, 1.5 GiB RSS and 1.0 GiB anonymous vs ~.5 GiB imports. GPU only via prior approval and mlq after measured verification.

### 2026-12-12 · Bank range checks

39133 passed five edge and alias fixtures, .47 GiB anonymous. 39135 stopped before reading any candidates on calling the integer dtype limit as a function. Use the NumPy integer maximum attribute and repeat the same profile.

39140 checked 1,205 groups and 2,016,491 representatives with sampled literal unpack parity. 2.08 s total including 1.54 s reading files and .17 s waiting for parallel counts. 4.82 CPU-s, 1.09 GiB process RSS, .69 GiB anonymous. Cold extrapolation 24.4 s for nonconsecutive descriptor reads and 33 s with conservative counting. Proceed with the full census under the same CPU count and a tightened 3G cap, 58s including verification and output.

### 2026-12-12 · Complete isolated FIT release, 39143

[Signed moments](../../data/tmp/discovery_motif_20261212/moments/receipt.json) 6a819f25880fee8b2c6322027cf252f79c6cd1eb66cb2eab91da7b5d867bc08a. All 31,835,794 rows processed exactly once in 12.02 s, 9.23 s direct reads and 2.65 s on the critical path waiting for workers. 38.63 CPU-s, 1.35 GiB RSS and .94 GiB anonymous. 127,895,432 varying group coordinates. The [FIT-only diagnostic](../../data/tmp/discovery_motif_20261212/audit.json) 39147 counted 89,155,856 constant coordinates across repeated owners and 14,625 disagreeing measured bits on 1,672 owners. These may include alternate drawings or absent keys. Both treatments still see every active truth on a varying coordinate, 20,047,085 of 20,351,551. 28 owners have singleton inventories. No FIT or receiver answer slot was loaded. 2.68 CPU-s, 1.48 GiB RSS, 1.12 GiB anonymous.

### 2026-12-12 · Matched fits

39156 seven fixtures passed, .44 GiB anonymous, including exact conditional gradients against formula frequencies and invariance of constants. 39157 signed plan 7bc93e10b00b5a31bb67656d458e456d0dd6652a47a9e2b530d01f921a6bf0d0 and source df8de5bf5ec5241d91eb08187a53d84a542c180d5bc611b12fc8bee1f158d8f2. The GPU kernel reads uint16 counts for each physical owner group and fuses the loss with its derivative. It retains one dense derivative and nine partial losses per owner. Before capture compare both forward and gradient values to direct binary cross entropy on 50 real examples including the smallest and largest groups plus padding.

Use approved mlq priority 2 with gpuscope, two CPUs, no exclusive lease, after 39151. The previous identical geometry [38350](2026-12-12_discovery_adaptive-fit.md) ran 24 passes in 25.36 GPU-s. Two passes each over both arms require ~4.2s of steady compute plus ~5s input transfer, .35 GB moment transfer, compilation, checks and capture. The extra per-step memory floor is one 1024 × 9216 × 2-byte count read (~19 MB), logits, targets and gradient (~113 MB) with the prior resident in cache. Profile 18–28 GPU-s, .008 CPU-h, peak process RSS 2.9 GiB and anonymous 1.9 GiB, 15–17 GiB allocated / 20–22 GiB reserved. 4G host, 22G GPU, limit 39s. If parity and costs agree, expect 60–78 GPU-s, .022 CPU-h, static controller + worker weights .8 GiB, peak process RSS 3.4 GiB, anonymous 3.1 GiB and 22 GiB reserved. Full job 5G/22G and 102s with allowance for concurrent GPU work. Original forecasts recorded before profile. Add ≥4 oxygen and N-free diagnostics using formula directly on the supplied population and on opened prospective assignments if transferred.

### 2026-12-12 · Profile and release decision

39186 passed nine fixtures. 39163 finished both real passes for each model. Maximum absolute gradient error 2.91e−11 against direct PyTorch in both treatments including extreme group counts and padding. Loss differences 9.54e−7 and zero. Input materialization 7.38 s, total worker 16.95 s, 17.10 CPU-s, 2.48 GiB RSS, 1.4 GiB anonymous, CUDA 14.69 GiB allocated and 20.16 GiB reserved. Warm epoch 1.04576 vs 1.04597 s. The inferred 50.2 s training floor matches the original. Proceed with both full fits under the registered budget.

### 2026-12-12 · Frozen weights and issue costs

39191 [fit](../../data/tmp/discovery_motif_20261212/fit/fit.json) 47ba02ff4599ea5165f882995462e698b2b1b0b7fade8378d50856bee4f7cd56. Exactly 1,680 updates each. Epoch sums 25.94 and 25.14 s, worker elapsed 63.37 s including 9.93 s upload, 65.63 CPU-s across controller and worker in the scope. Controller RSS 3.83 and worker 2.71 GiB, sampled anonymous 2.51 GiB. GPU 14.69 allocated and 20.16 GiB reserved. Final rotating inventory NLL .02586 and .02627 vs .02699 [original](2026-12-12_discovery_adaptive-fit.md). This addresses sampled FIT rivals only.

[38682](2026-12-12_discovery_trajectory.md) established 41.72s for three models over this receiver. Reuse the same shared projection implementation, 20,785,817 physical rows, 88,171,434 comparisons per model. One input of 23.94 GB at 4 GB/s is ~6s, projection floor ~26s for two via the measured identical training-family throughput. Profile the registered three windows of 32 tiles first under priority 2 mlq with gpuscope, 4G host, 8 GiB device, two CPUs, limit 33s. Expect 9–18 GPU-s and .005 CPU-h, 2.8 GiB process RSS and 1.6 anonymous, 5–7 GiB reserved. Full issue if parity passes at 35–55 GPU-s, .016 CPU-h and same memory with 78s cap for device contention. CPU order commit 2 CPUs, 3G cap 37s, 5–12 CPU-s, .0034 CPU-h, 1.5 GiB RSS and .9 GiB anonymous. The floor includes 705 MB of values read twice plus imports and 176M physical positions. Separate grade through cpujob 2 CPUs, 4G cap 53s, 7–21 CPU-s (.0059 CPU-h), 2.3 GiB RSS, 1.3 anonymous. Minimum 6–9 CPU-s from previous grade scans and 1.4 GiB RSS.

39220 compared the real packed sweep with independent native matrix arithmetic on first tiles. All three windows passed at .437/.425/.393 s, 5.72 CPU-s, 1.86 GiB RSS and 1.14 anonymous. 4.04 allocated and 5.21 GiB reserved device. Extrapolated full sweep ~33 s. Tighten issue to 3G host and 7G device, keeping the limit to accommodate concurrency.

### 2026-12-12 · Supplied formula, full retrieval

39224 issued [all energies](../../data/tmp/discovery_motif_20261212/issue/scores.json) 64136eea037ce2bc1768caa356197e49e03d255a42c2a40a4a77db221565e685. 30.13s paired sweep, 5.09s sampled host input time, 33.34 CPU-s, RSS 1.92 GiB, anonymous 1.13, CUDA 4.04 allocated and 5.21 reserved. Before opening answers, 39235 signed [25-key physical order](../../data/tmp/discovery_motif_20261212/order/receipt.json) 1f076e47059add52526f67f1495363f1641a33803c88fbf71c6b960928593252, 1.74 CPU-s, 1.58 GiB RSS and .45 anonymous. 39238 [grade](../../data/tmp/discovery_motif_20261212/grade/grade.json) 4b3128df83d70af0546e88b0c377ae34ab68f9f7bf8dfd98eb59d1e25603cbca independently reproduced the locked orders, every comparator count and all prior controls. 7.82 CPU-s, peak 1.32 GiB RSS, .66 anonymous.

| Subset | Owners | Structure | Conditional | Balanced |
| --- | ---: | ---: | ---: | ---: |
| All | 18,038 | .576972 | .577596 | .575370 |
| Sampled rotation contact | 5,003 | .637685 | .638563 | .639089 |
| No rotation contact, including 446 absent | 13,035 | .553670 | .554196 | .550913 |
| Indexed answer represented in aggregate, outside rotation | 9,723 | .579886 | .579392 | .576068 |
| Composition absent from FIT | 2,931 | .538675 | .542653 | .539081 |
| One acquisition | 506 | .263866 | .286446 | .269314 |
| At least four O | 2,993 | .530958 | .533583 | .532692 |
| No N | 64 | .205885 | .213185 | .189674 |
| Both | 34 | .260847 | .265512 | .234174 |
| Close | 6,343 | .484588 | .485776 | .481793 |
| Very close | 1,032 | .379529 | .383739 | .387261 |

Overall conditional Δ+.000624 [−.003350,+.004598], balanced Δ−.001602 [−.005515,+.002310], balanced vs conditional −.002226 [−.005926,+.001473]. 95% simultaneous family bootstrap across three contrasts per metric. Neither is a demonstrated reciprocal rank improvement. Opposite point order to forecast. The conditional arm improved expected recall by +.003825 [+.000278,+.007372] but lost 51 sole firsts. The balanced arm gained five paid, lost 42 sole firsts. Single-acquisition Δ+.02258 [+.00072,+.04444] for conditional is exploratory given many subgroups. N-free interval [−.03570,+.05030] does not resolve the prospective chemistry question. The exact reciprocal exchange audit on 169 close complete pairs moved assignments 133→138/135, both direct wins 57→58/55, full double firsts 27→26/20. Additional rivals still absorb pair gains.

### 2026-12-12 · Raw transfer budget

Both arms passed the predeclared gate. 39227 passed eleven fixtures including prefix identity and physical-to-logical score parity. Repeat a single shared physical read with independent projections, full 166,155,157 scores per treatment and the original evidence policy. Authenticate both models, every price and ordered prefix before labeling. Include all 1,438 prospectively drawn owners with the same observed provenance sensitivity screens. No visible test. Compare 25 paid, 128 retained, firsts and same-composition recovery against signed frozen prices from 38720, including 26 no-menu owners and the full chemistry subsets.

Lower bound from 39224 ~82.8s for two full projections of 57.14M distinct rows plus ~5–10s setup. Cold compression read about 14.64 GB, ~66 GB unpacked physical bytes, overlap CPU decode with projection as in 38720. Native prices alone require 1.33 GB, checkpoints ~.8 GB. Profile three windows, 786,432 physical rows. Approval covers both arms. mlq priority 2 gpuscope 3 CPUs 5G host and 9 GiB device. Profile limit 37s, predict 11–22 GPU-s, .009 CPU-h, 3.1 GiB RSS 2.2 anonymous, 6 GiB device. Full if profile agrees, predict 80–95 GPU-s (.055 CPU-h with two decoders), same caps, 136s limit to allow sharing. Prefix and grade via cpujob 2 CPUs 5G cap 65s each, predict 7–24 CPU-s per job and ~3 GiB RSS / 1.7 anonymous. Minimum one tape digest and scan, sparse identity checks, baseline receipt validation and previous matching support, ~1.2 GiB working set and 4 s. Retain exact unrounded costs and outcomes in the corresponding receipts.

39247 shared projection profile consumed .505/.464/.480s over each registered 262,144-row window. 10.63 CPU-s, process RSS 3.28 GiB, 2.55 anonymous, CUDA reserved 4.50 GiB. Each window starts both the compressed reader and verification independently. Direct extrapolation 105s includes these restarts. The earlier 39224/39220 full/profile ratio gives ~95 s excluding packaging, and measured matrix throughput gives a floor ~83s. Lead approved 88–110 GPU-s with the same fixed hypotheses, one read for both new models and no baseline rescoring. Tighten GPU cap to 6 GiB. Retain separate coverage and displacement diagnostics, per-query raw outcomes and N-free subsets. Small exposed populations remain descriptive.

### 2026-12-12 · Prospective score tape and direct objective read

39265 twelve tests passed, including displacement attribution for absent and pruned candidates. 39252 issued the two independent [native price rows](../../data/tmp/discovery_motif_20261212/raw/issue/scores.json) f3b554eea19344efcb42402d9d3c1e01ed4af815bfa94f0a2d3d23eab6637e2f in one 83.40 s sweep over 57,144,709 physical IDs, including 77.12s overlapped host read and wait. 142.53 CPU-s, RSS 3.04 GiB, anonymous 2.25, 3.35 GiB CUDA allocated and 4.50 reserved.

Search for motif supervision and displacement found no direct conditional-bit check on the two newly issued predictors. In addition to raw retrieval, evaluate the exact quantity motivating this update on the previously opened 1,310 admitted structures from [39071](2026-12-12_discovery_observed-anatomy.md). Compare the signed FIT baseline with each new arm on full-scale conditional bit likelihood above empirical alternative frequencies, and the derivative at zero scale. Every physical group with the same roster in 39143 can reuse those counts. Read any additional accepted rows from the original compressed asset. A gain from reducing overconfidence can occur without improved raw rank. Compare also direction normalized as in explicit production scoring and the fraction of nonpositive slopes. Expect conditional improves G_f(1) on NP by >100 nats and balanced improves by at least 30. Expect normalized direction to improve by <20% relative on NP and the other controls. CPU only after raw precommit and grade. Reuse the 39071 measured path, 39143 known group counts and opened targets. No feedback to scoring. Estimate 19–49 CPU-s, .0137 CPU-h, 2.8 GiB RSS, 1.8 anonymous, cpujob 3 CPUs 4G limit 71s. Floor 39016 projection and answer gather plus two extra weight loads and sparse aggregate count, ~.6 GiB imports and .4 GiB model, 255 GFLOP per model at most.

### 2026-12-12 · Prospective grade after prefix lock

39277 [ordered 128](../../data/tmp/discovery_motif_20261212/raw/order/receipt.json) 7cd81a78954285c74b07e2ab0fddcd88c3488e3fcd9c6146146c1f7b5b332f0b committed 180,580 physical addresses for each arm with no duplicate corrections. 8.41 CPU-s, 3.16 GiB RSS and 1.22 GiB anonymous. 39279 [grade](../../data/tmp/discovery_motif_20261212/raw/grade.json) c7c80ef6b9cbff64d11a042056a79917c4092d24bed47ef0fa6cbef4fcfba138, 12.70 CPU-s, 2.85 GiB RSS and 1.26 GiB anonymous. [Outcomes](../../data/tmp/discovery_motif_20261212/raw/outcomes.npz) preserve every owner's raw and within-formula rank, paired credit and eligibility masks. Zero raw rank means no address in the 128. Within-formula ranks run over the entire admitted group. All reports include every owner in the indicated subset. The primary 1,438 include 26 empty menus. 89 absent structures and 39 physically unoffered leave 1,310 admitted answers.

| Population | Owners | Raw Structure / Conditional / Balanced | Within admitted answer formula, same order |
|---|---:|---|---|
| All | 1,438 | .37719 / .37426 / .37853 | .40577 / .40946 / .40916 |
| No processing contact | 1,430 | .37754 / .37471 / .37888 | .40628 / .41007 / .40968 |
| Also no historical family | 1,367 | .38797 / .38483 / .39026 | .41627 / .41831 / .42060 |
| Enveda NP | 38 | .07409 / .04615 / .06533 | .11857 / .14656 / .11216 |
| Enveda-180 | 700 | .61060 / .60334 / .61371 | .61697 / .61193 / .61959 |
| GNPS | 400 | .18510 / .17417 / .18401 | .23304 / .23437 / .24064 |
| MassBank | 300 | .12707 / .14810 / .12882 | .17964 / .20377 / .18046 |
| At least four O | 378 | .18977 / .18200 / .18661 | .24620 / .24283 / .23850 |
| No N | 123 | .05147 / .06199 / .05636 | .10456 / .11071 / .12065 |
| Both | 94 | .03907 / .03982 / .03600 | .08321 / .07983 / .08971 |
| One acquisition | 210 | .17179 / .15972 / .16760 | .21166 / .20734 / .21948 |

Raw changes −.00293 [−.01541,+.00956] and +.00135 [−.00951,+.01221] bracket forecasts −.004 and +.003. Within changes +.00369 [−.00891,+.01630] and +.00339 [−.00769,+.01447]. Neither resolves an improvement. No-N conditional Δ+.01053 [−.01264,+.03369]. Balanced NP within-formula change −.00641 misses the direction of the +.011 forecast. The supplied single-acquisition gain did not transfer here. Small, overlapping groups remain exploratory.

| Depth | Raw count Structure / Conditional / Balanced | Same-formula count | Lost to other formulas |
|---:|---|---|---|
| 1 | 420 / 410 / 422 | 446 / 450 / 452 | 26 / 40 / 30 |
| 5 | 673 / 686 / 685 | 741 / 745 / 742 | 68 / 59 / 57 |
| 25 | 904 / 904 / 909 | 1,002 / 1,006 / 1,009 | 98 / 102 / 100 |
| 64 | 1,009 / 1,001 / 998 | 1,107 / 1,106 / 1,099 | 98 / 105 / 101 |
| 128 | 1,072 / 1,063 / 1,070 | 1,161 / 1,178 / 1,170 | 89 / 115 / 100 |

Conditional promoted 63 firsts and lost 73, with 53 top-25 promotions and 53 demotions. Balanced promoted 56 firsts and lost 54, with 48 top-25 promotions and 43 demotions. Some additional same-formula success was consumed by inter-formula mistakes. These count differences cannot isolate an offset or calibration defect alone.

### 2026-12-12 · Did the auxiliary task actually improve?

39318 fourteen fixtures passed, .50 GiB anonymous. 39324 [diagnostic](../../data/tmp/discovery_motif_20261212/raw/forensic.json) 3be0be14512934efc91acb9978f7e06f683d7db4b46187fa778eb623c427f027 reproduced prior slopes and gains on all offered source subsets. Exact FIT matches covered 720 groups and 4,004,381 of 4,514,841 rows. The other 510,460 and all labelled bits came from the original compressed bank. 27.81 CPU-s, 2.36 GiB RSS and 1.24 GiB anonymous.

Direction here is 40 × x·(y−p) / (‖x‖ sqrt(number of set target bits)). This compares the target with the average representative at the same target length. Actual scoring divides each competitor by its own length and includes the separate latent. Fixed power is the fraction of ‖x‖² on coordinates constant across that answer's formula. G is the sum of independent Bernoulli log-likelihood changes relative to logit(p). The overlapping coordinates make its units unsuitable for interpreting as a molecule log likelihood.

| Admitted | Owners | G at full scale, original / conditional / balanced | Direction | Nonpositive slopes | Fixed power |
|---|---:|---|---|---|---|
| All | 1,310 | −130.11 / −50.72 / −87.71 | 2.689 / 3.018 / 2.806 | 120 / 104 / 115 | .241 / .200 / .224 |
| Enveda NP | 38 | −479.07 / −241.22 / −362.75 | .717 / 1.046 / .739 | 11 / 12 / 12 | .330 / .299 / .319 |
| Enveda-180 | 670 | 24.59 / 63.79 / 45.35 | 3.881 / 4.320 / 4.045 | 11 / 11 / 10 | .138 / .088 / .117 |
| GNPS | 347 | −304.08 / −169.50 / −229.19 | 1.649 / 1.801 / 1.704 | 45 / 44 / 45 | .289 / .264 / .280 |
| MassBank | 255 | −247.83 / −161.55 / −203.80 | 1.269 / 1.544 / 1.360 | 53 / 37 / 48 | .431 / .391 / .414 |
| No N | 101 | −340.11 / −212.29 / −268.47 | .656 / .623 / .594 | 26 / 29 / 28 | .550 / .518 / .537 |
| At least four O | 329 | −347.77 / −187.55 / −259.24 | 1.450 / 1.651 / 1.520 | 72 / 66 / 76 | .352 / .335 / .345 |
| Both | 79 | −383.04 / −235.02 / −298.43 | .649 / .583 / .583 | 19 / 23 / 24 | .522 / .495 / .510 |

The conditional G change +79.39 [+70.28,+88.50] and balanced +42.40 [+36.84,+47.96] are resolved across the two contrasts. At one-quarter scale they shrink to +5.07 and +3.19, with all means positive. Query norm fell from 270.09 to 235.72 / 262.25. Unnormalized slope changed from 308.00 to 301.19 / 312.40. On NP, conditional +237.85 [+110.09,+365.60] and balanced +116.32 [+55.38,+177.25] exceeded predicted lift, with +205.84 / +105.45 from the pair channel alone. NP direction for conditional rose 46%, exceeding forecast, with Δ+.329 [−.259,+.916]. Absolute target power on the explicit channel dropped from 2.714 to −.783 / 1.409. No-N means still spend over half of squared residual on coordinates unable to distinguish members of the admitted group. Some of these coordinates could legitimately distinguish formulas. Better marginal calibration, especially on atom pairs, does not establish superior discrimination of plausible competing structures.

### 2026-12-12 · Check the categorical likelihood consequence

Records search found [39283/84](2026-12-12_discovery_observed-path-mass.md) breaking conditional and formula terms apart on a different model's final retained candidates. Here all native prices and the prior policy are already frozen. Decompose the exact evidence-policy catalogue log loss on all 1,310 existing admitted targets. No reordering, coefficient selection or new decision. For each formula sum exp(score) over its whole inventory. Add log prior minus log count to its log partition. Formula loss is log total partition less this true group mass. Structure loss is its native log partition less the native target. Their sum is the direct target loss. Also report derivative of log probability when varying the native scale around one. Positive means more native scale would improve log score locally, holding all precursor terms fixed. Expect conditional structure Δ−.03 nats and formula Δ+.10, balanced −.01/+.03 with high uncertainty. If structural loss also rises, calibration lift did not transfer to exact categorical likelihood even with the formula supplied. CPU via cpujob 2 CPUs 5G limit 48s, 8–20 CPU-s (.0056 CPU-h), 3.2 GiB RSS and 1.5 anonymous vs floor of 2 GB score access, ~.5 GiB imports and one streaming exponential reduction per model and existing incidence. Isolated CPU fixtures under the earlier 2 CPU 3G budget.

### 2026-12-12 · Marginal gains and catalogue likelihood diverge

39359 sixteen fixtures passed including finite-difference gradients and a suppressed answer branch 1,000 logits below a rival. [39361](../../data/tmp/discovery_motif_20261212/raw/categorical.json) a54022c005007954d90caa61acce5285c10ca0018be9930bf6b5aaeda5773d1b took 6.94 CPU-s, 3.44 GiB RSS and 1.14 anonymous. Across 1,310 admitted answers, Structure, conditional and balanced within-formula losses were 3.4311 / 3.4028 / 3.4344 nats. Changes −.0282 [−.0900,+.0336] and +.0034 [−.0488,+.0556] are unresolved. Formula loss .5137 / .5814 / .5283 changed +.0677 [+.0383,+.0970] and +.0146 [−.0053,+.0347]. Total 3.9447 / 3.9842 / 3.9628. Thus conditional's small apparent within-formula gains are smaller than the demonstrated formula calibration penalty. The 101 admitted no-N owners moved 5.8615→5.7785 within formula and 1.1916→1.3751 on formula. NP 38 within-formula loss moved 5.5657→5.6214 despite the earlier measured +237.85 nats of marginal lift. These are separate objectives.

The mean derivative of target log probability vs native scale at deployment was −.811 / −.761 / −.787. Original reader derivatives by source were +.128 Enveda-180, −2.838 NP, −1.401 GNPS and −2.174 MassBank. For no-N the derivative was −3.169 (−2.757 within formula). The mean calibrations differ strongly by population. This would motivate explicit uncertainty from the observed acquisition and chemistry. Adjusting a common scale cannot change within-formula order. The substantive unresolved need remains evidence for the differences among plausible structures and branch-aware supervision of alternative formulas. No checkpoint promoted, no new policy selected, no leaderboard estimate.
