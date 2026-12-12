---
date: 2026-12-12
line: discovery
arm: detector-mark
status: completed
result: "42108 intensity alone held RR .73864, marked .84859 vs marginal .84162 and donor .84986. At .25 amplitude prospective +.00117 [.00012,.00254], W1 −.00021, H1 −.00103, NP500 −.00163."
topics: forward-model, training-recipe, architecture
code: scripts/discovery/atom_detector_mark.py
scratch: data/tmp/discovery_detector_rank_20261212/
---

## 2026-12-12: detector-mark (discovery)

### 2026-12-12 · Intensity as a mark of a measured ion

Records find intensity quartile yielded no folded detector fit. Conditional amplitude found [41764](2026-12-12_discovery_reaction-density.md) and [41779](2026-12-12_discovery_atom-response.md) on local sites, also [42084](2026-12-12_discovery_detector-consensus.md) removing repeated equal m/z lowered held .85085→.83566 and Enveda-180 .8398→.8189. A repeated systematic draw quantizes intensity but conflates it with peak appearance. [Detector consensus](../ideas/detector-consensus.md). Test the exact reverse factorization for amplitude. Draw from the original weighted 128-sample measured scan of 42041 with ties in **observed intensity** fractionally distributed across quartiles. Learn normalized masses conditioned on the quartile. For each detector p(ion) equals the uniform mean of the four conditional densities. Subtract its log from the density at the actual mark to recover log p(quartile | measured bin, structure, acquisition) relative to a uniform rank prior. Use only this difference to update an existing ranking which already consumes ion locations. Predict held raw amplitude RR >.37, joint better than marginal by .002 and .25-amplitude RR +.001 W1 +.001 H1 +.002 NP500 +.003 prospective. Reversing the assignments should hurt. No independent claim about observations where systematic sampling omits an ion.

Use inherited 42041 directed H exchange, nominal and coarse fine, four spanning trees, one scan and one target quartile sampled per owner per pass. All charge, cut, background and global shift parameters can respond to quartile. 32 passes, 61,952 FIT owners, choose by held conditional NLL across all quartiles on first acquisition and first tree of 4008. Reuse 42084 exposed position and acquisition strategy, same forced and natural cohorts. Independent of public slates or labels.

CPU immutable index of 128 original measured peak addresses sorted by observed intensity within scan. FIT and other roles separately pinned to avoid exposing caller to other data. Cost 4G 2 CPU 48s .007 CPU-h 2.6 GiB RSS/.9 anon vs ~.65 imports, 69.6M peaks input, 54M indices of 4 bytes, chunked stable sorting and index validation ~4s. Fixtures 3G 2 CPU 40s .003 CPU-h .9 GiB RSS vs .55 imports. Real profile 5G 2 CPUs device 6 GiB 64s, ~16 GPU-s .006 CPU-h 3.0 GiB RSS/.2 GiB sorted index plus ~1 GiB raw data vs 42040 ~6s staging and 32 steps plus validation.

### 2026-12-12 · 42092/94/95

Sorted physical indices sealed 42092, 6.67 process CPU-s 1.90 GiB RSS/.63 anon, separate pinned scans from each panel. 42094 two fixtures pass .37 anon. 42095 real profile 33 updates including all lengths 2.49s, 5.86s elapsed 10.51 process CPU-s 2.92 GiB RSS/2.22 anon, 3.16 device. L24 and L32 155/81 steps ×6.00/6.38ms. Full training minimum ~49s at measured warm rate plus ~4s staging and 32 held passes over 4008×4 signals. Predict ~73 GPU-s exclusive or 145s shared, .041 CPU-h and 3.2 GiB RSS. 5G 2 CPUs 5 GiB device, guard 182s to accommodate concurrent cluster fit. Training class draws independent of acquisition.

### 2026-12-12 · Readout before grade

Score on each of the same four paired draws. Let p_j be the normalized per-detector probability of an observed bin given quartile j, q their arithmetic mean and w the per-ion distribution of admissible quartiles. Use primary mark score log(sum_j w_j p_j) − log q, which vanishes for all-tied observations. Also report sum_j w_j log p_j − log q as the training-matched contrast. These coincide without ties. The latter rewards a diffuse mark posterior on entirely tied scans. This secondary issue arose in independent review ahead of results. The primary is the log-ratio for an interval-censored mark likelihood proportional to w, not the probability of the tie pattern. Average detectors and draws after logarithms. No exact joint independence claim. Full mark-conditioned, marginal, primary mark increment, tie-expected mark increment, reversed rank, nominal and fine mark increments, uninformative randomized mark average, bottom and top expected contributions, 42041 donor, all ×8 and .25 as ranking update. Conditional odds sum over the case when ties are censored. The low plus high contributions sum to the tie-expected increment. Prior and arms all scored without access to other options. Include supplemental absolute E180 outcomes for 42084 and this model at all 700, retained by 128, and retained by 15.

CPU identities 3G 2 CPUs 39s .003 CPU-h ~1 GiB RSS vs .55 imports. CUDA issuance 5G 2 CPUs 6 GiB device 76s ~26 GPU-s .009 CPU-h 3.2 GiB RSS/2.2 anon vs 42080 measured ~6s staging and ~5s on 5-channel emissions, new cost 4 quartiles ×2 channels plus extra reductions, shared card. Grade 5G 2 CPUs 56s .006 CPU-h 2.7 GiB RSS vs 42084 9.08 CPU-s and paired E180 outcomes.

### 2026-12-12 · 42098/99, 42104/08

Selected pass 32. The amplitude increment is a posterior to prior log ratio for each projected bin. The sum across detectors is a composite. In particular this quantity differs from posterior log odds. The randomized control integrates over a uniform mark, giving negative KL from uniform to predicted quartile probabilities. Reversal flips the quartile axis at fixed observations. Independent review checked addresses, carrier and quartile broadcasting, weighted likelihood identities and E180 masks. The issuer and grader checked identical donor scores and axes against [42084](2026-12-12_discovery_detector-consensus.md).

Stable RR on the held 15-way choices, including 477 answers forced into the comparison. The natural subset is the stronger evidence for transfer.

| Cohort | Marked | Marginal | Amplitude | 42041 donor |
|---|---:|---:|---:|---:|
| All 4,008 | .84859 | .84162 | .73864 | .84986 |
| Natural 3,531 | .85088 | .84428 | .74137 | .85520 |
| Forced 477 | .83168 | .82190 | .71851 | .81034 |

With expected tie credit the marked minus donor difference was −.00015 ± .00315 family SE. List NLL fell from 1.10187 to 1.05296. The amplitude increment alone cleared the .37 prediction and the marked score beat its own marginal by .00697. The full marked reader showed no clear improvement over 42041. Held stable RR was .73755 with expected marks, .11548 with reversed marks, .68625 nominal only, .71750 fine only and .23022 under uniform marks. The upper two quartiles alone scored .78040 against .09396 for the lower two. Observing high intensity can still proxy for detectability since the sampled masses and their repetition depend on intensity. A low intensity at a mass the reader expects to be abundant can argue against that candidate.

| Exposed panel | Answer in first 15 | Amplitude raw RR there | All-owner change at .25 | Pointwise 95% interval | Full marked change at .25 |
|---|---:|---:|---:|---|---:|
| History | 513 | .4670 | +.00044 | [−.00046,.00118] | +.00434 |
| Prospective | 1,223 | .5903 | +.00117 | [.00012,.00254] | +.00503 |
| W1 | 762 | .2549 | −.00021 | [−.00060,.00012] | −.00357 |
| H1 | 122 | .2963 | −.00103 | [−.00333,.00014] | +.00262 |
| NP500 | 474 | .2363 | −.00163 | [−.00496,.00070] | −.00859 |

The prospective simultaneous interval across the tested arms included zero [−.00072,.00306]. The primary amplitude update missed all four exposed predictions. Neither amplitude nor full marked likelihood justifies promotion. This is performance on frozen exposed prefixes with their incumbent prices and retained tail. Query mix and competing menus vary together.

E180 supplemental RR at .25, preserving incumbent credit outside the prefix. Reachability was measured from reference hits among 128 separately from retention by the frozen 15.

| Population | Incumbent | 42041 | 42084 consensus | Amplitude | Marked |
|---|---:|---:|---:|---:|---:|
| 700 all | .844136 | .846520 | .848690 | .845535 | .848552 |
| 649 reachable | .910470 | .913042 | .915382 | .911979 | .915234 |
| 648 retained | .911798 | .914374 | .916717 | .913310 | .916569 |

For all 700, amplitude minus incumbent was +.00140 ± .00102 family SE. On the 648 retained answers standalone RR was .84945 marked, .83204 marginal, .74860 amplitude and .84313 donor. The small differences between combined scores in this table are descriptive.

42098 used 114.89s shared, 119.29 process CPU-s, 2.82 GiB RSS, 2.13 anon and 3.29 device reserved. 42099 likelihood fixtures passed at .57 GiB anon. 42104 used 23.27 process CPU-s, 2.77 GiB RSS, 2.05 anon, 2.86 device reserved. 42108 used 17.91 process CPU-s, 2.48 GiB RSS, .88 anon. Within predicted shared budgets. Under `data/tmp/discovery_atom_detector_mark_20261212/`, fit, issue and grade receipt SHA256 respectively `daa2c2d4107c7bd12033c057df83fb97670e29ae40d7533ae90f52bb0ffa680e`, `f108e15d4d5d6b066cd5a6d3d2b96517f331c579103628f7f8c06277dc5af986`, `c81b5e20165e3a52c9427435b7927b241506d98a4079fe4c28ee4a8ccdaaa59f`.
