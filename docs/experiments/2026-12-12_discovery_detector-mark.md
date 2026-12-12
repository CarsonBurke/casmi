---
date: 2026-12-12
line: discovery
arm: detector-mark
status: running
result: unknown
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
