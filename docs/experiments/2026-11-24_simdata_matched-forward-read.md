---
date: 2026-11-24
line: simdata
arm: matched-forward-read
status: completed
result: "Stage 1 fails: rearrangement np500 .5348 vs Omni .5627 (−.0279, paired 95% CI [−.0565,−.0004]) and archival fwd .7280; H1 .1452 vs fwd .1625 and Omni .1568. Clean-z NP cosine .3281 vs acquisition .3326."
topics: forward-model, eval-protocol, np-chemistry, dev-panels, speed
---

## 2026-11-24: matched-forward-read (simdata)

Score the guarded NP cuts-only model and the incumbent forward-v2 and Omni likelihoods on the same candidates and acquisitions. Use np500 DB rows and the served H1 shortlist. Count only one rival per stereo-free tautomer-canonical metric key and expected ties at rank 25, with misses in the all-query denominator. Keep the registered H1 acquisition regime with missing absolute CE. No outer panel selects a checkpoint. [np500 kin2 likelihood reference](2026-11-24_gemini_scorer-failure-2-25-anatomy.md) · [H1 baseline](2026-11-24_lead_h1-e2e-bet-a-falsifier.md)

**Prediction before CPU staging.** The frozen row populations have 303,162 and 76,619 candidates, 500 and 154 queries, and 500 and 145 exact-key truth hits, respectively. No new model scores are used in staging. The preparation reuses cached molecules and writes the actual native batch records to disk so repeated score arms do no CPU collation in their GPU lease. The H1 pack should be below 42 GiB, np500 below 96 GiB. The minimum is one exact representative identity/cached graph lookup per distinct candidate, one candidate/acquisition match and compact native write, rather than a second pass for each arm. CPU forecasts for H1 0.20 CPU-h (minimum 0.08) and np500 0.55 CPU-h (minimum 0.24), with 2.7/3.1 GiB anon peaks and minima 0.9/1.2 GiB for the cache projections plus two native batch buffers. Use two CPU threads and a 5 GiB cap per stage. GPU cost for this stage is zero.

### 2026-11-24 · cuts-only read registration

CPU preparation jobs `24804` (H1) and `24806` (np500) bind separate physical packs. H1 uses the exact served acquisition and stage-2 binding with the two incumbent likelihood columns. On np500 replay archived fwd-v2 and the new cut model on each GPU-resident batch with one host transfer for both models, and join archived kin2 likelihoods. The checkpoint is selected on the compact guard's internal validation.

**Prediction.** Fresh cuts-only MRR@25 is .54 [.47, .60] overall on np500 and .16 [.10, .24] on the full H1 roster. Changing the mixture alone has a low chance of exceeding both incumbent NP likelihoods by .05. These forecasts inform the residual treatment rather than changing its gate.

**Scoring cost.** Use actual 1.90M pair-shaped cached batches and native BF16. Estimate 22 GPU-s for H1 and 140 GPU-s for two models on np500. The minima are approximately 15 and 100 GPU-s from the forward-only portion of the resident profile, corresponding to one pass of each candidate/acquisition and model. Cold compile and reads may increase lease time. Estimate 0.022/0.05 CPU-h, minima .008/.02 CPU-h for feeding staged blocks and collecting scalar outputs. Forecast 2.6 GiB host anon and 9.6 GiB VRAM (minimum ~1 GiB and ~6 GiB); declare 4 GiB host and 12 GiB VRAM. Limit each to 14 minutes. These GPU jobs perform neither candidate featurisation nor peak matching on CPU.

### 2026-11-24 · H1 keyability correction

`24804` keyed the served H1 drawings and then refused the roster because 19 of its 76,619 candidates have no valid metric key; no such row is labelled as a truth. The dependent GPU job `24811` skipped before start. Exclude the same unissuable rows from every arm and retain all 154 queries. The frozen H1 feature store already has every physical drawing in the same featuriser namespace, so reuse those records without repopulating the shared cache. Expect 76,600 rankable rows and unchanged 145-key truth coverage. CPU retry forecast 0.13 CPU-h, analytic minimum 0.08 for one collation of the cached records and writes, peak 2.3 GiB anon and minimum 0.9 GiB. Keep the 5 GiB hard cap while writing the native blocks.

### 2026-11-24 · compact resident held read registration

`24812` exceeded the expanded H1 scratch cap (42 GiB), so `24813` skipped. The stage padded repeated candidate/acquisition pairs on disk. Replace it with one native-order compact record per exact structure drawing, one per acquisition, columnar descriptors, and a sparse formula palette per candidate/adduct. Expand and match on the device. Start with all 154 H1 queries and the same 76,600 keyable candidates. Expect under 4.5 GiB scratch and about 0.06 CPU-h with minimum 0.025 CPU-h for the compact ledger, graph record copies and per-drawing/adduct exclusion of existing cut ion compositions. Forecast 1.6 GiB anon and 0.5 GiB minimum. Use two CPU threads, 4 GiB cap, zero GPU. The existing NP500 native cut-only package remains a separate paired baseline read.

`24825` stopped at CLI import (0.28 GiB anon) before opening any inputs. The shared `compiled` helper belongs to `casmi.cuda_graph`. Retry after correcting the import, with the same hypotheses and resource declaration. `24806` completed the native np500 pack with 303,162 candidates, 1,632,027 candidate/acquisition scores in scope, and 646 blocks occupying 47.37 GB. [np500 receipt](../../data/tmp/simdata_20261124/np500-native/manifest.json)

`24826` staged all 76,600 H1 candidates, 995,899 candidate/acquisition pairs and 74,787 theoretical structure/adduct views in 4.439 GB. The CPU path took 72.22 CPU-s with 1.07 GiB sampled anon peak and 3.80 GiB inclusive. It reuses the served graph cache and computes mass support once per view. [H1 compact receipt](../../data/tmp/simdata_20261124/h1-compact/manifest.json)

**Prediction before compact np500 staging.** Five shards balanced by candidate count will retain the same 500 complete query bags and 303,162 candidates. Reuse the native read's shape and exact keys. The per-acquisition mixture, ranking and fidelity replays will reuse the same physical descriptors. Expect <20 GiB total across compact shards and about .10 CPU-h, with .07 CPU-h minimum for one per-shard compact record gather and charge-exact support pass. Peak anon 2.5 GiB, minimum 1.0 GiB. Run shards sequentially in one two-CPU job, hard cap 4.5 GiB, zero GPU.

### 2026-11-24 · H1 matched CUDA read registration

Read cuts-only, acquisition-only and rearrangement on the same compact 703-batch H1 program after their training jobs. Use the acquisition and residual predictions in [the fit record](2026-11-24_simdata_joint-forward-fit.md). Repack true-only acquisitions from the same program for query-independent synthesis. Keep the top 128 distinct ions after merging 512 weighted items. Convert sqrt-intensity weights to raw intensities for entropy similarity. This compares fidelity on the supported H1 truths with the observed acquisitions' recorded condition, and counts absent truth rows as zero in the independent H1 MRR.

**Compute forecast.** About 80 useful GPU-s across the three models and compact collation, minimum 60 GPU-s from the 703-batch schedule and forward kernel rates. Exact ion extraction touches the true-only subset once at the same shape. Forecast about .045 CPU-h (minimum .012) for compact view dispatch, compile and scalar gathering. Host anon peak 3.5 GiB, practical minimum 1.0 GiB. The resident columns and palette are about 4.4 GB, with predicted total device peak 13.6 GiB and minimum ~8 GiB. Declare 5 GiB host and 17 GiB VRAM, two CPUs, fourteen-minute cap.

### 2026-11-24 · clean-z fidelity staging registration

Stage the 688 registered clean-z truth drawings and all of their frozen acquisitions, using the WPack2 `spec_id` projection back to the audited measured corpus. Report independent spectral fidelity separately in z_np and z_other. A truth-only read has no ranking claim. The complete K1 candidate ranking is the next outer ranking check if np500 and H1 pass. Predict at least 685 supported clean-z truths with no missing acquisition owner. Forecast .007 CPU-h with .003 CPU-h minimum to project the compact truth records and view support, 0.9 GiB peak anon and ~0.4 GiB minimum, zero GPU. Use two CPU threads and cap at 2.5 GiB.

`24837` refused the use of K1's ranking truth key as a measured corpus key. On 36 of the 688 queries `t_ik14` differs from the audited key of the measured owner. For spectral fidelity use the audited measured drawing and key plus the frozen scan positions, verify that every scan maps to that owner and retain the differing-ranking-key flag. The retry has the same scope and resource forecast. A full K1 ranking replay would need an explicit ruling on those identities.

### 2026-11-24 · matched np500 and clean-z CUDA read registration

`24833` staged five complete 100-query bags of 60,632–60,633 candidates each. Every candidate had a supported acquisition. The 9.84 GB resident packs retain 1,632,027 candidate/acquisition pairs and 658 static batches. The five stages used 381.55 CPU-s and peaked at 1.23 GiB sampled anon. `24838` retained all 688 measured clean-z truths, 2,173 acquisitions and 940 structure/adduct views in 43.5 MB with 1.83 CPU-s and 0.63 GiB sampled anon.

**Prediction before scoring.** Acquisition-only will improve sparse held readings over cuts-only and reach .55 MRR@25 on np500; the rearrangement head will reach .57. The gain expected from the residual arm on held truth spectra is .02 in median cosine and .01 in entropy similarity over the acquisition-only arm. The rearrangement gate remains +.05 against both incumbents and positive H1 lift, with held fidelity interpreted alongside the support shortfall. Clean-z fidelity will be lower than the corresponding np500 fidelity, particularly in z_np.

**Compute forecast.** On each np500 shard, estimate 12–20 useful GPU-s from 106–152 batches of compact collation and two forward arms, plus true-only fidelity. The analytic minimum is 9–14 GPU-s for the same model passes and mass matching using the profile's device rates. Each shard's resident columns total 1.85–2.12 GB on disk. Forecast device peak 12.2 GiB, minimum 7 GiB, host anon 3.0 GiB, minimum 0.9 GiB, and about .02 CPU-h (minimum .004) for staging resident tensors, compile dispatch, and scalar reads. Declare 16 GiB VRAM and 4 GiB host, two CPUs, 12-minute limits. Clean-z uses two full physical batches of true-only spectra; useful estimated work is 1 GPU-s with minimum .35 GPU-s, startup and compilation dominate the lease. Forecast clean-z device peak 10.2 GiB and minimum 5 GiB, host anon peak 2.7 GiB and minimum .7 GiB, CPU .015 CPU-h with .001 minimum. Declare 13 GiB VRAM and 3.5 GiB host, two CPUs, 10-minute limit.

**CPU aggregation forecast.** Roll up the six paired query outputs and the H1 output by metric key, preserve all registered query denominators, and integrate uncertainty via 4,000 paired query resamples. Estimate 0.02 CPU-h, minimum .006 to load the row ledgers once, accumulate RR@25, and compare the top-128 ions with the recorded peaks. Forecast 1.4 GiB anon peak with .6 GiB minimum, cap at 3 GiB and use two CPUs. GPU cost is zero.

Jobs `24839`–`24843` are the five np500 matched reads and `24844` is clean-z, all snapshot `0130ca47fa61`. Before aggregation, require all declared shards, identical checkpoint digests, and identical physical and metric candidate identities for the archived replay join. The four touched test files should pass with CUDA hidden (33 passes, four GPU tests deselected); estimate less than 20 CPU-s, with 10 CPU-s minimum for imports and tests, 0.8 GiB anon peak, 0.5 GiB minimum. Use one CPU and 2 GiB cap.

`24845` passed all 33 CPU tests with four GPU-marked tests deselected, 0.83 GB peak anon. The pre-existing `test_forward_normalised_and_trainable` exceeded the 2 CPU-s budget at 2.64 CPU-s.

The alternate archived keys for the 36 disputed clean-z rows also have zero hits in the compact fit, internal selection, and synthetic NP pool. The held fidelity read binds the measured owners. The alternate-key disagreement is confined to how a complete K1 ranking read would assign credit.

The current read jobs are reissued with the same hypotheses, inputs, checkpoints, and resource predictions after the known autocull terminal-status correction in the fit launcher. Their original parents and downstream reads were queued and had made no attempts.

Replacement reads in snapshot `1288a3620af9` are `24852` for H1, `24853`–`24857` for np500, and `24858` for clean-z. The unchanged archived np500 and cuts-only native replay is `24814`.

**Archived Omni comparison prediction.** The same np500 release has both M1 and kinetics channel caches. Expect kinetics raw likelihood to be at least as strong as M1 on the exact staged DB roster. Reuse the existing staged metric identities and archive score rows. The CPU-only comparison needs two vector lookups per scored row and two max-per-key grouped reads, with an expected cost under 10 CPU-s (minimum ~0.5 CPU-s), about 0.35 GiB anon peak (minimum ~0.1 GiB), zero GPU. This does not change the preregistered kinetics baseline.

Both cached Omni likelihoods cover all 303,162 exact DB rows. Kinetics raw likelihood reaches .562717 MRR@25 and M1 raw likelihood .552807 on the same 500 bags. The kinetics baseline sets an absolute np500 requirement of at least .612717, or higher if fresh replay of the incumbent forward-v2 score establishes a higher requirement. [Kinetics receipt](../../data/tmp/verifier_20261122/np500/table/scores/kin2.json) · [M1 receipt](../../data/tmp/verifier_20261122/np500/table/scores/m1.json)

Independent CPU reads from the complete compact ledgers reproduce H1 `fwd_ll` .162481 and `omni_ll` .156794 on all 154 queries, with both likelihoods present on all 76,600 keyable rows and 145 truth-present query bags. Clean-z splits into 171 z_np and 517 z_other; alternate archived keys differ on 24 and 12 of those rows, respectively.

### 2026-11-24 · unify np500 incumbent and treatment replay

`24814` stopped at the staged candidate table signature before uploading. Its acquisition and source hashes match, and its native candidate ledger addresses the same rows in the same order. The candidate digest still fails after selecting the physical columns. Leave that guard intact. Across all five signed compact packs, the sorted physical drawings, row IDs, exact metric identities, truth flags and Omni likelihoods equal the native roster on all 303,162 rows. Use only the compact packs for both new arms, fresh cuts-only, and the archived forward-v2 incumbent. The two older baselines run on the same batches with the same masses and acquisition conditions as the new arms. The legacy checkpoint remains the benchmark with its historical training population and has no new holdout claim.

**Prediction before the replacement replay.** Keep the same ranking and fidelity forecasts and gate. Predict 24–40 useful GPU-s per shard, minimum 18–28 for its 106–152 batches, now with all four forward arms. One device-resident copy of each input shard and one shared batch reference are enough. A second 47.37 GB native transfer is eliminated. Forecast .025 CPU-h, minimum .005, host anon 3.3 GiB peak/1.1 GiB minimum, and device 12.8 GiB peak/7.2 GiB minimum. Retain the 4 GiB host and 16 GiB VRAM declarations, two CPUs, and allow fourteen-minute GPU leases. The earlier separate native replay charged four GPU lease seconds before its validation exit, with zero VRAM and 0.7 GiB anon.

Unified np500 jobs `24863`–`24867` share snapshot `583a579867ca`. They replace the untouched `24853`–`24857` reads. H1 `24852` and clean-z `24858` are unchanged.

### 2026-11-24 · clean-z replay and aggregation

`24858` sealed all 2,173 truth-acquisition spectra. The GPU wrapper measured 97 s lease, 100 CPU-s, 2.4 GiB peak anon, 12.0 GiB VRAM, and 4% lease GPU busy. The clean-z slice is only two physical batches, so startup and compilation dominate. Run the clean-z aggregation independently while H1 and np500 wait. Expect less than 20 CPU-s including first JIT dispatch (minimum 2 CPU-s to read spectra and match the 688 owner views), peak 1.2 GiB anon/minimum .45 GiB, two CPUs, 3 GiB cap and zero GPU. Keep the previously registered held fidelity forecasts.

`24874` aggregated 2,173 physical acquisitions over all 688 protected truth owners (CPU 2.88 s, .55 GiB peak anon). Owner-averaged cosine and entropy similarity for the top 128 emitted ions are:

| Clean-z pool | n | Cuts-only cosine / entropy | Acquisition cosine / entropy | Rearrangement cosine / entropy |
| --- | ---: | ---: | ---: | ---: |
| All | 688 | .4359 / .3900 | .4341 / .3933 | .4292 / .3868 |
| z_np | 171 | .3248 / .2854 | .3326 / .3026 | .3281 / .2955 |
| z_other | 517 | .4727 / .4247 | .4677 / .4232 | .4626 / .4170 |

Across all clean-z owners, rearrangement versus acquisition median cosine changes +.0032 (.4835 vs .4804) and median entropy −.0055 (.4161 vs .4216), below the preregistered +.02 and +.01 respectively. On z_np, mean cosine changes −.0045 and mean entropy −.0071 versus the matched acquisition arm. The natural-product gap to z_other persists for all arms. The internal likelihood gain is unaccompanied by a clean-z fidelity gain over the matched arm. This is a truth-only read bound to measured owners. [Clean-z read](../../data/tmp/simdata_20261124/clean-z-read.json)

### 2026-11-24 · H1 replay and aggregation

`24852` completed the H1 candidate and truth-acquisition replay. The lease took 172 s and 171 CPU-s, with 2.6 GiB peak anon, 4.8 GiB inclusive, 12.1 GiB VRAM, and 44% GPU busy. This corresponds to roughly 76 GPU-s at the scope's measured busy fraction versus 80 useful GPU-s predicted. Aggregate H1 independently using the registered paired RR@25 and fidelity protocol. Cost forecast below 15 CPU-s (minimum ~2), with 1.0 GiB peak anon/minimum .5 GiB, two CPUs, 3 GiB cap and zero GPU.

`24882` aggregated 995,899 candidate/acquisition scores on all 154 queries (145 truths present), CPU 0.38 s and .55 GiB peak anon. Matching split 703 planned batches into 1,131 physical batches; repeated fixed-shape work is a serving cost on this pack.

| H1 arm | MRR@25 | Rearrangement minus arm (paired 95% CI) | Cosine / entropy on 145 truths |
| --- | ---: | ---: | ---: |
| Archived forward-v2 | .16248 | −.01729 [−.06708,+.03204] | — |
| Archived Omni | .15679 | −.01160 [−.05914,+.03411] | — |
| Fresh cuts-only | .11468 | +.03051 [−.00998,+.07261] | .4560 / .3827 |
| Acquisition-only | .10773 | +.03746 [+.00672,+.07057] | .4540 / .3892 |
| Rearrangement | .14519 | — | .4642 / .3971 |

Rearrangement helps the matched library-free model on H1, but the absolute held score misses both incumbents. The H1 promotion requirement fails irrespective of the pending np500 replay. The confidence intervals leave uncertainty about the incumbent gap. No simulation or GeMS assignment uses this checkpoint. [H1 read](../../data/tmp/simdata_20261124/h1-read.json)

The first unified np500 shard `24863` passed with 245,091 candidate/acquisition scores and no batch splitting (106/106). Peak VRAM 11.8 GiB, anon 2.7 GiB, lease 88 s and 13% busy. The remaining shards use the same batch shape and at most an extra .06 GB of packed input or 70 residual slots per spectrum. Set the untouched `24865`–`24867` declarations to 15 GiB from the measured peak and that margin. The 4 GiB host cap remains above the measured 3.8 GiB inclusive peak. The final rollup still requires all five shards.

### 2026-11-24 · np500 result and Stage 1 decision

Jobs `24863`–`24867` covered 303,162 candidate rows and 1,632,027 candidate/acquisition scores per arm across the same 658 physical batches with no splits. The aggregate `24883` required all five shards, identical checkpoint digests, unique query bags, and one physical row per query/candidate ID. It took 0.78 CPU-s and 0.68 GiB peak anon.

| np500 arm | MRR@25 | Rearrangement minus arm (paired 95% CI) | Cosine / entropy on 500 truths |
| --- | ---: | ---: | ---: |
| Archived forward-v2 | .72798 | −.19316 [−.22414,−.16229] | .5442 / .4824 |
| Archived Omni kinetics | .56272 | −.02790 [−.05650,−.00039] | — |
| Fresh cuts-only | .53195 | +.00287 [−.02187,+.02676] | .4420 / .3856 |
| Acquisition-only | .50971 | +.02512 [+.00354,+.04841] | .4699 / .4040 |
| Rearrangement | .53482 | — | .4737 / .4039 |

Median np500 cosine changes −.0002 (.5188 vs .5190) and median entropy −.0077 (.4396 vs .4473) versus matched acquisition. The gain versus that arm in RR is accompanied by neither a gain versus fresh cuts-only in RR nor the forecast held fidelity gain. The archived forward-v2 score measures the served benchmark under its historical training recipe. The [fit audit](2026-11-24_simdata_compact-np-fit.md) found 496 np500 owners eligible in the F0 stream, so the .193 gap to archived forward-v2 does not estimate a clean retraining effect. The treatment also falls .0279 below the verified Omni likelihood and misses both H1 incumbents. [np500 read](../../data/tmp/simdata_20261124/np500-read.json)

**Decision.** Stage 1 fails for this compact, library-free implementation. The residual head improves the matched acquisition arm's internal likelihood and held rank on both panels. On np500 its absolute score is within .003 of fresh cuts-only, while on H1 both historical incumbents are ahead. Realism did not improve consistently across the held fidelity panels. Those reads leave the general data-engine hypothesis open while rejecting promotion of these weights. Keep the guarded 391,095-structure pool and GeMS precursor index. No Stage 2 spectra, GeMS labels, reader fit, or full K1 ranking replay was produced.

**Compute.** The five np500 leases total 324.3 s and 342.41 CPU-s with 2.70 GiB peak anon, 11.77 GiB max VRAM and 13–24% per-lease GPU busy, or 53.4 busy-equivalent GPU-s across the leases. The two training arms and H1/clean-z likewise missed the 80% target. Separate shard startup and compilation repeatedly charged the lease, and H1 repacked 703 planned batches into 1,131 launches. The two fit first-validation times consumed 53–56% of their leases, and their validation cadence was every 16 steps. Those observations identify costs to eliminate before any scale work. The remaining shards' scheduler declarations were lowered to 15 GiB, while the frozen gpuscope wrapper continued to show its original 16 GiB declarations.
