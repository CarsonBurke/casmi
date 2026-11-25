---
date: 2026-11-24
line: omni-np
arm: fixed-panels
status: completed
result: "Fixed NP500, H1, W1 and clean-z inputs are staged. Seven clean-z packs exactly reproduce 688 query bags and 1,842,040 candidate rows. NP500 .5772 vs .6002, H1 .1930 vs .1645, z_np .4989 and W1 NP C2 top-64 94/113 vs 94/113 miss promotion. Pooled clean z .6917 misses .75. Final EMA passes the frozen IsoFormer load and remains a zero-exposure reference."
topics: omni, np-chemistry, eval-protocol, metric-key, shortlist, spectrum-density
---

## 2026-11-24 · Evaluation rostering

The fit will publish one final EMA under its sealed inputs and no selected internal benchmark read. Compare the model's native prior-free score (likelihood plus spectral readout) to Kin2 on three identical candidate/acquisition populations. Use `casmi.metric` expected-tie MRR@25 over unique stereo-free tautomer-canonical keys. Unscored truths count as misses. The standalone checkpoint must load through IsoFormer's existing frozen entry point. [Fit registration](2026-11-24_omni-np_joint-fit.md)

- **NP500**. Select the 303,162 rows in the registered DB-only roster from the two kinetic packs. Preserve graphs, scan ordering, labels and right/permuted candidate identity. Copy only relevant pre-counted edges. Baseline archive is .60017 right, .09022 permuted, .62381 on mass ≥650 Da (114), .44195 on nearest Tanimoto ≥.80 (96). Right/permuted median Spearman .128 over 449 sufficiently sized nonconstant exact-key lists. Predict .605–.655 right, larger lift in the heavy and near-isomer bin than outside them, and rho <.25.
- **H1**. Use all 154 external CASMI-2022 standards and their 76,600 signed keyable candidates. All 1,997 readable acquisitions are in the frozen native bags, with median 12. The gate probes sparse peak content and acquisition shift. Compare with archived `omni_total` .16450, taking .2145 as the lower promotion bar and .185–.255 as the forecast. Keep .15679 likelihood and .15792 readout as decomposition controls. [H1 baseline](2026-11-24_lead_h1-e2e-bet-a-falsifier.md)
- **Clean z**. Use the 688 truth-inserted mixed same-formula lists in the fixed K1 roster, 171 z_np (265,648 rows) and 517 z_other (1,576,392 rows). The 738-item archive also includes 35 with database same-skeleton relatives and 15 truth-only lists. The fixed gate uses .55 for z_np and .75 for pooled clean z, with only the sealed model eligible for that leak-certified read. The z_np bags have median one scan (149/171 are at most two scans). [Clean-z roster](2026-11-24_simdata_matched-forward-read.md)
- **Current W1**. Apply the canonical scan filter and w1-fix/w1-rest/w1 precedence before combining the 1,370,803 keyed candidates over 2,750 queries. Keep the full reach denominator and report natural product and public C1/C2/C3 separately. Kin2 top-64 reach is 1,931/2,750, full reach 2,218/2,750, NP C2 94/113 at 64. Promotion wants ≥105/113 for NP C2 and lift on public C1/C2, with standalone NP/pub RR. [Current control](2026-11-24_setrank_current-w1-roster.md)

**NP500 CPU-stage prediction.** Both projections keep exactly 303,162 fixed rows without molecular featurization or GPU recounting. Estimated .012 CPU-h, minimum .004 CPU-h of projected parquet decode, pair lookup and two ledger writes. Estimate 1 GiB peak anon (minimum .5 GiB), 3 GiB cap with two CPU slots, zero GPU-s, about 65 MiB of new local tables. The molecule and spectrum stores stay linked. CPU prep for H1 and clean-z and GPU score jobs will record their measured resource basis separately.

### 2026-11-24 · NP500 staged and H1 repack registration

CPU job `25084` staged both NP500 views with exactly 303,162 scorable rows and all 500 truth keys in each. All geometry pairs came from the signed archived counts. The projection took 3.66 CPU-s, at 0.93 GiB anon and 1.06 GiB inclusive. Its two tables share both source molecule and spectrum stores. [Pack](../../data/tmp/omni_np_20261124/eval/np500-db/)

**H1 CPU-stage prediction.** Recover every H1 query and its expected 1,997 readable scans in the fixed reconstruction over 76,600 candidate drawings. The original native pack was removed, so write only the needed packed layout over existing graph cache members. Its historical pack stage used about 36.5 s. Forecast .025 CPU-h, .008 CPU-h minimum to project surviving cache rows and write roughly 2 GiB; 2.5 GiB anon estimate, 5 GiB cap with two CPU slots and zero GPU. Expected exact-key truth reach remains 145/154. Geometry is a later stage; the CPU pack records graph cache coverage and physical acquisitions before that stage can be admitted.

CPU job `25088` retained all 76,600 keyable H1 rows, 73,076 distinct cached graph records, 1,997 scans and 154 query bags, with zero graph misses or scans lost during staging. The stage wrote 3.9 GiB and took 93.8 s wall, 42.4 CPU-s, .96 GiB peak anon and 3.96 GiB inclusive, dominated by record I/O. The graph record count gives 995,899 candidate/scan instances. [H1 native pack](../../data/tmp/omni_np_20261124/eval/h1/)

**Clean-z NP packing prediction.** Materialize the fixed 171 z_np buckets, 265,648 candidates and about 465,401 candidate/scan instances. This pass reuses K3 records at their exact graph identities. It should keep every tagged query and insert one frozen truth drawing per query. If a drawing is unsupported, retain its row for the zero-RR rule. H1 measured 42.4 CPU-s over 73,076 records with no misses. Expect around .075 CPU-h for 236,592 distinct catalogue rows and their cached graph gathers plus cold reads, minimum .035 CPU-h for one indexed projection and 8–12 GiB of layout writes. Allow .18 CPU-h if cache misses require featurization, about 3 GiB anon minimum .8, 6 GiB cap, four CPU slots, zero GPU. Stage z_other in separate bounded shards after this read provides current resource measurements.

### 2026-11-24 · z_np native pack and z_other registration

CPU job `25101` retained the 171 z_np bags and 265,648 rows for 465,401 candidate/acquisition instances. It found 87,177 already cached distinct graph records and featurized 149,621 through the shared K3 cache. This took 302.4 s wall, .058 CPU-h, 3.46 GiB peak anon and 5.70 GiB inclusive. The resulting native pack preserves every fixed query and its inserted truth. [z_np pack](../../data/tmp/omni_np_20261124/eval/z-np/)

For z_other, stage six fixed query-level shards balanced by candidate/acquisition count. Together they must contain all 517 query bags and 1,576,392 rows with no duplicate query. Each CPU job projects one shard and uses the shared K3 cache. Predict roughly .055–.13 CPU-h per shard based on the z_np pack's 236,798 records, allowing skew in chemistry and distinct molecules, and a minimum .03 CPU-h for the input projections and layout writes. Predict 3.5–4.5 GiB peak anon (minimum 1 GiB), cap 6.5 GiB and four CPUs per admitted shard, 0 GPU-s. Start separate real shards and adjust from their measured sizes and I/O. Preserve all rows for expected-tie MRR even where graph featurization cannot score them.

First z_other shard job `25113` retained 85 queries, 262,732 scorable rows and 1,259,424 candidate/acquisition instances with zero graph misses. Scope peak was 3.44 GiB anon and 6.18 GiB inclusive during 241.7 s wall. Continue the other five predetermined shards with the same 6.5 GiB cap and four CPU slots as available. This matches the previously registered sampling and per-shard CPU budget. Shard receipts must compose to the exact fixed roster. [Shard 0](../../data/tmp/omni_np_20261124/eval/z-other-0/)

The lead's new H1 anatomy found .257/.258 MRR on the two common proton adducts, .074 for ≥550 Da and .066–.129 for several minor adducts. The H1 read will therefore show those declared mass/adduct diagnostics, reporting the raw count in each stratum. Count the staged actual training draws by adduct without changing the sealed sample. Major H1 and visible-test acquisition distributions differ, so regard H1's minor-adduct delta as a domain-transfer diagnostic. [Lead anatomy](../lead.md)

### 2026-11-24 · Composed clean-z input check

All six z_other packs wrote with zero graph misses. Their per-shard 85–87 query bags cover 262,731–262,733 packed rows and 1.05M–1.27M candidate/acquisition instances each. Together with z_np, compare the exact physical acquisition ledger and every candidate ID and isomer row against the original roster before GPU scoring. Predict exact equality over 688 distinct queries, 1,842,040 hypotheses and 7,587,803 instances. Use one CPU projection and sorted equality plus digest checks, minimum 3 CPU-s, about 10 CPU-s expected, 0 GPU-s, 0.9 GiB anon (minimum .5) and 3 GiB cap with two CPU slots.

Job `25179` established exact candidate and physical-scan equality over the seven packs. The joint clean-z panel contains 688 distinct query bags, 688 injected truths, 1,842,040 candidate rows and 7,587,803 candidate/acquisition instances. Every packed graph is scorable. The in-scope check used 1.18 CPU-s and .88 GiB peak anon. All fixed evaluation inputs are now staged. [Composed input receipt](../../data/tmp/omni_np_20261124/eval/clean-z-composed.json)

### 2026-11-24 · Fixed-checkpoint scoring registration

Score the native Omni likelihood plus per-cell spectral term in fp16 without a catalogue prior under the final signed EMA from the 3,209-update fit. CPU pack staging is complete. Run the native score validation on the CPU before each GPU submit. Within each registered group, reuse the native reader and graph captures across its tables.

- **NP500.** Read the two geometry-complete views together, 3.36M candidate/acquisition instances. The 5.3M-instance incumbent read used 99.8 s for inference, 85.3 s for a cold reader and 15.50 GiB peak VRAM. Predict 47–75 GPU-s of inference, minimum 42 GPU-s, and up to 120 s for graph warmup with cache misses. Expect .04–.08 CPU-h (minimum .015 CPU-h), 4.2 GiB peak anon (minimum 1.4 GiB) and up to 15.5 GiB device. Use 6 GiB host, 16.5 GiB VRAM, four CPUs and 6m.
- **W1.** Read all three geometry-complete source packs under one reader. Their earlier fp16 reads used 65.5/26.5/2.4 s, with 7.56 GiB the largest recorded VRAM; a later jointly fitted reader peaked at 7.76 GiB. Predict 80–110 GPU-s, minimum 68, and .04–.08 CPU-h, minimum .018, including input setup and one graph family. Expect 4.5 GiB peak anon (minimum 1.6 GiB) and 8–9 GiB peak VRAM. Use 6 GiB host, 10 GiB VRAM, four CPUs and 7m.
- **H1 plus the first clean-z group.** Read H1, z_np and z_other shards 0–2 together, about 5.0M instances, including the required native isotope-count kernels. For reference a 412k-instance prepacked geometry pass used 2.5 sampled GPU-s, and the original H1 read used 12.4 s inference. The grouped estimate is 120–200 GPU-s total, minimum 100, and .08–.17 CPU-h, minimum .04 for real collation and the fixed output projection. Expected peak anon 4.9 GiB (minimum 2.2 GiB) and 10–14 GiB VRAM, bounded by the shared reader shape. Use 7 GiB host, 15.5 GiB VRAM, four CPUs and 11m. Save a private native shape family and pass it to the second group if the first completes within its memory cap.
- **Remaining clean-z shards.** Read z_other shards 3–5, about 3.6M instances. First-group data will refine the declaration and expected warmup. Initial forecast 80–140 GPU-s, minimum 70, .06–.13 CPU-h, minimum .03, 4.5 GiB peak anon (minimum 1.7) and 10–14 GiB VRAM. Admit only after checking the measured first pass. All seven outputs are required for the 688-query aggregate.

**Bound CPU reporting and checkpoint verification.** Verify the fixed final EMA's exact fit binding and load it frozen through the native IsoFormer backbone API. Expect 2–5 CPU-s, minimum 1 CPU-s, 0 GPU-s, peak anon near 1.1 GiB (minimum .65), two CPU slots and 3 GiB cap. NP500, H1 and W1 report decoding and expected-tie metrics forecast 5–24 CPU-s each with zero GPU, minima 2–8 CPU-s and 3 GiB cap for NP500/H1, 4 GiB for W1 and two CPU slots. Clean z projects exact keys for outcomes that can affect rank, using the registered key cache. Its cost depends on the number of new rank-relevant drawings, with cold canonicalization forecast .12–.8 CPU-h (minimum .015 CPU-h for the keyed score joins), 0 GPU-s, peak anon ~3 GiB (minimum 1.4), cap 5 GiB and four CPUs. The counted queries, exact roster digests, paired intervals and gate decisions will be published from these reads.

The native CPU score prechecks passed for both NP500 views, all three W1 source tables and the first group of H1 and clean z. NP500 reused 3,359,453 key-matched geometry pairs and W1 reused 3,421,580 pairs. The first H1/clean-z group needs 5,024,012 exact native counts. Jobs `25236` (NP500), `25239` (W1) and `25240` (H1 and first clean-z group) were admitted to the queue. Each uses the same `omni-np` score name and signed final checkpoint.

### 2026-11-24 · W1 result and saved-channel diagnostic

GPU job `25239` scored all three source tables within the resource envelope. The lease used 209.3 s wall, 256.1 CPU-s, 3.62 GiB peak anon, 5.70 GiB inclusive and 6.52 GiB VRAM. Whole-lease busy was 39.3%, with 85.4 s of cold graph warmup and 100.4 s of inference. A repeat should declare from these peaks. The report in CPU job `25249` used 4.58 CPU-s and 1.45 GiB peak scope anon.

NP C2 top-64 retention stayed 94/113, below the target of 105/113. Total W1 retention fell from 1,931 to 1,876 over 2,750 queries at unchanged finite truth reach (2,218). W1 MRR@25 fell from .34624 to .27732, delta −.06892 [−.08416, −.05395]. NP fell from .28461 to .26563, delta −.01898 [−.06873, +.02744]. Public fell from .26447 to .21667, delta −.04780 [−.07162, −.02562]. Pub C1 retained 99/136 vs 105/136 and pub C2 retained 611/779 vs 629/779. The 140 NP queries with one or two scans gained +.00922 [−.05255, +.06878]. The 21 NP ≥650 Da queries lost −.02812 [−.06068, −.00467]. Enveda-180 had the largest measured decline, −.11309 [−.13216, −.09354]. [W1 paired read](../../data/tmp/omni_np_20261124/read/w1.json)

**Prediction before the saved-channel read.** The existing W1 scores carry the native likelihood and spectral per-cell term. On the same current rows and fixed queries, compare their standalone MRR@25 and the combined score both across formulas and within the truth formula. Expect some public and heavy NP decline to persist within formula, consistent with weaker same-formula discrimination. If the decline is concentrated outside the truth formula or mainly appears when adding the readout term, formula comparison or the relative term weighting better explains the observed loss. Count old-only and new-only NP C2 top-64 hits to distinguish equal retention with identical hits from replacement. Use the existing score files and one projected channel join with no GPU, forecast 12–24 CPU-s, minimum 5 CPU-s, around 2 GiB anon (minimum 1.1), 4 GiB cap and two slots.

CPU job `25254` found that restricting every query to its truth formula leaves nearly the entire overall drop: −.06826 within formula vs −.06892 overall. Within-formula likelihood falls from .31318 to .23800 and per-cell readout falls from .34179 to .27263. The public loss persists in both channels (likelihood .23973 → .18409, readout .25974 → .21337). For the 21 heavy NP queries, the largest standalone channel drop is in the readout (.04837 → .01275), with likelihood also falling (.02351 → .01966). The NP C2 ties in top-64 count conceal seven old-only hits, seven new-only hits, 87 shared hits and 12 misses by both. These comparisons locate the dominant W1 error in same-formula discrimination under both learned channels. The jointly changed source mixture, held-out scope, sparse augmentation, domain calibration and training history leave their individual effects unresolved. The diagnostic cost 8.99 CPU-s at 1.46 GiB peak anon. [Channel and nomination receipt](../../data/tmp/omni_np_20261124/read/w1-channels.json)

**Clean-z CPU read refinement.** With W1 showing deep misses, avoid canonicalizing a clean-z tail once no missed drawing can affect the expected-tie rank. First resolve 64 score-ordered DB draws per query. A tail stays unresolved only if it sits strictly below any tie with a known truth, or 25 distinct resolved nontruth keys score strictly above both the best known truth and the maximum omitted score. Resolve remaining candidates when neither certificate holds, and preserve scored truth reach when the injected drawing was unscored. Independent review confirmed the bounds using the monotonic upper and lower tolerance thresholds in `casmi.metric.place`. Predict exact equality against full keying in cases with duplicated rival keys, tied tails and tail truth aliases. The registered CPU budget stays a conservative cap; report how many rival rows were resolved.

The focused evaluation tests passed (six cases), including exact equality against exhaustive keying for five synthetic query lists that exercise 25-key certificates, aliases in a tail, cutoff ties and an unscored injected truth. This checks the CPU read algorithm and does not use an evaluation spectrum.

### 2026-11-24 · Independent geometry stage for the remaining clean-z shards

The first clean-z reader is queued behind the shared writer lease. The second group is still unqueued. Stage its three geometry batch streams on CPU so the isotope matcher can run in a smaller VRAM lease and the second reader can reuse exact counts. This uses the same native keys, isotope vocabulary and row IDs as `score`, with success checked by its CPU preflight. Expected coverage is all 3,559,690 candidate/acquisition instances across shards 3–5. The 412,244-pair training stage wrote 858 MiB, including its fit-specific reuse. Scale to about 7–9 GiB raw buffers for these grouped graphs, forecast .10–.22 CPU-h and a .05 CPU-h minimum, 0 GPU-s, roughly 2.3 GiB anon (minimum 1.0), 5 GiB cap and four slots. The GPU matcher will be registered from the actual stage shapes and keys.

CPU job `25263` staged all 3,559,690 keys in 2,001 native count batches. Actual buffers occupy 42.63 GB (39.71 GiB) because many large distinct drawings share each spectrum and the native shape pads formula capacity. The CPU stage took 54 s wall, 14.04 in-scope CPU-s and .83 GiB anon (4.75 GiB with cache). These figures revise the size and CPU-cost forecast.

**Prediction before the staged matcher.** Replay all 2,001 buffers in three sequential shape streams to count 1,999,975,877 fragment/peak budget pairs. The minimum measured scaling from the fit's 236M pairs is about 21 GPU-s. Expect 24–45 GPU-s plus 50–125 CPU-s for sequential reads, three graph warmups and count output (minimum 30 CPU-s), with room for cold I/O under shared traffic. Use 6m time limit, 4 GiB host, 4 GiB VRAM and two slots. Expected peaks are around 1.8 GiB anon (minimum .9) and 2.7 GiB VRAM (minimum 1.5) from the earlier 1.43/1.50 GiB measured counter plus the larger formula and pinned host buffers. The native reader must recognize all three exact count bases. [Stage manifest](../../data/tmp/omni_np_20261124/eval/z-other-geometry/manifest.json)

Job `25269` counted all three staged streams. The per-shard maxima were 15, 15 and 13 isotope rows per window under the cap of 32. The resulting exact native `edges.npz` and `count.json` pairs total 42.7 MB. The lease took 59.2 s and 69.4 CPU-s at 1.77 GiB peak anon, 3.80 GiB inclusive and 1.90 GiB VRAM. Process-attributed GPU busy was 33.8%, about 20 sampled GPU-s. Its large sequential host reads and capture dominated the other lease time. Future comparable geometry leases can use 3 GiB VRAM. [Count receipts](../../data/tmp/omni_np_20261124/eval/z-other-geometry/counts.json)

### 2026-11-24 · NP500 matched right and permuted reads

Job `25236` used all 303,162 DB rows in each view. It took 137.8 s wall and 181.4 CPU-s with 3.55 GiB peak anon, 5.70 GiB including cache and 9.24 GiB peak VRAM. The two inference passes used 28.2 s and 24.5 s. A 72.0 s cold graph warmup drove the whole-lease attribution down to 39.5%. A comparable repeat can use about 10.5 GiB VRAM. CPU job `25278` read all 500 queries, with all truths finite in both views and both models, using 1.40 CPU-s and .87 GiB peak anon.

| NP500 right slice | n | Kin2 | Omni-NP | Paired delta [95% interval] |
|---|---:|---:|---:|---:|
| All | 500 | .60017 | .57716 | −.02301 [−.04750, +.00275] |
| ≥650 Da | 114 | .62381 | .59379 | −.03002 [−.07484, +.01466] |
| Tanimoto ≥.80 nearest DB rival | 96 | .44194 | .40835 | −.03359 [−.08192, +.01567] |
| One or two scans | 236 | .57923 | .55653 | −.02270 [−.05997, +.01719] |
| Three or more scans | 264 | .61889 | .59561 | −.02328 [−.05813, +.01085] |

The .6302 MRR bar is outside the paired interval on this panel. On permuted spectra MRR was .08827 vs .09022. Median right/permuted Spearman fell from .12783 (449 eligible queries) to .06182 (448 eligible queries), below the .25 gate. The lower agreement did not translate into improved rankings on the actual scans. Both scan-count strata moved similarly, so the W1 sparse NP point estimate does not generalize to NP500. [Signed NP500 read](../../data/tmp/omni_np_20261124/read/np500.json)

### 2026-11-24 · First clean-z and H1 GPU group, final read registration

Job `25240` finished H1, z_np and z_other 0–2 with native isotope counts and identical fp16 checkpoint weights. It took 224.8 s and 297.6 CPU-s at 4.18 GiB anon, 6.65 GiB with cache and 9.32 GiB VRAM. Whole-lease busy was 54.2%, including the native geometry kernels. Setup and counting used 61.2 s, cold graph warmup 70.5 s and inference 84.5 s. The private native shape file records 1,536/2,816/5,120 chunks at 96/192/320 token rows and 112 units.

**Prediction before the remaining clean-z score.** Use the same private shape file and precomputed native isotope counts for shards 3–5. From the prior clean-z group infer 50–68 GPU-s of read work, minimum 48 GPU-s at the observed per-instance rate. Forecast .02–.055 CPU-h, minimum .012 CPU-h, and about 4.1 GiB anon (minimum 1.6) and 9.5 GiB VRAM (minimum 8.6) from the measured shared reader. Declare 5.5 GiB host, 11 GiB VRAM, four slots and 5m to allow the observed cold graph cost if a shard grows a shared capacity. With graph cache hits expect at least 70% whole-lease busy. After native preflight and scoring, join all seven exact packs and publish the registered `clean_z` and `z_np` exact-key MRR@25. The cutoff resolver should canonicalize substantially fewer than the entire 1.84M-row panel.

The native CPU preflight for job `25291` verified reuse for every one of the 3,559,690 pairs in the remaining three packs. Remove the 42.63 GB of temporary count buffers after this verification. The key rosters, geometry receipts and exact `edges.npz` outputs stay available. Scoring uses the native counts directly.

### 2026-11-24 · H1 result

CPU job `25287` read all 154 queries and 76,600 candidate rows. Both checkpoints have 145 scored truth keys. Overall MRR rose from .16450 to .19299, +.02849 [−.01679, +.07298], below the .2145 gate. Truth-formula MRR rose from .17767 to .19694 and MRR conditional on recall from .17471 to .20497.

| H1 slice | n | Kin2 | Omni-NP | Paired delta [95% interval] |
|---|---:|---:|---:|---:|
| ≥550 Da | 49 | .07292 | .04842 | −.02450 [−.07101, +.00804] |
| <550 Da | 105 | .20723 | .26045 | +.05322 [−.01137, +.11877] |
| Protonated and deprotonated | 79 | .22877 | .27299 | +.04422 [−.03054, +.11772] |
| Other adducts | 75 | .09680 | .10872 | +.01192 [−.03701, +.06272] |
| Three or more scans | 151 | .16738 | .19490 | +.02753 [−.01899, +.07262] |

The three one-or-two-scan bags gained +.0771. The aggregate point gain is mostly in the three-or-more-scan group, and the heavy stratum did worse. The modal deprotonated-ion slice had the strongest positive point estimate among the named adducts (+.0627, n=40); the formate slice declined (−.0284, n=17). None of the listed intervals excludes zero. CPU reporting used .40 in-scope CPU-s and .59 GiB peak anon. [H1 signed read](../../data/tmp/omni_np_20261124/read/h1.json)

### 2026-11-24 · z_np read ahead of shared GPU admission

The z_np score is already complete while the last three z_other shards await shared GPU admission. Read the 171-query z_np constituent on CPU now to establish this independent gate and measure the exact-key cutoff cost. Its initial prefix can include at most 10,944 drawings. Expect fewer than 20,000 resolved DB rows including fallbacks, .008–.045 CPU-h (minimum .003 CPU-h for score and cache projection), about 1.4 GiB anon (minimum .65), 4 GiB cap and four CPU slots, 0 GPU-s. Its absolute gate stays at .55 and the result must agree with the subsequent pooled z_np row.

The first z_np CPU read, `25293`, completed the physical roster check and exact-key lookup. It then failed serializing a nullable NumPy object array because the physical row order starts with a long run of null keys. A matching sparse-key test reproduced the cast error. Construct the final Polars string column from an explicitly typed sequence, preserving its null positions, and repeat on the same score artifacts. Cache lookup may reuse entries from the first attempt. That attempt took 18 s wall and 2.63 GiB peak anon (3.80 GiB inclusive). Retain the 4 GiB cap, four slots and zero GPU, with expected scope anon nearer 2.7 GiB.

The corrected CPU read in `25297` scored all 171 injected truths on the zero-exposure z_np constituent. MRR@25 is .49891, below the .55 gate. The cutoff algorithm resolved 2,813 of 265,648 physical rival and truth rows, with 2.02 in-scope CPU-s and .84 GiB anon on the warmed key cache. Six focused evaluation tests pass, including the long null-prefix regression and exhaustive rank/alias equivalence. [z_np signed read](../../data/tmp/omni_np_20261124/read/z-np.json)

### 2026-11-24 · Pooled clean-z result and promotion decision

The pre-counted final shards ran in GPU job `25291` with the identical shape ladder as the first group. All three FX and three autograd graph lookups hit. Setup fell to 4.18 s and graph warmup to 10.93 s. Inference took 70.65 s. Peak anon was 2.94 GiB, inclusive memory 5.23 GiB and peak VRAM 7.56 GiB. Whole-lease attribution was 55.8% across 93.2 s and 110.6 CPU-s, below the predicted 70% despite the cache hits. Read times by shard were 24.0, 27.8 and 18.9 s. A comparable geometry-complete pass can declare about 8.7 GiB VRAM using the measured peak.

CPU job `25299` verified all 688 physical query bags and 1,842,040 candidate rows against the original roster. Every truth received a finite score. The exact cutoff required 7,329 resolved DB rivals. The paired score assembly and key resolution took 33.02 CPU-s (18 s wall), 2.83 GiB scope anon and 4.75 GiB with cache. The z_np entry agrees with the independent constituent read. [Pooled signed read](../../data/tmp/omni_np_20261124/read/clean-z.json)

| Zero-exposure slice | Queries | MRR@25 | Gate |
|---|---:|---:|---:|
| Clean z | 688 | .69166 | .75 |
| z_np | 171 | .49891 | .55 |
| z_other | 517 | .75541 | — |

**Decision.** Keep the sealed compatible EMA as a zero-exposure reference. The fixed fit misses NP500, H1, clean z, z_np and W1 nomination and standalone thresholds, so Kin2 remains the serving backbone. The W1 decline persists within formula and in both native score channels. The H1 point gain was concentrated below 550 Da and mostly on queries with at least three scans. NP500 lost about .023 in each scan-count stratum, and heavy molecules weaken in NP500, W1 and H1. The lower matched right/permuted rank agreement clears its check but does not improve the point ranking. Scan-count hardness alone does not explain the losses. Source mix, joint exclusions, peak thinning, domain neutralization, and fresh initialization and fit budget changed together. Their individual effects remain unidentified.

### 2026-11-24 · W1 acquisition-exposure correction

The subsequent signed containment-component audit found 14 allowed-fit physical scans linked to W1 and 14 linked to the independent reserve, with a union of 26. Seven of the 26 appear in this checkpoint's optimizer stream. The full W1 values above describe a diagnostic read with this exposure. Nine W1 query sources are implicated, of which three appear in the frozen scored-query projections. The new audit found no positive witnesses on NP500, H1 or clean z in its scoped checks. The fresh V2 fit excludes all 26 acquisitions and starts from random weights. [Containment closure and corrected fit](2026-11-24_omni-np_v2-clean-restart.md)
