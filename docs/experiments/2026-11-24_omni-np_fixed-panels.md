---
date: 2026-11-24
line: omni-np
arm: fixed-panels
status: running
result: "Registered matched NP500 right/permuted, H1, clean-z and current W1 evaluation."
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
