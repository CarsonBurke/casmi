---
date: 2026-12-11
line: v33
arm: precursor-support
status: completed
result: "845 raw controls, observed-ion-v1 adds 899,715 unique query–DB rows and zero eligible answers. Both cover 591 of 607 members, declared alone 589. Of 16 misses, 14 are indexed, only 4 enter at 100 ppm and zero enter by same-polarity carrier expansion."
topics: formula-adduct, retrieval-recall, shortlist
---

## 2026-12-11 · Preselection support under matched raw acquisition masks

[Precursor physics](2026-12-11_v33_precursor-physics.md) gained 80 query-literals on 96 training bags at fixed physical score. [Ion policy](2026-12-11_v33_ion-policy.md) established parity through both serving and training. [The legacy comparison](2026-12-11_v32_full-5fold-eval-and-anchor.md) saw 38/38 alternate winners wrong on a different replay. None directly measures the number of newly eligible answers on raw development.

Freeze both treatment and legacy windows for all 845 signed raw questions under the registered global reference and catalogue masks before joining identities. Count the eligible union over declared and alternative database mass windows with their production element filters, curated-missing windows including charge adjustment, and visible reference mass injections. Match answers by exact competition key on literal drawings, using the indexed skeleton to skip unrelated DB rows. Check C3 negative and C2 reference controls and report by source. Count physical row visits, unique DB rows and slot upper bounds before learned selection and key deduplication. Within controls with declared answer support, include historical v13 raw-window and v32 rank-one strata from the pinned archive solely to localize additional competition. No new scores, fitted models, protected owners, per-question exports, ranking or promotion.

Predict 0–2 newly eligible owners, zero declared losses, ≥25 owner windows with extra unique DB rows and ≥10 historical declared winners with increased alternative slot ceilings. Even a modest increase in preselection recall can be erased by ranking. Support alone cannot establish the effect of changing likelihoods.

CPU only via cpujob. For fixtures estimate 5–12 CPU-s (.0034 CPU-h) and .9 GiB RSS with 3G/2 CPUs 51s vs ~3 CPU-s/.5 GiB minimum for imports. For both arms together estimate 12–32 CPU-s (.0089 CPU-h) and 2.9 GiB RSS with 6G/2 CPUs 86s vs ~7 CPU-s/1 GiB minimum to load verified assets and check all signed windows. Merge contiguous intervals, reuse the same declared retrieval once and resolve only skeleton matches through existing stores.

### 2026-12-11 · Matched windows and a residual check

Fixtures 36888 passed 4/4 (5 s, .46 GB anonymous). In 36890, both policies made 591/607 members eligible, with zero gains and zero losses and no C3 or C2-reference exposure. This equals the [archived count](../molecular-inference-2026-12-11.md) on the same member cohort. These independent counts do not establish identical owner membership or imply any particular learned selection. Only two answers were exclusively available by an alternative route, both pub C2. Neither restored isotope route contained any answer. The 845 paired query count used 10.59 CPU-s, 3.44 GiB peak RSS, 1.21 GB anonymous. The extra resident pages over prediction include read-only mmap access to 3,093 skeleton matches and exact keys for 122,078 distinct non-DB literals (zero unresolved), plus the catalogue and reference arrays.

What explains the remaining 16 member misses? The [earlier roster anatomy](2026-11-20_legacy_d15-where-the-full-510-roster-loses-exact-keys.md) separated index absence and mass-window misses under a different frame. Repeat the paired read with exclusive channel counts. Use a second, independent full-skeleton inverse lookup for all 18 members without declared support, masked in original row coordinates. Check which are in the isomer index, and count how many misses could be reached via a wider declared DB window at 50 or 100 ppm. Cost both on **all** raw queries from mass offsets before reading answers. Predict at least half the 16 exist in the index and fewer than half are recoverable at 50 ppm. The diagnostic says nothing about curated or reference expansion, ranking or hidden-set recall. No new candidates sent to a model.

Use the same fixture budget and one paired CPU job, estimate 11–24 CPU-s (.0067 CPU-h), peak RSS ~3.8 GiB, anonymized process pages ~1.3 GB. Budget 6G/2 CPUs 48s vs measured ~10.6 CPU-s/3.44 GiB for the original exact read and one additional masked scan of skeleton digests (~700 MiB).

### 2026-12-11 · Residual diagnosis and carrier control

36928 passed 5/5 fixtures, peak .47 GB anonymous. 36929 matched every previously published total and verified all 18 declared-miss DB classifications independently by the full skeleton scan. Two of the 16 members beyond both policies lack an exact drawing in the visible isomer index. Of the 14 in index, only 2 enter at 50 ppm and 4 at 100 ppm (cumulative) at 25,950,235 and 50,239,340 declared visits respectively, against 10,266,970 visits today. Cost 9.33 CPU-s, 3.44 GiB RSS and 1.09 GB anonymous.

Ten index matches remain outside even the 100 ppm window. [Fragment-adduct physics](2026-11-25_iso-rag_h1-adduct-physics.md) concerns fragment evidence. The residual question here is whether observed precursor centers under other known carriers lead to the missing DB keys. Freeze a zero-fit diagnostic using each distinct scan precursor under its own carrier and each of chem.TEST_ADDUCTS of the same polarity at the standard ±20 ppm with .004 Da floor. Count uniquely added row reads beyond the existing ion union on all 845 bags and exact support within the residual set. Measure co-occurrence with the 100 ppm diagnostic. Predict 0–3 additional available member answers. This is a physical menu, no evidence for the substituted adduct, and supplies no learned scores. Same fixture and repeat budgets as above, 6G/2 CPUs 48s for paired data. No protected reads or expansion of production policy.

### 2026-12-11 · Source and competition

Both arms have 585 members eligible in the isomer DB and 6 additional members via curated-missing. All 46 visible reference hits are also covered by the DB. Declared alone covers 589. One Na/H swap and one halogen M+2 add the two pub C2 keys in both arms. Three radical matches duplicate declared answers. The restored M+1 and carbon M+2 channels match no answer. One of the two alternative-only answers has multiple recorded carriers.

| Stratum | Questions | Declared | Legacy or ion | Owners with more DB slots | Added unique query–DB rows | Added slot ceiling |
|---|---:|---:|---:|---:|---:|---:|
| C1 | 48 | 47 | 47 | 22 | 44,326 | 126 |
| C2 | 559 | 542 | 544 | 244 | 702,515 | 1,211 |
| Masked C3 | 238 | 0 | 0 | 38 | 152,874 | 196 |
| pub members | 349 | 333 | 335 | 212 | 535,969 | 1,049 |
| np members | 99 | 99 | 99 | 35 | 117,769 | 174 |
| e180 members | 159 | 157 | 157 | 19 | 93,103 | 114 |
| Declared with v13 raw-window win | 451 | 451 | 451 | 192 | 574,594 | 1,003 |
| Declared with v32 win | 453 | 453 | 453 | 194 | 585,233 | 997 |

The two winner strata overlap. These are previously published historical RR=1 indicators restricted to owners with declared eligibility. Both are exposure diagnostics. No selected or ranked row was observed in this study. Extra slots are sums of min(window size, production quota), before cross-window deduplication. Declared quotas and centers are identical in both arms. Additional rows can compete later in the pipeline. Winner displacement requires actual paired issued outputs.

Full baseline DB visits 40,864,531 → 42,524,227 (+4.06%). Of 1,659,696 extra visits (990,692 M+1 and 669,004 carbon M+2), 899,715 are new unique query–DB rows and 759,981 duplicate visits. Zero rows removed. Slot ceiling 329,939 → 331,472 (+1,533 across 304 questions). Alternative visits account for 74.88% of baseline DB visits. That fraction measures exact input work to fingerprint selection, without estimating wall time or downstream computation.

### 2026-12-11 · Carrier read and decision

36955 passed 6/6 tests (.45 GB anonymous). 36958 reproduced all paired and stratified totals exactly at 9.76 CPU-s, 3.38 GiB peak RSS, 1.12 GB anonymous. Taking every distinct raw scan under its recorded carrier exposes 200,273 additional unique query–DB rows beyond the ion union. Trying every same-polarity competition adduct adds a further 48,573,534 unique query–DB rows. Neither extension reaches **any** of the 16 misses. Ten exact indexed identities remain unexplained by either a 100 ppm declared window or these carrier substitutions. This does not rule out other in-source fragments, charge states or acquisition problems.

Treat normalized ion evidence as a ranking hypothesis. The observed-ion retrieval extension has zero direct additional member support here. The v32 and v13 historical strata expose enough previously correct answers to merit a matched declared-only contrast. Retain the two direct alternative rescues in that accounting. No score, submission, hidden-set inference or production change follows from this diagnostic.

Reproduce with `scripts/host/cpujob --mem 6G --threads 2 --time-limit 48s --name precursor-support-carriers -- env CUDA_VISIBLE_DEVICES='' .venv/bin/python -m scripts.v33.precursor_support` on the signed 845 assets and build pinned in the script. All joins use competition metric keys. Only aggregate counts are printed.
