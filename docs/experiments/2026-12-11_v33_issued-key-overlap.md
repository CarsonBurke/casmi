---
date: 2026-12-11
line: v33
arm: issued-key-overlap
status: completed
topics: speed, metric-key, kaggle-serving
result: "16 masked training owners, 752/768 guided spellings needed fresh exact issuance (.818 s). Unindexed tail covered 181/1,720 apparent stage-one misses and zero guided misses. CPU diagnostic only."
---

## 2026-12-11: issued-key-overlap (v33)

### 2026-12-11 · Registration

[Training export 36148](2026-12-11_v33_training-slates.md) took 447.02 s for 96 masked owners, 4.57% sampled GPU busy with 49.832 s inside serving outside the named timers. [Stage-key reuse](2026-12-11_v33_stage-key-reuse.md) handles known spellings. The delivered molecular identity in _served_metadata still requires exact canonicalization of every unknown drawing. The guided proposal key can deliberately use a bounded enumeration or fast chemistry and cannot replace the exact issued key. Moving stage one wholesale to CPU changes arithmetic because Spec2FP encodes on the selected device and uses dense CUDA arithmetic in large windows. Pass two also uses learned CUDA proposal scoring and IsoRefine. Keep all those decisions and all ordering identical.

Use the [reference reuse](2026-12-11_v33_reference-reuse.md) training-only loader, masks and fallback guided order, positions 3,9,…,93 of the fixed 96 observations. Generate the normal CPU DB, curated, reference and guided proposals (up to 48 guided per owner). Disable ADM, Pass-1, learned proposal ranking and all GPU work. No validation or locked inputs. Count absent exact spellings at capture and measure their wall share in guided generation plus issuing, compared with assembly, without retaining structures. Predict >50% of guided spellings require exact issuance and account for >20% of serial post-retrieval wall. This proxy excludes other learned generators. It cannot attribute 36148 residual time or establish GPU savings.

Use cpujob with two CPUs and 7G. Estimate 13–43 CPU-s (.012 CPU-h) and 3–4 GiB RSS including mapped stores, 1–1.5 GiB active. Floor ~8 CPU-s and ~.8 GiB active for opening the fixed inputs, lookup and one generation and key pass. 95s cap including concurrent reads and JIT. No permanent artifacts, cache writes, CPU training or GPU work. If warranted, test a bounded overlap of exact issued-key computation with other independent work using the same inputs. Register the comparison before timing it.

### 2026-12-11 · Issuance profile and exact-cache check

36506 covered 8,571 DB and curated rows with 768 guided proposals. 11.673 s assembly, 2.806 s guided generation, .036 s base issuance and .818 s guided issuance. 752 guided spellings required exact chemistry and no keys differed from the proposal shortcuts in these observations. The proposal key is still an unsafe substitute. Exact guided issuance took 22.4% of post-retrieval wall but only .051 s/owner, insufficient on this proxy to explain the full 36148 residual. 21.38 CPU-s, 3.71 GiB RSS, 1.12 GB anon, 6.61 GB including file pages.

Check the unindexed tail of the existing metric_keys_s14 store before scheduling any additional chemistry. Keep the same masked observations and measure whether the tail already holds over half of the apparently missed spellings. Inspect the append threshold and memory cost of indexing these recent keys locally. CPU-only via cpujob, 2 CPUs, 7G cap and 95s as above. Estimate 18–39 CPU-s, 4 GiB RSS and 1.4 GiB anon given 36506, floor ~8 CPU-s, ~.8 GiB runtime plus at most two million hash pairs. No writes to the shared stores.

### 2026-12-11 · Coverage result and open design

36529 repeated the same [CPU-only probe](../../scripts/v33/profile_issued_keys.py) with `--tail`. Full ordered hashes again began `fceda42a3c2f092e` for the 8,571 stage-one rows and `b0c52c44cf6179ff` for guided outputs and both sets of issued keys. Of 57,772,093 entries, the sorted index covered 56,327,041. The remaining 1,445,052 held 181 of 1,720 apparent stage-one misses (10.52%) and none of 752 apparent guided misses. Every recovered value agreed. Tail check 1.213 s, stage one 5.636 s, generation 2.644 s, DB and guided issuance .160 and .777 s. Total 15.06 CPU-s, 4.05 GiB RSS, 1.13 GB anon, 6.65 GB including page cache. The timings across two unpaired repetitions differ substantially, especially at assembly. There is no causal throughput estimate here.

A possible independent CPU boundary is to publish exact ordered (drawing, issued key) pairs from a completed and verified masked training pack to the registered metric_keys_s14 store. Exclude source shortcuts and labels. A subsequent training export could reuse its indexed prefix plus a bounded read-only lookup for appends, if the extra coverage warrants indexing costs. Fresh results would need authentication against the exact chemistry version and the output ledger before any shared append. Test the total cost of readback, append and eventual index refresh against time saved across repeated exports. This is a proposal only. No extra worker, shared-store append, cache build, model run or change in serving policy was made here. The measured current tail covers far fewer cases than predicted and cannot eliminate exact issuance work on the guided proxy.
