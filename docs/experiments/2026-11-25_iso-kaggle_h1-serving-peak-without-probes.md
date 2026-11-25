---
date: 2026-11-25
line: iso-kaggle
arm: h1-serving-peak-without-probes
status: completed
result: "Local H1 worst-tail FP16 read reserved 11.14 GiB without diagnostic probes versus 13.01 GiB with them, with byte-identical scores on 896 candidates."
topics: kaggle-serving, compute-infra
scratch: data/tmp/iso_kaggle_20261125/h1-serving-peak-without-probes
---

## 2026-11-25: h1-serving-peak-without-probes (iso-kaggle)

Live H1 job 25878 covered all 154 bags with a 14.7 GiB process peak. It enabled native parity probes and compiled Omni query attention on SM120. The [geometry comparison](2026-11-25_iso-kaggle_h1-eager-padding-budget.md) retained the three incumbent shapes and deliberately omitted the widest H1 tail. Separate the memory cost of live production scoring and the diagnostic native parity probe on the largest original shape. Keep graph, acquisition, candidate and donor data from the signed H1 qualification.

Use label-free CPU geometry to select the largest original bucket. Include the bags with the most counted edges, peaks, item rows, fragment pairs and candidate/acquisition instances. Fill to at least four unique bags using edge count so device transfer depth can reach three. Preserve the original whole-bag order and exact global padding shape. Forecast 4–11 wall s, 4–12 CPU-s, .5–.9 GiB peak RSS, zero VRAM and GPU busy. The lower bound is one projected counted-table read and its instance lookup, .5 CPU-s and .45 GiB RSS including imports. Use one CPU, 2 GiB and a 50 s limit.

A measures the normal shared reader without diagnostics. B repeats with native parity enabled. Force the IsoFormer SM75 attention path in both arms, keeping Omni's common source path. Require all six IsoFormer and ABSENT channels and every output rank to match bitwise between A and B. Compare allocation and reservation peaks, with no steady-throughput claim from these few bags. The analytic floor is 8 useful GPU-s, 7 CPU-s and 9 GiB device memory for the largest counted shape. Forecast 35–100 wall s, 35–110 CPU-s, 2.2–3.8 GiB RSS, 10–14.7 GiB peak VRAM, and 25–70% mean process SM busy. Predict the added native read will raise B's peak allocation by .3–2 GiB. Use two CPUs, 4.5 GiB host, 15 GiB VRAM with a 13.75 GiB allocator cap, 130 s and priority 2. The result estimates the local large-geometry peak with the target head dispatch. Physical T4 memory remains separate.

In CPU 25979, the bucket with 2,883,584 allocated edges selected five bags with 640 candidates in 10 wall s, .24 in-scope CPU-s and .55 GiB peak RSS. Its 1,179,648 item rows and 4,348,672 fragment pairs are smaller than the maxima in the full plan. Add the highest-cost bag from each other original bucket to cover all three fitted shapes. Use the same CPU forecast and reservation. The GPU forecast still covers two reads of up to seven bags.

CPU 25983 sealed seven bags and 896 candidates in 7 wall s, .17 in-scope CPU-s and .56 GiB peak RSS. The three original shapes include up to 2,883,584 edges, 2,883,584 item rows and 19,159,872 fragment pairs. Device job 25985 uses snapshot `38b0b8b574bb` and one collation worker in both arms. [CPU sample](../../data/tmp/iso_kaggle_20261125/h1-serving-peak-without-probes/sample.json) · [Device comparison](../../data/tmp/iso_kaggle_20261125/h1-serving-peak-without-probes/compare_native_probe_memory.py)

### 2026-11-25 · Device read

Job 25985 finished in 53 attempt wall s and 53 scoped CPU-s. It used 2.5 GiB peak anon memory, 4.3 GiB with page cache, and 13.7 GiB peak process VRAM at 36% lease busy across both arms. The regular reader reserved 11.14 GiB and allocated 9.70 GiB in PyTorch. The parity arm reserved 13.01 GiB and allocated 11.32 GiB. The diagnostic increased reserved memory by 1.87 GiB and allocation by 1.61 GiB. The six output channels had zero bit mismatches, the two output Parquet files had the same SHA-256, and native probe errors were zero in all three original shapes.

The regular read was cold-first at 25.66 s. The subsequent diagnostic read was 19.94 s, including 4.91 s in native probes. The order confounds elapsed time. This is an R4, seven-bag local memory read on the 5090 with only the IsoFormer head forced to SM75 attention. The rest of the stack ran on native dispatch. Physical T4 and trained R25 results are pending. [Device receipt](../../data/tmp/iso_kaggle_20261125/h1-serving-peak-without-probes/comparison.json)
