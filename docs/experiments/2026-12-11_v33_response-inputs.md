---
date: 2026-12-11
line: v33
arm: response-inputs
status: completed
topics: forward-model, neural-ranker, training-recipe, eval-protocol
result: "16,850-pair V34 projection, 1,475,125 peaks. Frozen local_query matches all 25 assignment metrics exactly including 261 near single .67146. 13.23 CPU-s and zero GPU."
---

## 2026-12-11: response-inputs (v33)

### 2026-12-11 · Registered one-time materialization

The [direction study](2026-12-11_v33_ion-direction.md) reported a .671455938697318 single score for local_query on 261 near pairs, reusing a 3,204-pair local test in the training-only paired cohort. The [transfer read](2026-12-11_discovery_ion-transfer.md) cautions against using this as a ranking override. Project the exact checked observations and frozen path statistics once for V34 training in data/tmp/v34_response_20261211/. Preserve the paired graph order and both independent observed scan slices, including all five empty training scans. Use the unmodified local_query model once per observation and store its signed logits as a diagnostic control. The prior is in-sample on training components. Co-detection labels read both spectra and must never be features. No new fitting or separate holdout.

Require the signed observation and parameter hashes, all 78 pathway columns, eight context values, 1,475,125 peaks and 33,700 ragged scans. Predict exact single, both, strict, ties and exchange scores on all five existing subgroups with the archived training split and 261-near result before publishing the receipt. Run python -m scripts.v33.response_inputs, one cold path join, ~.92 GB feature bytes and one pass through local_query. Minimum ~10 CPU-s, ~1.2 GiB resident plus store mappings. Estimate 15–35 CPU-s (<.010 CPU-h), 4.3 GiB RSS, ~1.6 GiB anonymous under cpujob 4 CPUs / 6G / 66s. Synthetic checks estimated 5–12 CPU-s (<.004 CPU-h), 1 GiB RSS under 3G/2 CPUs/40s against ~3 CPU-s and .5 GiB import floor. Zero GPU.

### 2026-12-11 · Released for training

36661 produced [receipt.json](../../data/tmp/v34_response_20261211/receipt.json), SHA-256 cd481f515c62838fc2a66f3a9595e22c702eff4921e944a355501e788f38ddf2. The [builder](../../scripts/v33/response_inputs.py) reproduced the signed peak, context and target bytes with the checked peak selector. It scored the local_query archive without retraining. All five subgroups matched all five assignment statistics exactly, using uniform per-scan pooling and half credit for directional ties. The 261 near pairs gave single .671455938697318, both .3946360153256705, exchange .7241379310344828, strict .6666666666666666 and ties .009578544061302681. On all 3,204 local test pairs single was .9416354556803995. This verifies baseline fidelity on the existing training-only diagnostic. It adds no independent evidence of leaderboard transfer.

The five NumPy files and receipt total 985,656,676 bytes. All arrays are contiguous and may be read with mmap_mode="r". Index pairs in the original [pair order](../../data/tmp/v33_ion_pairs_20261211/pairs.parquet), SHA-256 d19115161bcf6e4a6e9412f05d05921033d2988aa66939632a6b66995ef95adb. Fold zero identifies the original 3,204 local test pairs. Use receipt.files to verify each file. Keep the held pairs out of training and training-derived scaling.

| File | Type | Shape | Semantics |
|---|---|---|---|
| x.npy | float32 | 1475125 × 2 × 78 | Independent scan peaks against graph X then Y, exact retained-side pathways with 3 × 20 local and 18 linked columns |
| q.npy | float32 | 1475125 × 8 | Original query context including normalized intensity, precursor ratio and energy |
| off.npy | int64 | 33701 | Boundaries of interleaved X and Y scans, with five empty training observations preserved |
| y.npy | int64 | 1475125 | Exclusively a training target, 541083 X-exclusive, 537597 Y-exclusive, 396445 shared |
| prior.npy | float32 | 1475125 | Frozen local_query per-peak logits positive for X, diagnostic baseline only |

Avoid feeding the side of a scan, the companion observation or the scanned owner into a scorer. For pair i the two independently scored observations are scans 2i and 2i+1. The control was fitted on training components and cannot supply out-of-fold features for those components. Both files containing labels or in-sample predictions are physically separate from model inputs.

Elapsed process CPU 13.23 s with 11.49 s through pathway assembly, 4.59 GiB peak RSS and 1.39 GiB peak anonymous, 5.70 GiB including file cache. The .29 GiB above the RSS estimate came with resident read-only mappings. 36671 passed six [fixtures](../../tests/test_v33_response_inputs.py) in 2.66 s, .43 GB peak anonymous. They cover empty scans, invalid offsets and labels, feature width and type, retriever swap symmetry, signed local-only controls, tie grading, stale files and interrupted serialization. Ruff passed. No GPU work.
