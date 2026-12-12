---
date: 2026-12-11
line: discovery
arm: live-writer
status: completed
result: 22 synthetic CPU checks passed, including identical constrained samples and scores after query renaming, reordering and isolation. No production asset release or evaluation.
topics: writer, generation, eval-protocol, metric-key
---

## 2026-12-11: live-writer (discovery)

### Before fixtures

[Writer complement](2026-12-11_discovery_writer-complement.md) measured 32 extra masked C3 keys on the archived v32 comparison. Its projected V5 inputs require a fixed 845-query roster, development-specific donor exclusions and a training checkpoint. The [raw issuer](../../scripts/discovery/issue_blind.py) also depended on two retired scripts. Test whether the retained Writer, formula head, analog kernels and constrained sampler can issue proposals for arbitrary new acquisitions directly on main.

Check synthetic scans only. Predict identical proposals after renaming, reordering or isolating a query, stable native top 16 after formula and canonical-key checks, and rejection of modified assets, extra roster columns, malformed acquisitions and donor projections with owner masks. A tiny synthetic model exercises the measured-precursor and context path. Per-query random streams change individual draws relative to the historical 24-query slabs. No claim of byte identity with those slabs, leaderboard effect or permission to use the old inputs.

One CPU fixture file, no GPU, fitting, corpus, evaluation or test data. The minimum work is a Torch and RDKit import, a small hash pass and one real model invocation on toy inputs. Estimate 3–15 CPU-s per iteration and 1.1 GiB RSS against roughly .6 GiB for shared imports and a few MiB for arrays. Use cpujob capped at 3G and two threads. Keep no run artifacts. No changes to served defaults.

### 2026-12-11 · CPU implementation checks

[LiveWriter](../../src/casmi/v33/live_writer.py) reads contiguous raw rows and returns one ordered tuple per input ID. The input uses the `molecule_id`, `spectrum_id`, `precursor_mz`, `adduct`, `collision_energy_ev`, `ms2_mzs` and `ms2_normalized_intensities` fields. Instrument type and original energy can be present but do not condition V5. Extra columns fail closed. IDs never enter retrieval, formula prediction, sampling or ranking. The physical scan prefix is capped by the model. A single workspace serves all queries, with the sampler reset for each of three route positions. Offers have a metric key, canonical SMILES, as-drawn formula and charge-corrected mass, and 256 packed Morgan bytes.

The [fixtures](../../tests/test_v33_live_writer.py) exercise the real Writer and eager FP32 token steps. 36518 passed 19 checks with Numba disabled (.45 GB anonymous). 36520 passed the same checks using compiled kernels (.57 GB). 36534 passed 22 with compiled kernels, 514 MiB resident and 510 MiB anonymous, including byte-identical tokens, scores and completion masks across all 512 draws of the synthetic oxygenated query in three stream positions. Additional cases cover wrong adduct calibration, invalid postings, stable ties, incorrect routes, duplicate keys and 17 isomers competing for 16 positions. These checks do not estimate chemical accuracy.

### Release dependencies

The entry point is `LiveWriter(root, manifest_sha256=pin).stream(rows)`. The pin must come from an independent release review. The manifest identifies the custody audit and hashes a closed set of tensor-only weights, sorted composition counts and masses, and compact reference arrays. The signed config, vocabulary and adduct list determine the model. The donor table needs one canonical token sequence per retained donor, anonymous equality groups, all four carrier channels and contiguous postings remapped to those donors. No training neighbor arrays, owner masks, raw query files, cached offers or answer lookups are accepted. A digest protects bytes. It cannot establish training, reference or formula lineage. The old development projection removed five donor owners for the specific development queries, and the old fit had seen eight flagged scans. Neither is a production release.

No approved bundle was built or read. A release needs independently audited inputs and a source package containing the two numeric retrieval kernels from `scripts.aligned.build_analog_store_v4_clean`. CUDA graph execution, native BF16, throughput and downstream ranking remain untested. The single-query stream deliberately differs from the 24-query development slabs. New proposal and paired ranking measurements are needed before adoption. Existing masked replay, submission defaults and Kaggle staging are unchanged.
