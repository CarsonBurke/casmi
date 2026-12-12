---
date: 2026-12-11
line: discovery
arm: live-fingerprints
status: completed
result: "37764 passed 13 synthetic CPU checks. Four indexed drawings required no fingerprint parsing and reproduced three primary hits exactly. Four other unique drawings incurred four total parses across reorder, eviction and native cache commit. Real deployment parity remains untested."
topics: release, kaggle-serving, eval-protocol
code: scripts/discovery/live_fingerprints.py, scripts/discovery/live_search.py
---

## 2026-12-11: live-fingerprints (discovery)

[Live search](2026-12-11_discovery_live-search.md) required a complete literal SMILES to fp map. [Live store](2026-12-11_v35_live-store.md) established why key-level lookup aliases drawings. Records search for drawing fingerprint, packed fingerprint, indexed DB and Morgan cache found [Direct](2026-12-11_discovery_direct-issue.md) using prior caches but no live native binding. [Data](../data.md) identifies isomers/fp.npy and the sparse Morgan store as the two representations.

Bind `_isomer_row` including alternate hypotheses to the corresponding retriever `fp_u64`. Require the same literal bytes at that row, including a compacted retriever. Resolve only other unique literals through the installed serving fingerprint batch function and a run-private native scratch cache. Supply the resulting mapping to the finalizer before scoring.

Predict zero indexed fingerprint parses, zero repeat parses over reordered queries, agreement with native packed bytes for new drawings and rejection of wrong, empty, conflicting or misaligned rows before scoring. Compare cache append and post-commit reads with a deliberately tiny commit limit. Exercise the archived producer where source files exist. No training or real data, models, reference assets or protected queries. Fixture CPU job with two CPUs, 3G cap, 41s limit, zero GPU-s. Minimum ~2 CPU-s, .4 GiB for Python, native libraries, tiny E and one cache commit. Predict 5–13 CPU-s (.0037 CPU-h), <1 GiB peak RSS. Same budget for a corrective run if needed. No persistent output.

## 2026-12-11 Native lookup and cache checks

Job 37764 passed nine [fingerprint checks](../../tests/test_discovery_live_fingerprints.py) and four [search checks](../../tests/test_discovery_live_search.py) in 3.50s of pytest, 5s job wall, 0.47 GB anonymous and resident, 0.56 GB with page cache. The archived native runner fixture reproduced all three pre-merge hits exactly for a four-row input including an alternate. The fixture disabled the provider's parser entirely. A compacted table with two deleted rows returned the original physical bits. Negative and out-of-range ordinals, booleans, nonintegers, missing bits, conflicting duplicate drawings, a changed retriever and a swapped literal failed closed.

In a separate check, one generated drawing came from the existing C3 memo. The run needed four parser calls including that warmup for four unique spellings across three packets. Duplicate and reordered proposals and a cleared memo did not add calls. `CCO` and `OCC` had equal fingerprints in different cache rows. The provider held pending packed rows until a forced three-row native commit and rebound those rows from sparse indices. Scratch was empty after context exit.

Use the [provider](../../scripts/discovery/live_fingerprints.py) for an entire sequential deployment. The [search binding](../../scripts/discovery/live_search.py) still accepts an explicit fingerprint mapping.

```python
with LiveFingerprints(scratch_dir) as fps:
    search = V32Search.from_serving(fps, key_of=store.key_of, **assets)
    roster = store.score(observations, inverse=inverse, writer=writer, search=search, issuer=issuer, reader=reader)
```

Indexed means the producer supplies its `_isomer_row` or the provider already saw that spelling on an indexed row. No per-drawing parser runs for those fingerprints. The check concerns this provider alone. Private scratch covers other proposals via `pack_fp2048` and the serving memo plus a native `FingerprintCache`. Upstream key resolution and Forward still do their own chemistry. Correct alignment of the mounted database and fingerprint arrays remains a release requirement. The native tests depend on the [three documented v32 modules](2026-12-11_discovery_live-search.md) and skip if absent. No production data, reference assets, trained weights or protected queries were read.
