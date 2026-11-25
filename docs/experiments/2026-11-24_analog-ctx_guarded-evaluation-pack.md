---
date: 2026-11-24
line: analog-ctx
arm: guarded-evaluation-pack
status: completed
topics: analogs, metric-key, dev-panels, eval-protocol
result: "Staged 303,162 np500 and permuted rows, 76,600 H1 rows and 1,371,319 W1 rows with the frozen candidate and guarded physical acquisition bindings."
code: scripts/analog_ctx/eval_pack.py
scratch: data/tmp/analog_ctx_20261124/eval
---

## 2026-11-24 · Bind the three frozen scoring populations

`casmi.records find 'scorer-failure'` identifies the [np500 and dev baseline read](2026-11-24_gemini_scorer-failure-2-25-anatomy.md). Score all 303,162 np500 fixed DB rows, including the identical permutation roster, the 76,600 keyable H1 served candidates, and the 1,371,319 W1 stage-2 rows. The np500 permutation uses its pre-existing nearest-mass spectrum-bag swap and reretrieves its donors against the same joint embargo. The W1 alignment uses the formula hypothesis of each candidate group. Retrieval never reads that formula or the truth label. Reuse physical donor rows from the guarded coverage build wherever the query scans agree.

**Prediction and compute.** Expect at least 99% of the original candidate rows have usable graph records, and at least 90% of queries have a retained donor with real peak evidence. Output score order is canonical (qid, ik14), with one candidate row per physical source drawing. Expected CPU budget .55 CPU-h for np500, np500-perm and H1 together and .8 CPU-h for W1, including about 450–700 CPU-s of contested-index search for permuted np500 and W1. The work floor is approximately .045/.22 CPU-h, respectively, to read cached graph/peak arrays, perform exact four-donor local correspondences once per physical row, and query the index on the held acquisitions. Peak anon predicted 3.5 GiB above a 1.1 GiB payload floor for the per-shard graph and atom map buffers, interpreter, and masked library working sets. Four CPUs, 5.5 GiB cap, zero GPU-s. Stage the panels separately in the queue.

### 2026-11-24 · Result

Jobs 24949, 24958, 24959 and 24969 staged all 303,162 right np500, 76,600 H1, 303,162 permuted np500 and 1,371,319 W1 candidate rows. The np500 candidate keys, labels, and formula order match bitwise between the right and permuted rosters. CPU totals were 60.39, 40.53, 374.24 and 661.39 s, with peak anonymous 2.23, 2.40, 2.54 and 2.93 GiB. The pack uses candidate-proposed formula on H1 and W1, and the fixed formula of each supplied np500 pool. The archives use 1.3, .34, 1.2 and 6.0 GiB for staged arrays. Gate inference consumes these packs without rerunning graph correspondence or spectral search.
