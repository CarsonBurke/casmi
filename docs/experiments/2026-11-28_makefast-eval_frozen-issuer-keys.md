---
date: 2026-11-28
line: makefast-eval
arm: frozen-issuer-keys
status: completed
result: The signed 739-owner W1 C3 issuer reproduced both issued files byte-for-byte in 302.82 s cold and 2.67–3.45 s cache-only. The first use keyed 73,672 drawings, and the repeated two-arm reads each had 147,344 hits and zero misses.
topics: speed, metric-key, kaggle-serving
---

## 2026-11-28 — Share the frozen issuer's stereo-retaining keys

The final issuer imports the overlay's `top_answers` and the frozen
`casmi.eval.candidates.dedupe_tautomers`. Its metric-key function passes
the input stereochemistry into RDKit's tautomer canonicalisation. Retain
the frozen shortlist and the deduper and delegate only its table lookup
to the current checkout. Use the existing `StructureValues` concurrent
cache under a separate chemistry-bound namespace. Load the pinned
chemistry itself in each worker.

Verify the adapter on the signed archive for 739 W1 C3 owners
(mlq 29417, `w1-oof-c3/shard-000/scores`). Check the original issuer, overlay
submit and manifest digests before reading. Replay both archived answer
tables through the exact issuer, then repeat with cache-only lookups.
Require both issued Parquet digests to match in each replay.

The shortlists expose at most 73,900 rows per arm. Expect 35k–65k distinct
spellings overall and about .20–.28 CPU-h to populate the current store,
against .04–.07 CPU-h for one 4 ms key per distinct spelling. Predict up to
360 s cold at four workers and 3–12 s on a reopened cache. Expect up to
2.2 GiB peak anonymous memory, including a frozen submit process, the
four chemistry workers and the input shortlist sort. The input columns,
imported packages and keys need about 1 GiB before allocator overhead.
Declare 3.3 GiB, four CPUs and 450 s, with no GPU lease.

The fixture runs the exact frozen deduper and compares the cold and
cache-only records on tautomers, stereochemical spellings, an isotope,
invalid strings and repeated spellings in distinct queries. All eight
literal keys and all selected rows agreed. The adapter restored the
original lookup outside its context. The first call missed eight, the
second hit eight, and a new cache-only context hit all 16 requested keys.

[Verification driver](../../data/tmp/makefast_eval_20261128/verify_issuer_bridge.py).

### 2026-11-28 — W1 C3 issuer replay

Job 29579 reproduced both issued Parquet files byte-for-byte in both
replays. Cold issuance took 302.82 s for the two arms. The first arm keyed
73,672 drawings and the second reused them all. Repeating both arms took
2.67 s, with 147,344 hits and zero misses. Time spent inside the bridge
fell from 300.32 s to .68 s. The shared table occupied 2.3 MiB afterward.
The job's anonymous-memory peak was 3.0 GiB, above the 2.2 GiB estimate
and below its 3.3 GiB cap.
The first pass includes the cold chemistry cost and exceeds 300 s on its
own. This comparison reuses the signed writer answer tables, so it times
the issuer only.

Repeat the two-arm cache-only read in a fresh process after adding the
worker source digest to the receipt and switching its CPU bound to the
declared MLQ grant. Expect under 5 CPU-s and 4–12 s command wall including
input digest checks, less than 1.4 GiB anonymous memory against about
.55 GiB of input columns and imported code, and zero GPU time. Declare
2.1 GiB host memory, four CPUs and 30 s.
Job 29580 is the extra cache-only verification. The cold and cache-only
fixture passed with the final two-source receipt checks.

Job 29580 hit its 2.1 GiB anonymous-memory cap and timed out during
reclaim. Retry with the successful replay's 3.3 GiB cap. Predict at most
3.0 GiB anonymous memory, under 8 CPU-s after admission, and 45 s
including digest reads and filesystem variance.

Job 29583 verified the final adapter in a fresh process. Both issued
files again matched the archive byte-for-byte. Issuance took 3.45 s,
including .74 s in the bridge, with 147,344 hits and zero misses. Peak
anonymous memory was 2.90 GiB. Both source digests and the original
store generation appeared in the receipt.

[Cold and warm receipt](../../data/tmp/makefast_eval_20261128/issuer-c3.BUGgNX/issuer-bridge-c3-receipt.json) ·
[Final verification receipt](../../data/tmp/makefast_eval_20261128/issuer-c3-verified.Eg12Fy/issuer-bridge-c3-receipt.json).

### 2026-11-28 — Release integration decision

Kaggle-v8 kept the original frozen issuer. Its cache under
`frozen/data/cache/rdkit-2026.03.3/metric_keys/` already persists
across runs and arms. In job 29478, about 14 s remained after the
458 s writer in the 472 s assay. This difference includes the
issuer and assay overhead. The earlier roughly 850 s estimate
referred to the writer's post-scorer `serve.keyed` work, which the
writer bridge covers. The separate issuer adapter remains a parity
witness outside the release path.

[Writer and assay timings](../../data/tmp/makefast_eval_20261128/w1-bridge-verification.json).
