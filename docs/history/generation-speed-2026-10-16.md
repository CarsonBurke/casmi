# Generation experiment turnaround, 2026-10-16

The development condition-intervention runtime now traverses the common permitted
embedding bank once per session, reusing each loaded/normalized block across all
pending queries. Each query still uses the original FP32 GEMV and top-k operations,
block size 65,536, permitted-row order and tie behavior. Context shards remain
bound to the recipe and are reused across condition cells and resumed sessions.
Query-dependent novelty universes cannot be combined by this helper.

## Retained measurement

[Publication receipt](../../data/tmp/generation_speed_20261016_v1/publication.json),
[original observations](../../data/tmp/generation_speed_20261016_v1/profile/progress.json),
[source manifest](../../data/tmp/generation_speed_20261016_v1/manifest.json).

| Scope | Seconds |
|---|---:|
| Original setup, including input validation/hashing | 64.343 |
| Shared retrieval: all 428 supported development identities | **29.939** |
| Legacy singleton reference: first supported identity | 8.415 |
| Legacy singleton reference: last supported identity | 6.484 |
| Separate CPU publication verification | 6.230 |

The bank has 8,383,807 rows × 512 dimensions; this development universe permits
8,378,422 rows and retrieves four relatives. The denominator remains 436 identities,
including eight unsupported cases. Both sampled singleton references have byte-exact
relative rows and FP32 scores. Code/CPU tests preserve the per-query operations;
empirical singleton parity was checked only on the declared first/last identities.

Extrapolating the mean of the two measured singleton costs across 428 identities
gives **3,188.487 seconds**, a **106.5× extrapolated retrieval-preparation ratio**.
That full legacy population time was not measured. Neither complete generation
turnaround nor ranking quality, decoder outputs, MRR or LB uplift was measured here.
The initial prediction was 3–10× retrieval improvement; repeated host-bank loading,
upcasting, normalization and transfer cost more than that prediction anticipated.

GPU envelope **13755 failed its unchanged 110-second deadline** after all retrieval
and reference work finished, during final input rehashing. CPU job **13767 succeeded**
and published the separate v2 receipt after checking the saved context payload,
original source manifest and every original input/source byte. The original failed
job, status and artifacts remain intact. Publication binds the exact bytes parsed
and checks file stability; an interrupted envelope alone cannot publish a result.

## Implementation and execution boundary

`condition_factorial.py` requires a newly prepared recipe with the shared-retrieval
execution binding. Historical packets are unchanged. The runtime also shares bounded
immutable chemistry caches across raw accounting and condition cells. Sampling now
copies reused decoder buffers into a result allocation before one final host transfer;
this synchronization change helps multi-batch sampling, but not the default 4,096-draw /
4,096-batch recipe. These secondary changes have no measured end-to-end speed result.

The adopted `scripts/v13/run_condition_factorial.py` launcher is byte-identical to
the preserved `data/tmp/intellectual_execution_20261012/generation_proof_v1/source.json`
entry: SHA256 `a27f825eb1272681a9b3b97d98587cde83e8e7b3ecacd24cd216445b205406d7`.
It prepares a bound recipe and launch commands by default. Explicit `--submit` and a
successful correctness/preparation dependency are required before it queues resumable
sessions. This adoption does not continue B1, release holds or submit a model job.
