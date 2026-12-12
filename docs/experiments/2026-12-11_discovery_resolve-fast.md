---
date: 2026-12-11
line: discovery
arm: resolve-fast
status: completed
topics: writer, generation, retrieval-recall
result: "Paired V5 synthetic queue preparation 2.10× faster at 16,384 literal targets and 2.77× at 65,227. Identical K16 and nested K8 IPC bytes on fixtures. No issuer change."
---

## 2026-12-11: resolve-fast (discovery)

Can the paired V5 resolver turn token tapes into ordered work queues with
less CPU and exactly the same chemistry requests? Records find for free-writer,
live-writer, free_resolve, resolve_blind, token decoding and stable frontier
located [37621](2026-12-11_discovery_free-writer.md) for the paired resolver
and [36072](2026-12-11_discovery_writer-complement.md) for the previous
512-draw single arm. 36072 checked 117,463 draws with 29,226 distinct literals
and 13,761 cold keys, 426.52 CPU-s including chemistry. The [live writer](2026-12-11_discovery_live-writer.md)
has 22 synthetic checks. The paired path already shares chemistry across
arms and budgets. It still decodes each distinct token prefix by iterating
NumPy scalars in Python and hashes literal/composition tuples on every draw.

Compare [free_resolve.prepare](../../scripts/discovery/free_resolve.py) with
[resolve_fast.prepare](../../scripts/discovery/resolve_fast.py) on synthetic
uint8 tapes. Load each ordered draw as an exact byte string. Decode ordinary
single-byte tokens by table, with an exact fallback for multi-character tokens.
Share a duplicate table across equal composition routes within each owner,
tracking full and nested first occurrences separately. Keep stable score order,
all target compositions and the original frontier and chemistry code.

Require equal eligible queues and target order, then exact nested K8 and full
K16 proposals after the same injected synthetic chemistry, including ties,
aliases, held keys, rejected literals and wrong formulas. Independently compare
[resolve_blind.rank](../../scripts/discovery/resolve_blind.py). No production
cache, issuer, historical tapes or protected examples. The result is for
preparation only. No chemistry throughput or scoring claim.

Use [fixtures and differential](../../tests/test_discovery_resolve_fast.py)
with two arms of 128 queries × 256 draws each, 72 token positions. Profile
roughly a quarter unique prefixes and a second mostly unique workload.
Mix bracket tokens, two-letter tokens, single-character spellings, early EOS
and ignored suffixes. Warm each implementation then compare medians in two
A B B A blocks per setting. Predict >1.5× preparation throughput on both.
Two admitted CPUs, one thread per numerical pool, 2G cap and 43s limit each,
0 GPU-s. Forecast 6–24 CPU-s (.0067 CPU-h) combined and .5 GiB peak RSS.
Floor ~2 CPU-s for imports, dictionary builds and sorted output materialization.
Two 128 × 256 × 72 tapes occupy 4.5 MiB plus masks and scores. Minimum RSS
~.18 GiB for imports and queues, including two concurrent results for parity.

### 2026-12-11 · Synthetic preparation only

37689 passed three tests in .21s with .01 GB sampled anonymous on the short
process. The tests compare every queue, target signature and target order,
then pass both implementations through the frozen resolver using injected
descriptions. Both arms and both budgets matched the independent single-arm
ranking and every published table matched byte for byte in Arrow IPC.
Cases cover ambiguous token spellings, terminal NULs, unknown indices after
and before EOS, nonfinite scores, ties, alternate route composition, stale
held entries, alias collisions, rejected records, saturated budgets and empty
queries. Existing held-key semantics remain in force. In particular, a stale
positive key on an otherwise valid spelling is not independently re-certified.

37692 warmed each variant on the same synthetic tapes and measured two
A B B A blocks per setting. All large-profile queues and target order agreed.
The profile includes byte decoding, stable sorting, deduplication and both
frontier builds. It excludes chemistry, cache access and publication.

| Eligible draws | Literal targets | Frozen CPU-s | Fast CPU-s | Speed ratio | Frozen / fast wall-s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 65,197 | 16,384 | .11477 | .05479 | 2.095× | .11515 / .05495 |
| 65,227 | 65,227 | .28903 | .10434 | 2.770× | .29001 / .10464 |

Process peak RSS .216 GiB and sampled anonymous .100 GiB. Scope 2.873 CPU-s,
process 3.082 CPU-s including imports. Most temporary queues are released
per call. The measured saving is .060–.185 CPU-s per pair of 128-query
tapes. This is a small fraction of a cold chemistry run. No production
integration, release or data registry addition. For a fresh issuer only,
replace the preparation call on validated V5 uint8 tapes and a unique
byte-indexed vocabulary. Keep the same resolver, validation and publisher.

Reproduce with
`scripts/host/cpujob --mem 2G --threads 2 --time-limit 43s --name discovery-resolve-fast-profile -- env CUDA_VISIBLE_DEVICES='' NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=1 PYTHONPATH=. .venv/bin/python tests/test_discovery_resolve_fast.py`.
