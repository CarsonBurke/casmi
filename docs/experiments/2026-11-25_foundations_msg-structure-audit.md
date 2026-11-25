---
date: 2026-11-25
line: foundations
arm: msg-structure-audit
status: completed
result: "Blind metadata-only MassSpecGym at 10 ppm adds 20 exact z_np keys in 431 nominees, reach 18/204 to 38/204. Official train overlaps 84/97 W1 NP nonmembers and 186/500 NP500 keys."
topics: data-sources, retrieval-recall, c3-absent-truth, eval-protocol
code: scripts/foundations/msg_audit.py
scratch: data/tmp/foundations_20261125/msg-structure-audit
---

## 2026-11-25 · Blind source nomination and split overlap

The [open-source audit](2026-11-24_iso-rag_open-source-c3.md) found 21 exact z_np omission witnesses in MassSpecGym structure metadata, plus three catalogue witnesses already recovered by [blind variant nomination](2026-11-25_iso-rag_catalogue-variant-nomination.md). Test whether the 21 source identities are available through production-like blind nomination. Reuse all 204 sealed z_np median neutral masses, including the scanless query, and the same 10 ppm window. Derive neutral mass only from the available source molecular formulae, apply the existing catalogue eligibility and count one row per query and corrected metric key. Freeze the list before opening exact truth and compared reach. Inspect candidate load along with the increment over the archived 18/204 variant union. Predict 15–21 extra exact identities. This measures reach only.

The [MassSpecGym revision](https://arxiv.org/html/2606.19624v2) calls its revised checkpoint set data-safe for its own split. Separately intersect the exact structure keys of its official train fold with the full frozen W1, W1 NP nonmembers, NP500 and z_np. This tests possible supervised identity exposure for checkpoints using that fold. It cannot establish membership of a specific initializer, independent acquisition provenance, or model leakage on disjoint keys. Use only source drawings and split fields. No released peaks, model weights or historical DreaMS embeddings enter this arm.

Minimum work is one 261 MB input hash and split-column scan, one projection of the signed 1.9 MB structure ledger, one bucket join, and cached skeleton and exact key lookups. Estimate a floor of 3 CPU-s, 3 wall s and .45 GiB peak resident memory. Forecast 8–65 wall s, 8–100 CPU-s, .60–1.8 GiB peak RSS and zero GPU work and VRAM. Use two CPUs, 3 GiB and 105 s through cpujob.

### 2026-11-25 · Results

CPU 26105 issued 431 distinct query-key nominations across the 204 guarded z_np queries. The latest structural archive reaches 15/204 and the admitted variant union reaches 18/204. Twenty additional exact truths from MassSpecGym each match the held formula, so the combined reach is 38/204, a gain of 9.80 percentage points over the variant union. The complete source arm averages 2.11 candidates per query with a maximum of 18. The 20 recovered queries have median 3 and maximum 13 source candidates. The remaining potential source key is at 11.69 ppm under the measured query neutral mass and source formula mass. Our 10 ppm window stays fixed. No model scores, reference acquisitions or rank credit enter this result.

| Panel | Queries | Exact key in MSG release | Exact key in MSG train |
| --- | ---: | ---: | ---: |
| W1 | 2,750 | 1,235 | 1,070 |
| W1 NP nonmember C3 | 97 | 92 | 84 |
| NP500 | 500 | 271 | 186 |
| Guarded z_np | 204 | 21 | 15 |

Total was 16 wall s and 19.44 scoped CPU-s with 1.68 GiB peak RSS, 1.66 GiB sampled anon and 2.85 GiB including page cache. GPU busy and VRAM were zero. [Bound output](../../data/tmp/foundations_20261125/msg-structure-audit/manifest.json) · [Reader](../../scripts/foundations/msg_audit.py)
