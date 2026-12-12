---
date: 2026-12-11
line: discovery
arm: density-input
status: completed
result: "V5 accepts 34,454 of 34,615 Direct drawings across all 845 owners (820 complete). 38 vocabulary misses, 123 over 162 tokens, zero heavy mismatches. All 19 missing formulas recovered."
topics: writer, eval-protocol, metric-key, shortlist
code: scripts/discovery/density_inputs.py, tests/test_discovery_density_inputs.py
---

## 2026-12-11 · Label-free V5 candidate spelling projection

[36335](2026-12-11_discovery_leader-channel.md) used a retained search traversal first, otherwise the V5 offer, with lexical stereochemistry removal and 34,577 of 34,615 vocabulary-covered rows. It retained counts and scores rather than the spellings. [36962](2026-12-11_v34_slate-drawings.md) verified every one of these literals across 34,387 distinct drawings, including 263 cases where the raw search key differs from the canonical key. Alternative spellings can change the graph. Every supplied nonempty formula matched the physical drawing, while 19 missing formulas were neutral. [36083](2026-12-11_discovery_writer-complement.md) establishes the common 845 raw query population. [37606](2026-12-11_discovery_writer-input.md) checked the V5 checkpoint configuration (8bed6d33 in 54727b31), including the 162-token length cap.

Before issuing any teacher-forced scores, bind [Direct offers](../../scripts/discovery/choice_inputs.py) to the signed query order in raw-v5-clean/queries.parquet. Owner numbers are addresses only. Keep every occupied slot in its original order. Pin vocab, signed opaque order, source bindings, search-first representative even when the Writer also proposed the key, and matching name and rank for each referenced Writer record. Use the pre-existing [36335 traversal](../../scripts/discovery/leader_channel_writer.py) with one lexical encoding per distinct spelling. The historical cache helper referenced in docs/data.md for c2rank is absent on this tree. Neither the 36335 numeric archive nor the masked donor spellings are candidate token stores. No donor lookup or active chemistry. Use exact nonempty elemental formulas, filling only the 19 absent formulas from the existing as-drawn cache. Check that heavy token inventory equals every supplied elemental coordinate except H. Leave every unusable row as zero-length with no tokens or formula and no substitution. No raw reference labels, grade, protected data, model weights, forward pass or rank evaluation.

Predict 34,577 vocabulary-readable before length and inventory checks, 19 exact missing formula repairs, under 100 additional length or heavy-count failures, and at least one usable spelling for each owner. Return CPU arrays on demand and keep only aggregate counts and their binding digest here. Real census via cpujob 2 CPUs / 3G / 36s. Floor one signed Direct and Writer read plus ~1.5M lexical tokens and 19 exact cache lookups, ~1.5 CPU-s/.5 GiB RSS. Expect 3–12 CPU-s (.0034 CPU-h) and 1.2 GiB RSS. Fixtures via cpujob one CPU / 2G / 26s, floor .6 CPU-s/.25 GiB imports, expect 1–4 CPU-s and .55 GiB RSS. Zero GPU.

### 2026-12-11 · Signed coverage

CPU job 37707 ran `python -m scripts.discovery.density_inputs` with V5 CONFIG.max_len = 162. Vocabulary coverage reproduced 36335 exactly. Of 34,577 readable drawings, 123 exceeded the model length limit, more than predicted. Heavy counts matched every remaining row. The 34,454 usable spellings span all 845 owners and 820 complete slates, with 1,917,889 tokens including BOS and EOS or 1,883,435 next-token targets. All 161 unusable rows retain their original position with zero length, formula and tokens. They require an explicit missing-evidence policy.

| Literal source | Usable | Total |
|---|---:|---:|
| Search, including shared | 24,092 | 24,230 |
| Writer only | 10,362 | 10,385 |
| Shared subset of Search | 3,099 | 3,105 |
| Raw key alias subset of Search | 262 | 263 |

All 19 missing formula fields were resolved through the cached neutral drawing. The model sees the 36335 lexical traversal with stereo markers removed. Heavy-count equality checks the formula constraint only. It cannot certify graph identity after lexical simplification or measure rank accuracy. No labels were used.

The [projection](../../scripts/discovery/density_inputs.py) has SHA-256 `b74ed9a2e41893f9bfe5c572af08990375e28efed8f1b2a231166708792048f7`. Array digests cover contiguous bytes in original Direct slot order.

| Binding | SHA-256 |
|---|---|
| Query order | `a3e26f59e7a3cf978eaf7d5e9309be54b4f668dc3b240e8fa14d3f60a30af051` |
| Direct slots | `1cf1dad892570a00198bd3e2438dae51bab089320c4846d6294d7433569f224c` |
| owner int64 | `aaf333de8a7e468e9189a6551124a330510cdf846685f8d168da760385a34192` |
| tokens uint8 | `12602d6f1241203ea5f0e5c04ff5e6df6ca0ca7f31f2722492cd837be8f56d76` |
| formula int16 | `8725e635aba2aea66d8c01a215a5d29beb16cce2b5d30268022e1e9d3d30b27b` |
| length int64 | `301e7a5c5157b1760f2d65e9ea78e039ddbfa332cf4ff78aaff752e4943bbeea` |

37707 used 3.17 process CPU-s and 1.28 GiB peak RSS including imports. The projection scope sampled 0.86 GiB anonymous, with memory peak 1.57 GiB including page cache. Job 37715 passed all nine [fixtures](../../tests/test_discovery_density_inputs.py) in 0.54 s, including stale manifests, owner permutations, cold aliases, mismatched ranks and formulas, cache repair and zero sentinels. The wrapper reported 0.01 GiB anonymous for this short job, an unreliable RSS estimate. Ruff checks and formatting passed. No persistent candidate array was written.
