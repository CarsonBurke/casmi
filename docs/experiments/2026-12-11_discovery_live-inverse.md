---
date: 2026-12-11
line: discovery
arm: live-inverse
status: completed
result: "37571 passed eight synthetic CPU checks. One live Spec2FP-v4 encoding serves search and V5 inverse projection, retaining the exact primary drawing for shared keys through rank 27. Supplying v32 primary scores and log_L_E remains external."
topics: retrieval-recall, eval-protocol, shortcut-leakage
code: scripts/discovery/live_inverse.py
---

## 2026-12-11: live-inverse (discovery)

[Writer complement](2026-12-11_discovery_writer-complement.md) found 32 additional masked answers from native V5 offers. [Direct](2026-12-11_discovery_direct-issue.md) recovered the archived evidence on 34,615 retained keys but took fingerprint and physics dictionaries assembled separately. [Raw equivalence](2026-12-11_v35_raw-equivalence.md) concerns a later physical reader with a supplied roster. Records search found no prior implementation joining live V5 proposals to the exact physical fields of the winning primary v32 drawing on one fresh query.

Pass an anonymous raw scan group to the existing Writer and the production v32 cleaner. Share one Spec2FP-v4 encoding between primary search and Direct inverse projection. Test canonical collisions, high-scoring excluded alternative hypotheses, tie-breaking by original raw key, mixed data representations and source fallbacks on synthetic examples. Require the exact retained drawing to supply its output string, packed Morgan bytes and search-only physics. Test a synthetic v4 score against an independent numerical reference and the production query packer, with identical ranks and no extra query encoding. The caller must provide the original primary search engine and frozen assets. No replacement score, label, form of held data, deployment, new fit or real read.

Predict zero changed keys, ranks or evidence terms versus the independent fixtures, including the low-ranked shared case. CPU fixtures only via cpujob 2 CPUs, 3G, 37s cap. Minimum one Python and production torch import (~2 CPU-s and .35 GiB), expect 3–10 CPU-s (~.0028 CPU-h), .9 GiB RSS, no GPU. No retained payload.

### 2026-12-11 · Single-query fixture

37571 passed all eight [tests](../../tests/test_discovery_live_inverse.py), 2.97s pytest and .50 GiB sampled anonymous peak. The real [Writer stream](../../src/casmi/v33/live_writer.py) on a tiny synthetic model issued CCCC. A synthetic v32 producer offered CC(C)C and a higher scoring alternate hypothesis for CCCC. The [adapter](../../scripts/discovery/live_inverse.py) removed the alternate before computing ranks, kept CCCC as writer-only, and returned both original spellings. The production [cleaner](../../src/casmi/v32/input.py) and [v4 encoder](../../src/casmi/retrieval/spec2fp_window.py) kept all three fixture peaks, instrument ID 2 and normalized energy .2. One encoder invocation sufficed. The four inverse terms on both candidates agreed with an independent Torch computation within 1e−6 absolute plus 1e−5 relative tolerance. This cross-backend comparison tests numerical agreement. It does not prove bitwise identity. Direct ranked the two keys in the expected order for the same observation.

The alternate and catalogue populations remain separate. On a synthetic primary list with 27 canonical keys, the shared writer key at search rank 27 survived. Its winning raw key, fingerprint bit and log_L_E followed the highest score and lexicographically least original key even after input reversal. A 26-way tie retained all 26. Further checks cover single-source fallbacks, empty input lists, duplicated original keys, malformed fingerprints, conflicting query identities and injected labels.

For live use, construct `LiveInverse(window_scorer)` once. Its `query(rows, writer=writer, search=search)` invokes the search callback with the anonymous clean bag, the same window scorer and its encoded vectors. The callback must supply the complete pre-cutoff v32 primary ranking as `SearchHit` records including canonical and original keys, exact drawing, packed fingerprint, original log_p_ppm, log_p_iso and log_L_E, and explicit precursor flag. The anonymous bag ID is constant and must never serve as a cache key. Use `observation.ranked(issuer)` with the verified Direct packet to recover ordered keys and drawings. A producer already holding an encoding can call `resolve` directly.

The exact v32 producer is still required. [The archived construction](../../scripts/discovery/choice_inputs.py) reads canonical scores, assembled primary structures and the separate E output. The live v4 retriever alone supplies none of that ranking or E likelihood. The V34/V35 physical reader uses a different score contract. Real model weights, catalogue retrieval, full serving, timing on real queries and score transfer were outside these fixtures.
