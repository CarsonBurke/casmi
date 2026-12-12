---
date: 2026-12-12
line: discovery
arm: inverse-cross
status: running
result: unknown
topics: inverse, eval-protocol, architecture, dev-panels
code: scripts/discovery/inverse_cross.py
scratch: data/tmp/discovery_inverse_cross_20261212/
---

## 2026-12-12 · Does the earlier head and width conclusion generalize to the real retained rivals?

[38073](2026-12-11_discovery_refit-model-history.md) found a strong gain on a supplied-formula population from replacing the original Stage A head with a jointly trained inverse, and using 9,216 instead of 2,048 bits. [38215](2026-12-11_discovery_inverse-live.md) instead showed that the catalogue joint model trails the old Spec2FP-v4 on the 845 historical retained lists with search and writer rivals. They differ in architecture, data and training schedule. No record surfaced for the matched Stage A test on these offers. Reproduce the earlier comparison at fixed inputs before using these directions to improve the model. Split the spectrum score into explicit fingerprint and learned embedding parts to see which actually transfers. Key precondition is a verified physical projection across all four arms and both representations. Prior [density check](2026-12-11_discovery_refit-model-density.md) is strong reason to test raw and normalized bit-only scores separately. Include the incumbent and 38057 native scores. No optimization, no reordering of offers or candidate selection by label.

Predeclare matched contrasts for changing the objective/head at 2,048 and 9,216 bits and changing width under either objective. Include catalogued negatives versus the basic joint model, refitted Stage A vs legacy at the same width and catalogue vs legacy. Compare embedding-only and explicit-only at each endpoint. Include prior-inclusive raw logits at 38057 for a test of explicit prevalence. The prediction, before opening these new scores, is .149 M2 Stage A, .169 M2 joint, .136 wide Stage A, .164 wide joint, .17768 known catalogue and .28198 known historical Spec2FP-v4. The head gain at fixed 2,048 bits should survive but widening should lose most of its gain because the live retained slates contain far more near rivals. Expect at least .065 difference between M2 Stage A and the native incumbent from factors outside the head. Predict the learned embedding alone outperforms explicit in 38057, and raw bit logits alone are below .120. Report family-bootstrap simultaneous contrasts on all historical cases and member, masked and other strata. Hold 839 as a sensitivity. Never interpret as blind or public score.

Use the signed scoring inputs from 38197, no protected data, exactly 34,615 slots and 34,387 distinct literal drawings. CPU tests synthetic, cpujob 1 CPU 3G 30s, forecast 2–6 CPU-s and .78 GiB RSS against 1.5s/.4 GiB minimum. Single GPU issue via mlq and gpuscope 2 CPUs 4 GiB host 4 GiB device 28s. Predict 4–11s lease, .003 CPU-h, 2.2 GiB RSS and 2.8 GiB GPU, vs ~3s authentication, 1.2 GiB RSS and 1.1 GiB GPU based on 38205. Share decompositions in the same scoring pass. No duplicate candidate encodings within a model. Score and grade in separate processes. CPU grade cpujob 2 CPUs 4 GiB 36s, predict 4–14 CPU-s and 1.8 GiB RSS vs 2s/.6 GiB imports, fixed panel reconstruction and checksums. Keep only compact frozen predictions and aggregate summaries.
