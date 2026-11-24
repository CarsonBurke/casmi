---
date: 2026-10-26
line: legacy
arm: october-27-utc-15166-host-repair-works-required-program
status: legacy
result: MLQ 15166 host repair works (zero graph breaks, 3 Dynamo graphs, outputs byte-identical, A/C 4.02x diagnostic only) but required program provenance incomplete (2-3 program route evidence FAILED); no adoption
topics: speed, forward-model, compute-infra
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6555 at b2b89c7b
---
### October 27 UTC: 15166 host repair works; required program provenance incomplete

MLQ15166/12093 failed exit1 in62.541s lease/61.369472s child. Nativefullgraph has zero graph
breaks and3Dynamo graphs; allthree arms completed. Independent audit confirms all15saved
dictionaries/45FP32vectors finite and byte-identical (all1920/132real); flags/input/model seals
checked. MedianGPU1943.026245/1896.653564/482.865356ms, A/C4.023950x diagnostic only.
Onecandidate program (two segment/two amax calls) is retained; twoFXcache hits/one miss do not
identify the missing exact baseline program. Required2–3actualprogram route evidence FAILED.
No oldbaseline substitution, threshold relaxation, adoption or rerun for code alone.

Improved failure receipts worked: bindings verified, runtime flags retained, final model hash
6930ccf2... matchesinitial; startup52,924,416bytes/maximumobservedarm6,076,110,336bytes.
Source/raw audit: `data/tmp/forward_canonical_nn_qualification_repair_20261027/result-review.json`
(SHA75cabcbbeed22093b665c7dfe27cdfe5c8b4fedf47c0cd01abe8c61d2a6d6726).

After terminal/source-audit release, applied the independently reviewed rebased v3 patch. Actual
integratedmain strictMETA loads v2step5180 140keys/zero blocks and v3step5772 166keys/two blocks;
no neural forward/CUDA. Existing31targeted checks pass; three new config/META checks pass after
correcting their layer-count fixture to the actual six-layer schema. Source hashes match the
reviewed model b66e6dee.../trainer542b9052... exactly. Evidence:
`data/tmp/forward_v3_restoration_rebased_20261027/integrated-main-META.json`.


