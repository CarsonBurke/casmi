---
date: 2026-12-11
line: discovery
arm: system-policy
status: running
result: unknown
topics: generation, writer, metric-key, eval-protocol
code: scripts/discovery/system_policy.py
scratch: data/tmp/discovery_system_policy_20261211/
---

## 2026-12-11 · Can the learned open-support ranking improve the complete system?

[Assembly](2026-12-11_discovery_assembly-rank.md) recovered 84/739 and gained .011417 RR25 over its four-ballot union, mainly by ordering. [Deepening search](2026-12-11_discovery_assembly-rank-deep.md) added 31 supported answers but lowered its score. [Direct](2026-12-11_board_loss-atlas.md) already has 792/845 answers in its 34,615 retained candidates, leaving at most .061126 weighted gain from entirely new keys. The [source shift](../reports/assembly-transport-2026-12-11.md) precludes adding estimates across these populations. Compare the two processes and their fixed combination on the very same 845 acquisitions with [independent grading](2026-12-11_discovery_system-grade.md). Prediction before issuance or grade, mixture minus Direct **−.002 to +.001**, fewer than five new hits unavailable in the full retained slate, a larger loss on 4-to-1 interleaving. Even a positive score here is development evidence only. No promotion. Refit history, source masks, identity and scan provenance still limit transfer.

Lock ordered arms direct, direct_library, assembly, mixture, mixture_library, confirm, new_only, tail, interleave. Both [incumbent](2026-12-11_discovery_system-incumbent.md) controls use descending raw logits with ascending canonical key for exact ties. [Assembly](2026-12-11_discovery_system-assembly.md) uses the four original 25-position lists and original graph ranking recipe including new compact-only fits for the two novel donor masks. Consume only its signed top 25 drawings. Preserve first appearance per metric key and exclude blanks, without replenishing from outside the 25. Compact those keys for the standalone *system* arm. This differs from the historical drawing-list convention when aliases consume positions.

Primary mixture uses .95 softmax over every retained Direct key and .05 softmax over unique available assembly keys by joint logit. Sum shared probabilities, leave Direct unchanged when the other list is empty and submit up to 25. The reserve is deliberately small, roughly one equal-sized slot, an uncalibrated policy fixed without looking at outcomes. Tie-break by key. Repeat with library-held incumbent scores. Confirm adds only shared mass and new_only adds only new mass, without reallocating suppressed mass. Tail keeps 24 incumbent keys and appends the first genuinely new key if available, else unchanged. Interleave adds one genuinely new key after every four incumbents until capacity, exhausting either queue as needed. Neither structural control infers membership from the evaluation panel.

Issue predictions and receipt atomically, hashing all IDs and ordered slots, both producers and source receipt. Verify 845 full UID hashes including :c3 suffix against the opaque scan axis, each owner's 25 source ranks, finite scores, strict canonical key syntax and the sealed release. No labels, no new model selection or hidden roster. Grade the entire menu at once with a separate worker against both controls, .85 × 607 members plus .15 × 238 masked, paired 581-family intervals. Confirm disjoint gain and displacement numerically. No claims for natural incidence.

Fixtures and issue via cpujob 3G two CPUs 47s each, estimate 2–9 CPU-s (.0025 CPU-h), .95 GiB RSS. Floor incumbent replay 1.12 CPU-s and .85 GiB RSS with 34,615 slots plus one sort/merge of 21,125 proposals and 845 ragged lists. Fixtures floor .4 CPU-s and .12 GiB. Zero GPU. Independent grade has its own registration.
