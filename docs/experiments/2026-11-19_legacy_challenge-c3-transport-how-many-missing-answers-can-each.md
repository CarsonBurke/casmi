---
date: 2026-11-19
line: legacy
arm: challenge-c3-transport-how-many-missing-answers-can-each
status: legacy
result: insertion gain comes only from pool-absent truths: e180 C3 353/464 absent, 268 rescued (MRR .389); pub C3 136/585, 52 rescued; np-ex 1/97; e180-public gap .2596 = .1479 absent share + .1117 outcomes
topics: c3-absent-truth, eval-protocol
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11922 at b2b89c7b
---
### challenge-c3-transport — How many missing answers can each validation source test?

On all 97 NP-examples C3 queries, one truth was absent from the original candidate pool and insertion placed it second. The +.0017 source-average gain is dominated by queries where the truth was already available. Public C3 had 136/585 absent, with 52 rescued in 25 and .159 MRR among absent truths. Enveda-180 C3 had 353/464 absent, with 268 rescued and .389 MRR. Symmetric two-group standardization decomposes the .2596 e180–public gap in net insertion gain into .1479 for the change in absent/present frequencies and .1117 for the change in conditional outcomes. These are simulation-specific associations. All 334 positive changes across the 2,750 queries came from pool-absent truths. One known archive disagreement, query 773, gives identical RR in the two arms and does not change the decomposition. Job 21603 used .179 CPU-s and .117 GiB peak RSS, zero GPU. [Frozen inputs, uncertainty and interpretation](data/tmp/toys_20261119/astra/challenge/c3_transport.md).

