---
idea: precut-competition
title: Use discarded competitors to estimate where to search and which keys to rank
status: building
since: 2026-12-11
pitch: Learn the chance that a retained search key, an exclusive writer key or a discarded key is correct from the evidence before shortlisting.
topics: decision-layer-2q, shortlist, metric-key, retrieval-recall
---

# Use discarded competitors to estimate where to search and which keys to rank

## Claim

The alternatives discarded before a costly reader sees a query still tell us which hypotheses are credible. A tightly concentrated retained peak and a broad set of compatible discarded isomers can look identical after pruning. Predict whether the answer survived, whether a writer supplied it exclusively, and whether extending the original search can recover it. Let those event probabilities control both rank competition and subsequent allocation of search. Estimate the relative odds among particular molecular identities separately. New spellings of an old drawing spend no extra probability, while the arrival of a genuinely distinct rival can change the within-source competition.

This specializes [open support](open-support-key-posterior.md) and [retrieval failure](retrieval-outside-choice.md) to a policy with a known pruning step. In a complete system, changing the search budget would redistribute a common probability measure over added keys and the unresolved remainder.

## First test

Use the entire list of canonical competitors from a fixed measured search and its actual writer offers. Compare evidence from before and after truncation on unseen families and on whole acquisition libraries, keeping every visible key identical. A measured improvement in predicted survival should also survive replacing the discarded measurements with other queries' width-matched alternatives as a negative control. Test calibration and actual rank quality separately.

## Attempts
