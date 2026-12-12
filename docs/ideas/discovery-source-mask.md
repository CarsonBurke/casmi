---
idea: discovery-source-mask
title: Teach the ranker to judge an identity without its search nomination
status: open
since: 2026-12-11
pitch: Use every independent nomination as a controlled opportunity to train discovery when another source goes silent.
---

# Teach the ranker to judge an identity without its search nomination

## Claim

The search and generator often agree on a strong answer. Each agreement can train the system to recognize that same molecule directly from the spectrum when only the generator supplied it. Remove the redundant nomination before deriving the evidence of search strength or agreement. Keep all candidates that would still have been found and every observation that would still have been affordable. Average over the possible failures without using the answer to choose one. Model how diagnostic the remaining evidence is separately from the probability of a source failure. A discovery score trained across realistic failures could identify a credible rare synthesis even when a donor-based engine overwhelmingly prefers an established neighbour.

## Attempts

### 2026-12-11: Exhaustive single omission during final price training

[37868](../experiments/2026-12-11_discovery_source-mask.md) more than doubled writer-only RR to .30659 across 31 answers with three new firsts. It lost 23 member firsts and gained one. Mixed RR fell .01633. Indicators contributed +1.894 of a +2.096 logit shift on writer-only answers. An intercept restoring the expected training count reduced member damage but returned every new writer-only first. Removing agreed nominations supplied useful supervision and distorted how common a successful discovery looked on factual proposals. The mismatch was concentrated in which owners received the extra mass. A better model of genuine search failures is still needed.

Failure locus: training-signal
