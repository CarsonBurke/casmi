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
