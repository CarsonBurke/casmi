---
idea: one-pass-conditionals
title: One pass, every conditional
status: open
since: 2026-11-09
pitch: a two-stream causal model gives all 8 block conditionals in one pass: 8x the signal, 8-16x cheaper exact likelihoods
topics: speed, architecture
---

# One pass, every conditional

## Claim

**One pass, every conditional.** The chain rule over 8 blocks costs 8 passes because a mask hides one
block at a time. A two-stream causal model (content stream sees a block's values, query stream does not;
atoms sorted by block, attention and the triangle sum restricted to earlier blocks, the triangle sum as
per-block partial sums accumulated in order) gives all 8 conditionals in one pass: 8x the training signal
and 8-16x cheaper exact likelihoods.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## First test

- Fails if: leaks; the test is exact (change a later block, earlier predictions must not move).

## Attempts
