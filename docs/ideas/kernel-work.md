---
idea: kernel-work
title: Kernel work from the profile
status: open
since: 2026-11-09
pitch: from the profile, fuse the pair-tensor passes, keep bf16 through LayerNorm and run triangle sums as batched matmul, so the step runs at the card's arithmetic, not a tenth of it
topics: speed, compute-infra
---

# Kernel work from the profile

## Claim

**Kernel work from the profile.** The step runs at roughly a tenth of the card's arithmetic: normalise
and gate pair tensors in fewer passes, keep bf16 through LayerNorm, triangle sums as batched matmul on a
channels-first layout held across the block, no permute copies.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts
