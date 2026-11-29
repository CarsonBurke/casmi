---
idea: cross-channel-slot-decision
title: Decide member versus hypothesis per slot from evidence
status: open
since: 2026-11-29
pitch: the issued list is one posterior over catalogue members and written hypotheses; choose each slot's channel from P(truth absent | evidence), never fix it upstream
topics: c3-absent-truth, catalogue-prior
---

# Decide member versus hypothesis per slot from evidence

## Claim

The served writer fixes which issued positions hold a catalogue member and which a hypothesis before any
evidence about absence is read. Slot fill then only permutes within channels. The truth is in exactly one
channel. MRR-optimal issuance interleaves the two channels' ordered lists by each query's posterior that the
truth is absent from the catalogue, together with each channel's within-list confidence. Every slot is a
decision over both lists, so no truth is blocked by the channel layout. The absence posterior should rest
on what the spectrum says about each candidate (forward likelihood across the best member and the best
hypothesis, analog and library match strength), not on writer likelihoods shaped by the catalogue. That makes
it valid when board C3 truths are genuinely absent. At the ceiling it removes all channel-blocked loss
(.030 of nominal W1 board, plus part of a further .025) without touching heads where a member is right.

## Attempts

### 2026-11-29: promotion gate on W1 v2

[Record](../experiments/2026-11-29_c3-order_truth-vs-leader-mechanism.md).

The attempt is a binary family-held LightGBM gate that moves the first issued hypothesis above a slot-1 member.
On served non-W1-ranker features it scores nominal board +.0072 [+.0038, +.0109]: C3 +.0285, C2 −.0047, C1 −.0114.
It reads mostly c2/A′/F0 likelihoods of the hypothesis.
Failure locus: inputs. The gate's absence signal is dominated by writer likelihoods that W1's masked PubChem
truths may inflate. A single binary promotion of one row is also a narrow action set, not a full interleave.
Cost: under one CPU-minute, an exact permutation of the archived issued lists; no GPU, H2 or board read.
