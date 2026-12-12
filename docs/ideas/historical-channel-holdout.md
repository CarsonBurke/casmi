---
idea: historical-channel-holdout
title: Measure family reuse in historical channel decisions
status: open
since: 2026-12-11
pitch: Rebuild a release decision from source evidence while excluding each whole family at inference and measure the exact dependence on access to related answers.
---

# Measure family reuse in historical channel decisions

## Claim

Use cross-source agreement to judge when a generated structure deserves the top slot against a catalogue member. Recover the candidate evidence entering that decision before any final calibration. Keep every source's order fixed and learn a single conditional log-odds correction with the entire chemical family held out. Pair this with the identical pooled fit to locate gains that require repeated access to the answers and isolate the evidence that transfers to unseen chemistry.

## Attempts

### 2026-12-11: Reprice two source heads on fixed historical release offers

[Decision refit](../experiments/2026-12-11_discovery_decision-refit.md) crossed all 581 families in turn. The pooled fit beat release by .00076 mixed and the held fit lost .00075. Pooled optimism measured +.00151 [+.00032,+.00345]. The held member gain of .00886 came with a .05520 masked loss, spanning both NP and Enveda. Of 776 supervised decisions only one member had a hypothesis target and every masked target was a hypothesis.

Failure locus: comparison. Pooling answers can change the preferred decision even with this small correction. Holding families out addresses that reuse here. The source label still tracks the artificial mask almost perfectly, the incoming release retains supervised writer evidence, and conditional source likelihood does not account for each possible change in rank.
