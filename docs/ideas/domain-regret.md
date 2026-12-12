---
idea: domain-regret
title: Pick models whose gains survive changes in experimental conditions
status: open
since: 2026-12-11
pitch: Replay the choice of model across independently measured spectral domains before trusting a development gain.
---

# Pick models whose gains survive changes in experimental conditions

## Claim

Construct a challenge roster using measured acquisition conditions before reading any model output. Choose models on whole libraries, instrument types, scan multiplicities, polarity and measured precursor ranges while withholding every relative of the receiving molecules. Learn which gains are portable to new sources without learning from public scores, even when the historical study enriched the comparison for easy catalogue answers. Compare the model picked by pooled accuracy to the one with the smallest worst source regret. A model that remains competitive under changing mixtures can support faster iteration than one that only wins under a single favorable mixture.

## Attempts

### 2026-12-11: Acquisition and W1 transfer

[Leave-domain study](../experiments/2026-12-11_board_domain-replay.md). The apparent v15.9 gain over v8 replicated on 1,532 family-disjoint W1 owners despite reversing on the board. Across 24 fixed contemporary arms, 250 of 1,103 library transfers reversed at ≥.01 source separation. Worst observed regret .05915 for pooled selection and .08500 for minimax, with uncertain difference. Selector separation leaves common acquisition and model-design biases.

Failure locus: comparison
