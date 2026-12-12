---
idea: paired-spectrum-response
title: Learn the spectral response to moving a bond from measured isomer pairs
status: open
since: 2026-12-11
pitch: Teach a model which measured peaks should change when a specific atom moves, using matched acquisitions of two structures as supervision for decisions on a single unseen scan.
---

# Learn the spectral response to moving a bond from measured isomer pairs

## Claim

A molecule recorded under more than one acquisition is a distribution of outcomes. Two constitutional isomers give contrasting outcomes. Use real pairs with matched instrument, source, precursor formula, adduct and energy. Train a function of two graphs and one observed scan to recover which ions move in intensity, which disappear, and which are irrelevant to a particular site. Swapping graphs must negate its evidence. Supervising the sign of the difference for shared peaks makes useful signal available even when the fragment masses of both candidates match perfectly.

The other measurement is training supervision. The reader used at inference needs only the two structures and the measurement being explained. Expose the competing explanations to one attention network, so a coherent set of pathways can jointly win when no peak is decisive. Give generation access to the same score to decide which bond to move. Learn conditional confidence from matched and deliberately opposed examples before using this score inside a catalogue comparison.

## Attempts

### 2026-12-11: Train on matched pairs and intervene on real finalists

[The 91,844 parameter response model](../experiments/2026-12-11_v34_response.md) achieved .81513 on 261 close pairs vs .67146 for the earlier local scorer. The raw physical comparator reached .84004. Disabling edit input reached .83621. [The first attention values](../experiments/2026-12-11_v34_activations.md) carried 61.7% of the common structural offset change. In the measured instrument condition a direct override cost .02520 weighted RR on 845 owners.

Failure locus: training-signal. A preference for one structure can help individual assignments while opposing the direction that the measured response supports. Train on the exact retrieved competition and retain distinct evidence and prior controls.
