---
idea: famous-truth-selection-prior
title: The selection prior is learned from famous truths
status: open
since: 2026-11-23
pitch: every prior and structure offset encodes 'is a labelled truth'; if hidden NPs are obscure, all are mispriced at once
topics: popularity, catalogue-prior, board-probes
---

# The selection prior is learned from famous truths

## Claim

The selection prior is learned from labelled truths, and those are famous. np-ex truths are 98% above literature
10, and board prior-only scores .121. Popularity, catalogue membership and the structure offsets in q and the
inverse all encode "is a labelled truth". If the hidden NP truths are obscure, every one of those terms is
mispriced at once, in the same direction, and no amount of spectrum modelling recovers it: the prior keeps pulling
the famous rival above the obscure truth.

This is the dev-to-board deficit's largest unmeasured lever. On dev, with the served rows, the truth is listed for
.96 of queries and the top 25 holds .919. Dev board-weighted RR is .731 against the board's .510, and H1 reproduces
the drop (.370 against .811). What caps the board is how hidden truths differ from dev truths: present truths rank
worse (RR_p .56-.62 against .78-.89). A prior that knows what a held-but-obscure truth looks like, rather than what
a famous one looks like, reprices all of it.

Split from the 2026-11-23 record's three-assumption list: `narrow-dev-windows` and `unseen-acquisition-chemistry`
are the other two.

## First test

Board probe `rows_lowlit_np` (D1, [plan](../experiments/2026-11-23_ideate_selection-and-ionisation-falsifiers.md),
[build](../experiments/2026-11-24_kaggle_d1-rows-lowlit-np-board-probe.md)). It keeps the answers whose row is in
PubChem at literature <= 10 and is a COCONUT or LOTUS member, so its score is the hidden credit on obscure NP truths.

- Famous world (hidden NP like np-ex): .02 [.005, .035]. Then the deficit is not obscurity: refit popularity x
  membership on np-ex at the board mix.
- Obscure world: >= .07. Then popularity is mispriced: build an obscure-NP transfer panel (pub NP members at
  literature <= 10, C2, vendor plates excluded) and refit the ranker with popularity monotone-capped. A second
  probe, `rows_lowlit_np & np_vendor`, decides `physical-sample-prior`.

## Attempts

### 2026-11-24: D1 probe built, board read pending

Build and gates recorded; the probe keeps 35 of 1000 answers in 14 of 40 local queries. No board score has been
recorded.

Failure locus: pending

### 2026-11-28: prior direction on exact v7-fix losses

The winner leads PubChem synonyms on 174/360 W1 losses versus 117 for
the truth, but reverses direction on H1 (24 versus 54). Only 39 W1
losses combine a synonym advantage for the winner with both existing
readers favoring the truth. Their class-weighted RR oracle is +.0140.
These counts constrain a static override that uses the same features.
[Record](../experiments/2026-11-28_ideate-order_shelf-audit.md)

Failure locus: inputs

### 2026-11-28: conditional-minus-formula-prior placement check

An exact native-vs-issued winner comparison subtracts the writer's
formula-only prior before allowing reversion to the native winner.
It gains +.00921 [−.01186,+.03368] on H1 and loses −.00533
[−.01202,+.00100] on NP500. The frozen prior subtraction fails
the transfer gate. [Record](../experiments/2026-11-28_ideate-order_writer-conditional-restoration.md)

Failure locus: inputs
