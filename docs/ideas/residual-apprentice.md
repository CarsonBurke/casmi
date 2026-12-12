---
idea: residual-apprentice
title: Learn the information left after an independent physical reader
status: open
since: 2026-12-12
pitch: Condition molecular identification on the predictions of strong independent physical readers and learn exactly the remaining evidence.
topics: training-recipe, neural-ranker, inverse
---

# Learn the information left after an independent physical reader

## Claim

A candidate can be easy to distinguish from a random peer yet hard to identify among the leading answers of an expert system. Train a sequence of readers. For each stage, predict every training molecule with preceding readers that did not train on its family. Each subsequent stage observes the current odds among real rivals, whose distribution of mistakes now includes the selection pressure that the final decision will face. Learn a complete conditional update from the raw evidence with particular attention to observations inaccessible to the preceding reader. Every successive stage can request a new intervention on search, read more detailed chemistry, or revisit a dependency the earlier model missed. Joint training can amortize this sequence into a single model with internal provisional hypotheses.

## Attempts

### 2026-12-12: [Frozen teacher](../experiments/2026-12-12_discovery_residual-teacher.md)

41812/13/23 held intact .64441→.81753 recovered .27062→.43627. Removing weak matches .80692/.42109. Training complement .81026/.42263.

Failure locus: comparison. First-pass errors available on all 72,152 training and validation menus. The proposed transfer to an independent committee remains to be tested.

### 2026-12-12: [Atom apprentice](../experiments/2026-12-12_discovery_atom-apprentice.md)

41825/50/51/53 mixed held .77755→.77504 ±.00235 SE. W1 +.00004 H1 +.00270 NP500 +.00121 and prospective +.00263 at .25.

Failure locus: training-signal. A full reader supplies only a small remaining loss gradient on held families. The learner increasingly fits the training errors. Full-dose deployment degrades all five policies.

### 2026-12-12: [Atom tandem](../experiments/2026-12-12_discovery_atom-tandem.md)

41880/90/91/95 residual +.00874 held vs teacher. At .25 prospective +.00520, W1 −.00023 H1 +.00550 NP500 −.00306.

Failure locus: comparison. A small residual is learnable with dense auxiliary supervision here. On real exposed prices the benefit over the stronger expert fails to carry to NP500.
