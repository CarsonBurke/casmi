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
