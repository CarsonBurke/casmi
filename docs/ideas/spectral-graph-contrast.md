---
idea: spectral-graph-contrast
title: Learn which graph relations explain changes between measured spectra
status: open
since: 2026-12-11
pitch: Train one reversible graph and spectrum model on local differences between real isomers, with ambiguous fragment assignments retained through relational updates.
topics: architecture, forward-model, generation
---

# Learn which graph relations explain changes between measured spectra

## Claim

The same structural change should predict the change in measured ion behavior and be recoverable from that change. Remove the distinguishing bonds of related isomers to form one shared partial graph. Predict its alternative completions from each spectrum and the signed change in ion occurrence and intensity from the alternative graphs under matched acquisition. Share the state linking atom pairs, fragment alternatives and peaks. Train on real rival graphs and the model’s own incorrect completions. Preserve multiple explanations through relational updates and marginalize equivalent completions into one metric key. This unifies judging a proposed structure and inventing a better one.

## Attempts
