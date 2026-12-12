---
idea: conditional-ranking
title: Learn when the search ranking deserves to override spectral evidence
status: open
since: 2026-12-11
pitch: Treat a nomination as a fallible observation and learn how much it should count from the measured support for its competitors.
topics: neural-ranker, decision-layer-2q, writer
---

# Learn when the search ranking deserves to override spectral evidence

## Claim

A search engine can be extremely informative and extremely misleading on different spectra. Learn its conditional reliability from the entire field of candidates. Let the measured ions, structure predictions, independent proposals and the conflicts between them describe when a source should matter. Let the ranker assign posterior mass to identities, including one outcome for an unseen identity. The choice among identities already in hand should be trainable independently of predicting whether any is correct. A distribution over plausible identities and the change in the paid ordering when new evidence arrives can tell a proposer which questions to resolve next.

## Attempts
