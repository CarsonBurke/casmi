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

### 2026-12-11: Separate the source price, inherited ranking, richer measurements and training criterion

[37994](../experiments/2026-12-11_discovery_rank-objective-grade.md) full .786137 vs .786987, simultaneous interval on the difference [−.008747,+.007047]. Removing inherited order loses .19204 among members, while gaining .10687 on masked queries. A direct reward surrogate covers all 31 writer-only answers in the top 25 but harms jointly proposed natural products.

Failure locus: training-signal. Strong transfer effects remain. The learned gate has far fewer exclusive positive examples than catalogue examples and cannot identify reliability from consensus alone. The largest loss is still deciding among competitors of the same formula.

### 2026-12-11: Nonlinear rival interactions on a fixed observation set

[38022](../experiments/2026-12-11_discovery_rank-interaction-grade.md) measured .783186 vs .786987. C2 firsts +2/−12 and masked +6/−1. A single retrieval by E product yielded five rank changes, zero first-place changes. [38018](../experiments/2026-12-11_discovery_rank-interaction-oracle.md) measured a .835579 maximum even when using the answers to choose among 14 earlier readers.

Failure locus: inputs. All contests see already-compressed scalar measurements and share exposed upstream scores. The one extra product cannot directly move a leader of either factor since its regret is zero. New measurements, supervision on real alternative structures and a global likelihood are still open.
