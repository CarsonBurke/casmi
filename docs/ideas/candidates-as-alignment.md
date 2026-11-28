---
idea: candidates-as-alignment
title: Candidates as an alignment
status: open
since: 2026-11-09
pitch: a query's candidates are an alignment of hypotheses: candidates attend to each other and are scored against the consensus
topics: neural-ranker, architecture
---

# Candidates as an alignment

## Claim

**Candidates as an alignment.** AlphaFold reads co-variation across an MSA. A query's top candidates are
an alignment of hypotheses: let candidates attend to each other (aligned atoms, set attention over the
list) so the judge scores each relative to the others and reads the consensus substructure.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-11-28: Cross-fitted Top3 set ranker

Candidates share evidence through learned attention slots under an exact
metric-key listwise objective. The test uses actual blind formula and
catalogue issuance, paired acquisition evidence, and four independent
producer complements. On H1, replacing the first legacy formula with
the blind Top3 shelf lowered V7 R@128 by .110 [−.180, −.047].

Failure locus: inputs. The tested proposal policy displaced reachable targets
before the set ranker could compare them. This read measures candidate
support and V7 order. The learned attention comparison is pending.
[Matched stack experiment](../experiments/2026-11-28_ranker-union_matched-formula-stack.md).
