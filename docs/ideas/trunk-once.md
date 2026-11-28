---
idea: trunk-once
title: Trunk once
status: open
since: 2026-11-09
pitch: the spectrum trunk does not depend on candidates: encode each query once for all candidates and recycles, cache it while frozen
topics: speed
---

# Trunk once

## Claim

**Trunk once.** The spectrum trunk's output per query does not depend on the candidates. Cache it while
it is frozen (most of a run), train it only in a last phase; at inference encode each query once for all
500 candidates and all recycles.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts
