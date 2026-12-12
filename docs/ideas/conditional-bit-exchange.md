---
idea: conditional-bit-exchange
title: Learn independent evidence for both sides of every distinguishing structure feature
status: open
since: 2026-12-12
pitch: Give each structural distinction a balanced competition among actual spectra and use the learned evidence to judge any complete or partial structure.
topics: inverse, training-recipe, neural-ranker
---

# Learn independent evidence for both sides of every distinguishing structure feature

## Claim

Within a set of molecules that could explain the precursor, ask exactly which spectral evidence establishes each structural difference. Teach the reader to discriminate presence from absence of a substructure under equal odds even when one state is much rarer in the available structures. Give both states real measurements. The same spectrum must separately resolve each diagnostic question. Correct sorting of two complete drawings can hide conflicting or missing evidence about a modification. Separate local decisions expose these conflicts and transfer the evidence to unseen combinations, incomplete structures and competing assemblies.

A difference of the opposing spectra's responses identifies the interaction invariant to a shared preference for one structure. A common shift measures the part that favors the same structural answer on both. Train for a large interaction while making the common preference costly when it prevents individual decisions. Where measurements are ambiguous, the equal-prior posterior is uncertain. Learn both responses inside the deployed scorer so a single spectrum can use this evidence without needing its rival's spectrum at inference.

## Attempts

### 2026-12-12: Measured structure coordinates

[Conditional evidence](../experiments/2026-12-12_discovery_exchange-loss.md) uses measured same-formula differences in the fingerprint channels already read by a single inverse scorer. It reuses the complete paired loss and its rotating catalogue rivals.

Failure locus: pending. Fixed fingerprint collisions, missing measured alternatives, confounding by acquisition conditions and evidence shared between correlated bits remain distinct limitations.
