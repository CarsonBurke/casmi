---
idea: attachment-shift
title: Locate attachments by competing mass shifts on the same core
status: open
since: 2026-12-11
pitch: Infer attachment positions from the pattern of internal fragments that keep a substituent or lose it when the core breaks.
topics: generation, forward-model, neural-ranker
---

# Locate attachments by competing mass shifts on the same core

## Claim

A single attached piece induces a field of predictable mass shifts across every internal cut of the remaining graph. Every proposed position must agree about which observed products retain the attachment, which remain unchanged and which changes in ion abundance follow from a changed local environment. Factor assembly through the neutral hydrogen-capped core. Compute internal breaks once, apply the shift to all positions on the retained side simultaneously, and marginalize every ambiguity in assigning peaks to cuts. Train conditional odds over competing positions under the same two pieces. Conditional localization can distinguish sites whose one-cut formula sets are equal and can supply evidence for larger assemblies while preserving confidence in reliable existing choices.

## Attempts

### 2026-12-11: Fixed-part conditional site localization

The [fit-only localization experiment](../experiments/2026-12-11_discovery_attachment-rank.md) compared all same-element and same-aromaticity alternatives under a measured pair of pieces. Across 6,981 internal held choices the mass-shift learner gained .05672 RR [.05000,.06385] over its structure-only counterpart. The gain survived exclusion of GNPS training owners on the GNPS stratum. It concentrated on differing one-cut supports. For 732 choices with identical one-cut formula sets, full versus chemistry was −.00013 [−.01151,.01131]. The pooled two-cut union recovered little additional ordering. Piece discovery and scoring unrelated positions were outside the comparison.

Failure locus: inputs. Treating each ion as the union of all compatible cuts omits which cutting paths are physically favored for the particular geometry and collision conditions. Equal one-cut supports remain unresolved by this implementation.
