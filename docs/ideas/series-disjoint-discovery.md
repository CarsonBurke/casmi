---
idea: series-disjoint-discovery
title: Learn to discover unseen chemical series with a shared exclusion policy
status: open
since: 2026-12-11
pitch: Train the generator to recover scaffolds beyond its measured and simulated experience, using one owner policy from the simulator through the final decode.
---

# Learn to discover unseen chemical series with a shared exclusion policy

## Claim

Train a spectrum-conditioned model to write structures whose chemical series it has never seen, while retaining its ability to edit close analogs. Split at the owner and chemical-series level across acquisition, synthetic teacher, spelling prior and retrieval. Learn a posterior over core, attachment sites and substituents from unmasked physical inputs. At inference use analogs as evidence when available and marginalize over the same variables when none survive. Measure distinct recovered keys beyond catalogue search and structural edits on whole missing series as well as on individual missing structures.

## Attempts

### 2026-12-11: Writer V5 lineage and global analog deletion

[Lineage and clean eligibility](../experiments/2026-12-11_discovery_writer-lineage.md). The frozen V5 writer recovered 32 of 45 masked misses. Half the gains are farther than .65 Tanimoto similarity from every supervised, simulation and prior role. All 16 come from e180. Global exclusion by proximity or shared nonempty Murcko leaves the same four analog slots on 14/32 gains. Full series transfer remains unidentified because the checkpoint used a wider teacher and training distribution and some prior scaffolds cannot be resolved. The validated exclusion maps keep over 500k simulated targets for a fresh teacher run. Compare that model against an ordinary refit on an evaluation enriched in unseen natural-product series.

Failure locus: comparison
