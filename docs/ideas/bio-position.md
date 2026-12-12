---
idea: bio-position
title: Ask which exact scaffold positions have been independently decorated
status: open
since: 2026-12-12
pitch: Infer natural tailoring pathways from other decorations of the same atom in the identical scaffold and learn a site-specific prior under alternative formula exclusions.
topics: np-chemistry, catalogue-prior, dev-panels
---

# Ask which exact scaffold positions have been independently decorated

## Claim

Natural product structures record experiments in enzymatic site selectivity. If the same oxygen is independently glycosylated, acylated and methylated in unrelated compounds that otherwise preserve the entire scaffold, the site may be a reproducible target for modification. Remove one substituent from a pair of positional rivals and require the identical bare structure and identical branch. Condition on the bare scaffold and hide every example from the contested formula, then infer which atom receives that branch from attached groups in other formulae. Infer a distribution over families of tailoring transformations, using complete decoration patterns rather than densities local to an atom. Learn an enzyme preference shared between homologous locations on other scaffolds, and infer the active family using the actual sample's measured congeners. A latent acquisition model should isolate which motifs predict a real measurement even after accounting for overstudied articles, taxa and suppliers.

## Attempts

### 2026-12-12: Distinct decorating groups per marked core

[41604–06](../experiments/2026-12-12_discovery_bio-position.md) excluding all witnesses at the tested formula gave .648/.583/.501 direction W1/H1/NP500. The exact public branch exchange could recover only .00766/.00519/.02291 RR with perfect decisions. The odds adjustment rescued none and spoiled 1/0/2 correct heads.

Failure locus: inputs. The count of other groups attached to a site conflates distinct reactions and exposure to curation. Conditioning on the exact scaffold and branch restricted decisions to 9/1/17 incumbent errors. Homologous atom alignments and a measurement-dependent pathway assignment remain untested.
