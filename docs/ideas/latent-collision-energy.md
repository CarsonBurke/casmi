---
idea: latent-collision-energy
title: Collision energy as a per-scan latent
status: building
since: 2026-11-27
pitch: a forward model at the wrong collision energy throws away most of the near-isomer signal; infer each scan's energy instead of defaulting it
topics: forward-model, instrument-shift
---

# Collision energy as a per-scan latent

## Claim

Matching collision energy is what makes spectra separate near-isomers. Across measured same-formula pairs at
Tanimoto .45-.70, separability by square-root cosine is AUC .74 with energies mixed and .91 when the pairs are
CE-matched (|dCE| <= 5 eV); same-compound replicates go from median similarity .77 to .98. Hidden, H1 and H2 scans
often carry no energy, and ramped scans (24.6% of the competition's test file) were collapsed to one scalar. So
every scan's energy (or effective energy, ramp included) is a latent: score log p(S | G) marginalised over a CE grid
per scan, or estimate the scan's energy once from the shortlist's posterior and score every candidate at it. A scan
has one true energy shared by all candidates, and multi-scan bags have one latent per scan, never one per bag. In a
shared-lattice model the energy only changes the structure-conditioned logits, so the marginalisation is cheap.

See also `ce-lability`: the breakdown curve across energies is the evidence a latent energy makes readable.

## First test

- Per-candidate maximisation over the grid is not this idea: it gives wrong candidates a free fitting knob.

## Attempts

### 2026-11-27: zero-training grid on frozen Forward-v4.0 (lead, b24fce2b)

Grid [10, 20, 30, 40, 55, 75] eV, per-candidate logsumexp and per-scan query-shared posterior, on H1-K128 (0% CE)
and NP500-K128 (64% missing). Running. A null here is weak evidence: the frozen model's CE conditioning was trained
mostly on NaN energies.

Failure locus: pending
