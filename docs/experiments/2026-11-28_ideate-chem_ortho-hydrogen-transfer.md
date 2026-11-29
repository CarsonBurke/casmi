---
date: 2026-11-28
line: ideate-chem
arm: ortho-hydrogen-transfer
status: completed
result: "Cached aldehyde and ketone standards reproduce ortho donor geometry and exact CO/ketene offsets. One W1 physical pair shares the product offset but differs in ortho geometry and lacks negative acquisition. Zero eligible native W1/H1/NP500 comparisons and zero weighted oracle."
topics: forward-model, np-chemistry, eval-protocol
---

## 2026-11-28: ortho-hydrogen-transfer (ideate-chem)

### Predictions before reading carbonyl site evidence

1. A phenolic oxygen next to an aryl formyl group can favor
   direct even-electron CO loss. For meta/para pairs an alternate
   radical channel loses H followed by CO, with weaker direction
   for meta in the standards. At fixed formula and identical
   candidate CO offsets, compare the two exact loss channels.
2. In ortho hydroxyphenyl alkyl ketones, an alpha H
   transfer can eliminate a neutral ketene. Both candidates'
   permissive fragment tables can contain the same mass.
   The important distinction is the actual donor atom and its
   relative position, with a matched non-ortho control.
3. Pair scores can overfit the generic presence of a
   carbonyl. Restrict geometry-only comparisons to pairs that
   share a carbonyl–phenolic family and exact ketene/CO loss
   but differ in ortho adjacency. Use ±.023 Da offset shams
   as an additional accident check.
4. A local validated transfer could guide a graph proposal
   by fixing the adjacency instead of copying a whole known
   scaffold. The one measured mass must be assigned causally
   before ruling out alternative placements.

Read #1 and #2 on the same projected graph pass.
For formyl comparisons, require one phenolic OH in the
carbonyl's aromatic component. Compare m/z p−CO and
p−CO−H using a 1.5 intensity ratio and maximum
at least 5% base. For ketene, map a donor alpha carbon
with at least one attached H, cut aryl–carbonyl and
compare exact RCO−H loss on both candidates. Require
5% base intensity. Restrict to deprotonated high-resolution
scans, summarize across scans by majority direction, and
include the signed false view and matched foreign acquisition.
Compare Forward-v4 and the synonym prior at exact endpoints.
Source the geometry and ratio direction from low-energy
standard fragmentation studies. [Positional carbonyl standards](https://doi.org/10.1002/jms.1252)

Expect ≥1 differing shared-offset native pair across W1/H1/NP500
(P=.35), ≥1 such pair with compatible negative acquisition
(P=.25), and perfect-promotion W1 oracle below +.01 (P=.90).
No margin or authority use if the matched-pair scope is
too small. The falsifier is either a negative directional
contrast or an oracle below +.02 for the tested family.
General remarks about H rearrangements previously lost to
the random-peak control. This assay forces one specified
atom geometry and exact shared candidate masses.

Forecast 3–18 CPU-s, .2–.7 GiB anon, floor ~2 CPU-s
for graph gathers and observed-position projections. Two CPUs,
2 GiB cap, zero fits, GPU and H2.

### Readout

The cached salicylaldehyde, meta and para standards verify
the ortho check at the shared 27.994915 Da CO residue.
The cached ortho hydroxyacetophenone verifies its
42.010565 Da ketene transfer. These check donor geometry
and exact formula, without a spectrum or measured rate
from an external library.

There are 11 qualifying scaffold-containing W1 physical
pairs, two W1 native losses, two H1 native losses, one
NP500 physical pair and one NP500 native loss. Of these
only one W1 physical pair has both the common offset and
different ortho geometry. It has no eligible negative
acquisition. No native loss and no adverse exact V4/prior
pair can support the test. Real, offset-sham and signed
wrong arms have no usable trial. The W1 weighted oracle
is zero. Two low-probability positive coverage calls
missed and the <+.01 bound held, mean Brier .065.
No statement about the chemical fragmentation mechanism
follows from zero compatible measurements. The tested
board route remains below 1% for +.02.

MLQ 29927 used 3.11 scoped CPU-s and .198 GB peak anon.
[Reducer](../../data/tmp/ideate_chem_20261128/ortho.py) ·
[Cached parity and scope](../../data/tmp/ideate_chem_20261128/ortho.log)

Failure locus: data. The named donor geometry does not
occur on a comparable measured same-formula loss pair.
