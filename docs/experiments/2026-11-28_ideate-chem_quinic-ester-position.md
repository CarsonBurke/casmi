---
date: 2026-11-28
line: ideate-chem
arm: quinic-ester-position
status: completed
result: "Cached chlorogenic and cryptochlorogenic graphs validate the C3/C5 versus C4 classifier and exact m/z 191.056112/173.045547. One W1 physical pair has a quinate scaffold but none is eligible for a same-acyl negative positional contrast. No qualifying native loss, V4 residual, or weighted promotion headroom."
topics: forward-model, np-chemistry, eval-protocol
---

## 2026-11-28: quinic-ester-position (ideate-chem)

### Predictions before reading the product-ion ratios

1. A quinate ester at C4 favors the dehydrated-quinate ion
   over intact quinate in negative CID, while the outer
   hydroxyl esters favor intact quinate. Some standards
   distinguish 3-O and 5-O by their side-ion intensity.
   Their apparent difference can collapse to one connectivity
   key, so test C4 versus C3/C5 only. Apply this first.
2. A same-formula prior can learn which positional isomer
   people report more often. The decisive incremental event
   is an observed directional ratio when Forward-v4 and
   the synonym comparison both favor the rival.
3. A narrow relative-abundance ratio could transfer between
   caffeoyl, feruloyl and coumaroyl quinate only when the
   charge and breakdown conditions match. Compare a
   scaffold-confirming acid anion at 2.5% base against
   the unanchored two-ion ratio. Room for a universal
   classifier rests on a cross-acyl contrast.
4. Counting exact acetate or ester neutral losses would treat
   candidates with the same substituent as equivalent. A
   positional cue could constrain where to attach a known
   acyl motif when the core has been independently localized.
   Existing exact-key rules must preserve both site hypotheses
   in other conditions.

Map quinate connectivity in the cached drawings, then require
both exact same-formula candidates to bear the same single
hydroxycinnamoyl residue at graph-distinct acyl sites. Quinic
acid has an acid-linked tertiary hydroxy ring position, one
opposite secondary OH and two outer OH sites related by
a connectivity reflection. Map C4 by graph distance three,
and C3/C5 by distance two. Verify positions on cached
chlorogenic and cryptochlorogenic drawings before the shelf
read. Leave the C1 variant outside the directional rule.

Use negative high-resolution acquired MS2 only. Compare
exact intact and dehydrated quinate, with ratio ≥1.5 in
either direction and stronger ion at least 5% base peak.
Take the majority direction over admissible scans. Use
the matched wrong bag, signed NP500 swap, and exact V4/prior
intersections. Report zero eligible pairs separately from
ineffective ratios. Count true and wrong scans under the
same carrier and graph-both eligibility.

Predict fewer than four eligible discordant W1 native losses
(P=.80), zero new W1/H1 adverse-V4-plus-prior wins (P=.80),
and a W1 perfect-oracle ceiling below +.01 (P=.90).
A bounded transfer role needs cross-acyl positives and a
>.02 W1 potential before compute can be justified.
[Negative CID positional standards](https://www.sciencedirect.com/science/article/pii/S0003267016307164) ·
[MSn mechanistic comparison](https://doi.org/10.1021/jasms.4c00418)

Forecast 2–18 CPU-s, .20–.60 GiB anon, floor 2 CPU-s for
one projected graph and view read. Two CPUs and 2 GiB cap,
no fits, GPU or H2.

### Outcome

The graph check gives a two-bond C3/C5 position for chlorogenic
acid and three-bond C4 for cryptochlorogenic acid. Both compute
the same caffeate at m/z 179.034982. The exact quinate pair is
191.056112 and 173.045547. Chlorogenic and neochlorogenic
acid have the same connectivity key CWVRJTMFETXNAD, although
their full stereochemical keys differ. The reporting convention
must preserve the connectivity case independently of names.
[Chlorogenic](https://pubchem.ncbi.nlm.nih.gov/compound/1794427) ·
[Neochlorogenic](https://pubchem.ncbi.nlm.nih.gov/compound/5280633) ·
[Cryptochlorogenic](https://pubchem.ncbi.nlm.nih.gov/compound/9798666)

One W1 physical pair has one accepted quinate graph. It has
no directional eligibility and no compatible negative
acquisition. Among the W1/H1/NP500 native loss pairs and
the H1/NP500 physical pairs there is no accepted scaffold.
Across all 2,256 original pair views the stronger same-acyl
C4-versus-C3/C5 ratio has no right/wrong trial and zero
opportunity under the weighted W1 promotion oracle. It
cannot show evidence beyond Forward-v4 or the synonym prior.
Cross-acyl transfer is untested.

All three preflight coverage assertions held. Their Brier
mean is .03, dominated by anticipated data scarcity rather
than predicting spectral direction. The observed coverage
puts this targeted board-gain probability below 1%.
A credible use would require a known local quinate ester
class and a compatible negative scan first. The graph
reflection explains why some published isomer discrimination
would not move the competition metric.

MLQ 29914 used .83 scoped CPU-s and .204 GB peak anon.
No fits, new spectra, GPU or H2. [Reducer](../../data/tmp/ideate_chem_20261128/quinate.py) ·
[Standards and coverage](../../data/tmp/ideate_chem_20261128/quinate.log)

Failure locus: data. No differing matching-position pair has
a qualifying scan on the fixed shelves.
