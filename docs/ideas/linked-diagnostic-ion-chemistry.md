---
idea: linked-diagnostic-ion-chemistry
title: Use linked diagnostic ions to localize natural-product chemistry
status: open
since: 2026-11-28
pitch: infer localization and reusable subgraphs from families of ions that share an admissible chemical pathway; use site and charge constraints during ranking and open generation
topics: forward-model, formula-adduct, c3-absent-truth
---

# Use linked diagnostic ions to localize natural-product chemistry

## Claim

A spectrum encodes which bonds held together, where charge stayed, and which fragments survived further activation. Learn a joint distribution over competing linked fragmentation paths, with atom-mapped cut, transfer and rearrangement events. Condition the likelihood on the ion carrier and the acquisition. Use complementary ions and multienergy trajectories to infer subgraphs and attachment constraints, then search or write any graph satisfying those constraints. This would let the same model separate formula-equivalent structures and recover missing catalogue entries across scaffolds.

## Attempts

### 2026-11-28: no-fit NP diagnostic pairs

Static exact-mass motif votes rescued at most +.00090 W1 class-weighted
RR before harms and pointed to the wrong candidate four times with no
correct votes on the graph-readable NP500 native loss pairs. Sparse
matched Forward-v4/prior intersections and zero formula-matched swaps
leave joint pathway inference open. [Assay](../experiments/2026-11-28_ideate-chem_diagnostic-pairs.md)

Failure locus: implementation

### 2026-11-28: retained-site flavone attack

The standard-verified single-ring rule has three votes on 23
discordant physical NP500 pairs and zero on any incumbent-loss
pair. Joint A/B, sugar-retaining and radical-ratio rules abstain.
At perfect conversion the entire differing W1 native-loss profile
covers only +.00894 weighted RR. The stronger independent
exact-rival control has one eligible owner. [Assay](../experiments/2026-11-28_ideate-chem_retained-site.md)

Failure locus: inputs

### 2026-11-28: steroid ring and carboxylate positional witness

The site map agrees with three bile-acid standards. The fixed
shelf shows two physical NP500 scaffold pairs and one native
NP500 loss with no divergent rule or matching negative
acquisition. The W1 and H1 same-formula pairs have no support
for this specific topology. [Assay](../experiments/2026-11-28_ideate-chem_steroid-regiochemistry.md)

Failure locus: data

### 2026-11-28: ordered glyco/acyl exits with equal final loss

Fixing the final product offset leaves nine eligible W1 native
losses and +.00675 weighted RR at perfect conversion, with no
observed truth votes. One H1 owner supplies a true nested acyl
witness and already leads the evaluated physical Forward-v4
margin. NP500 gives zero truth and two rival votes on six native
losses. [Assay](../experiments/2026-11-28_ideate-chem_glyco-acyl-ladders.md)

Failure locus: inputs

### 2026-11-28: long-chain ester carboxylate plus retained parent

There are no negative-eligible long-chain ester allocation
differences on the native loss pairs. Two NP500 physical pairs
are eligible and give identical abstentions on right and
signed wrong. [Assay](../experiments/2026-11-28_ideate-chem_ester-chain-allocation.md)

Failure locus: data

### 2026-11-28: quinate ester position at fixed acyl composition

The graph position check distinguishes 4-O from 3-O/5-O,
whose connectivity labels can collapse. One physical W1
pair contains a qualifying subgraph but there are zero
observable same-acyl positional contrasts on the three
shelves. [Quinate assay](../experiments/2026-11-28_ideate-chem_quinic-ester-position.md)

Failure locus: data

### 2026-11-28: measured union of the expert interventions

Any already-measured rule votes for truth on three W1 native
loss pairs and two H1 pairs. Their total perfect W1 promotion
benefit is +.00130. No native loss receives two distinct
positive process groups. Frozen Forward-v4 and synonym adverse
pairs have zero expert wins. A wider data-dependent grammar
with observable localization remains open.
[Union comparison](../experiments/2026-11-28_ideate-chem_diagnostic-union.md)

Failure locus: inputs

### 2026-11-28: ortho donor geometry at identical loss mass

Negative CID standards distinguish the even CO and radical
H-plus-CO channels, and the ortho keto rule checks the specific
alpha-H donor. Fixed-shelf geometry differs at the shared offset
for one W1 physical pair with no qualifying negative spectrum.
There is no native-loss eligibility. [Assay](../experiments/2026-11-28_ideate-chem_ortho-hydrogen-transfer.md)

Failure locus: data

### 2026-11-28: O-methyl radical and its retained ring side

One-, two- and retained-methoxy radical rules produce zero
right votes. Two W1 negative eligible native losses offer
+.00084 perfect coverage. The only single radical seen
in the paired W1 physical comparison occurs on the wrong
view. [Methyl-ether assay](../experiments/2026-11-28_ideate-chem_methyl-ether-radicals.md)

Failure locus: data

### 2026-11-28: retained acidic groups (ideate-chem)

A cached connected product with the sulfate or phosphate
ester intact can localize a site on the carbon scaffold.
The elemental W1 oracle is +.01637 across 50 native losses.
Only one W1 and zero H1 or NP500 pairs meet both the graph
contrast and high-resolution deprotonated-scan gates. No
native truth vote fires at the exact masses.
[Site-retaining assay](../experiments/2026-11-28_ideate-chem_acid-retaining-ions.md)

Failure locus: data — sparse suitable acquisitions among
fixed pairs with differing intact-conjugate products.
