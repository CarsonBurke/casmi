---
idea: atom-ion-foundation
title: Recover molecular identity by explaining scans from local atom environments
status: building
since: 2026-12-12
pitch: Train one representation of physical atom sites and measured ions through molecular, spectral, and joint completion tasks before conditioning on actual search rivals.
topics: architecture, inverse, forward-model
---

# Recover molecular identity by explaining scans from local atom environments

## Claim

Treat each measured ion as a partial observation of the molecule. Learn a distribution over the atom environments that could have produced it. Conversely learn which parts of a graph would be observable through each acquisition. A shared molecule encoder should recover unobserved structure from the rest of the drawing even when no measured spectra exist. A spectrum encoder should infer ion families across related scans even when no structure is reported. Joint training identifies the correspondence between them. The score of an isomer comes from whether its actual atom environments can jointly explain the entire observation, including the peaks that distinguish it from its closest competitors. The same correspondence guides which part of a proposed structure to replace when every retrieved structure fails.

## Attempts

### 2026-12-12: Train on the diagrams and ion measurements behind the catalogue comparison

[Atom and ion training](../experiments/2026-12-12_discovery_atom-ion.md) starts from the measured FIT queries with their hard alternatives.

Failure locus: pending.

### 2026-12-12: Separate physical input and comparison authorities

[41192 and 41222](../experiments/2026-12-12_discovery_atom-menu.md) verified the four menu axes, donor routing and internal family split, with measured spectra shared between the two historical menus. Grade raw logits independently before considering score additions that preserve formula and source evidence.

Failure locus: pending. The historical archive includes decision-layer exposure. The internal split only protects against direct reader fitting on held families.

### 2026-12-12: Local scoring and exposure to real competitors

[41285](../experiments/2026-12-12_discovery_atom-menu.md) measured +.01372 and +.00572 standalone joint over global ion on two exposed catalogue releases. Both simultaneous intervals span zero. Retained log loss increased across all three menus. Restricting W1 competition to members on 571 reached member answers raised joint RR .03858→.28313, still below the matched archive .86855.

Failure locus: inputs and objective remain confounded. The reader learned from real indexed negatives. The generated competitors on W1 introduce another distribution of graph features. Within-source competition alone does not recover the missing evidence.

### 2026-12-12: Context transfer across menus

[41275/85](../experiments/2026-12-12_discovery_atom-ion.md) local compatibility gained .01372 historical and .00572 prospective over the global score with both intervals crossing zero. It worsened calibration on all three panels.

Failure locus: negatives. The head sees three mandatory price leaders as negatives, so even a well fitted classifier can downweight chemistry characteristic of leading candidates. The size of that effect remains unresolved.

### 2026-12-12: Exchangeable rival selection

[Uniform](../experiments/2026-12-12_discovery_atom-uniform.md) samples a subset with equal inclusion likelihood for every possible answer.

Failure locus: pending.

### 2026-12-12: Conditional pairing across disconnected molecular components

[Masked partners](../experiments/2026-12-12_discovery_masked-partners.md) masks two actual bridges, removes all cross-component paths and forces the model to distinguish two equal-field anchors. Opposite-end retrieval gives a second signal even when a graph lacks a resolvable switch.

Failure locus: pending.

### 2026-12-12: Local terms under exchangeable training

[41290](../experiments/2026-12-12_discovery_atom-uniform.md) restored positive local contributions at inference. Historical .18129→.21261 and prospective .39891→.44566. Both simultaneous intervals clear zero. W1 still .05287, .32176 among members conditional on a member answer.

Failure locus: inputs. W1 contains many generated competitors absent from the FIT menus. The within-member deficit also persists.

### 2026-12-12: Vary which scans are available during learning

[Crop](../experiments/2026-12-12_discovery_atom-crop.md) requires a partial exposure to identify the graph behind the full spectrum.

Failure locus: pending.

### 2026-12-12: Transfer the switch learner

[Partners](../experiments/2026-12-12_discovery_atom-partners.md) initializes the chemistry encoder with a model of which molecular sites pair in real drawings.

Failure locus: pending.

### 2026-12-12: Measured attachment context across decreasing visible asymmetry

[41316/41330](../experiments/2026-12-12_discovery_masked-partners.md) learns held connected re-pairing at .88528 on 26,709 selected catalogue drawings vs .76721 at a detached one-layer probe, .79342 on 3,011 equal-neighbor sites and .74130 on 460 equal through two shells. The selected graph trunk transfers 1,801,796 parameters without its pretext heads.

Failure locus: none for this conditional masking test. Spectral transfer remains unresolved. Assignment counts concentrate in a few compositions and the alternate pairing need not be an independently viable molecule.

### 2026-12-12: Restore positive access on every approved supplemental acquisition

[41331/35](../experiments/2026-12-12_discovery_atom-deployment.md) preserved 8,520,990 initial offers and appended 7,394 missing positive graphs only for training. This raises N-free owners with real opposing choices from 2,040 to 3,068. Every supplemental positive matches the declared neutral formula. The comparison still conditions on a supplied formula, unlike raw retrieval.

Failure locus: pending. Chemical consistency of a label alone cannot verify the measured isomer.

### 2026-12-12: Transferred sites accelerate early learning

[41334/46](../experiments/2026-12-12_discovery_atom-partners.md) internal e12 .58353 vs .51666 from scratch. Selected e16 .62990 vs .65065 and no improvement in historical or prospective raw ranking.

Failure locus: training-signal. The matched supervised loss provides no continuing site-reconstruction pressure, and the initial gain disappears as calibration degrades.

### 2026-12-12: Reinstate the measured partners behind failed searches

[Supply](../experiments/2026-12-12_discovery_atom-supply.md) learns chemical and ion representations even when an earlier search missed the labelled molecule.

Failure locus: pending.

### 2026-12-12: Partial scan presentations

[41348](../experiments/2026-12-12_discovery_atom-crop.md) improves list NLL on all three exposures despite a small loss in internal RR. Historical raw .23954 vs .22536 with all scans. W1 member conditional still only .34309.

Failure locus: inputs. Acquisition masking cannot reproduce the competing generated structures or add missing chemistry.

### 2026-12-12: Exact side inventories at physical attachment sites

[Atom bridge store](../experiments/2026-12-12_discovery_atom-bridge-store.md) associates every uncontracted bridge endpoint with the full uncharged mass of its own molecular component and records both directions. The ion reader can condition a local activation on whether a contiguous side could explain a given product.

Failure locus: pending.

### 2026-12-12: Reader with supplementary chemical coverage

[41356](../experiments/2026-12-12_discovery_atom-supply.md) production diagnostic .33143 history and .57822 prospective. W1 among reached catalogue members .44406 versus .34309 in the smaller training run.

Failure locus: comparison. A changed training distribution, positive access and more gradient steps all distinguish these fits. W1 still has unobserved generated rivals in this training setup.

### 2026-12-12: Transfer to literal archived competitors

[41385–87](../experiments/2026-12-12_discovery_atom-literal.md) standalone joint on listed hits improved by .101 W1, .098 H1 and .092 NP500 from strict to supply. At fixed source and formula positions .25 supply joint changed v13 RR by −.00404, +.00172, −.00369 on the exposed archives.

Failure locus: comparison and decision rule. Additional training changed composition, menus and updates together. Even holding v13 source positions fixed, strict and supply scores provide no consistent gain over v13 at the declared slope. Generated rivals remain difficult to rank independently.

### 2026-12-12: Align bridge products to the actual atom axis

[41382/90/96](../experiments/2026-12-12_discovery_atom-bridge-store.md) read back 55,175,024 FIT and 103,458,614 combined production bridges with independently rounded side masses. A single W1 graph required three topological cycle overrides.

Failure locus: none for geometry. [Endpoint attention](../experiments/2026-12-12_discovery_atom-endpoint.md) tests whether measured products can guide a local score.

### 2026-12-12: Connected two-boundary products at atom sites

[Two-boundary store](../experiments/2026-12-12_discovery_atom-two-store.md) derives retained and lost atom endpoints for arbitrary ion support. A DFS interval per bridge and an ordered prefix per cyclic series edge suffice. Identical class sizes share an expansion layout across candidate graphs.

Failure locus: pending.

### 2026-12-12: Two-cut coordinate checks

[41424/25, 41429, 41435](../experiments/2026-12-12_discovery_atom-two-store.md) address 668,195,924 FIT K2 products in 727 MB beyond the one-cut table. Direct deletion over 135 sampled native graphs verified 63,596 directed products and both retained and lost endpoints.

Failure locus: none. No sampled topology error. The payload exceeded the initial 700 MB projection. Storage and endpoint fidelity leave the value of K2 attention to [the separate reader experiment](../experiments/2026-12-12_discovery_atom-segment.md).

### 2026-12-12: Generated FIT alternatives at the same physical coordinates

[Generated-rival support](../experiments/2026-12-12_discovery_atom-sibling-store.md) appends new rival drawings to the segment reader under the same bridge and cyclic conventions. Preserve each source slot and its native coordinates.

Failure locus: pending.

### 2026-12-12: Sibling extension readback

[41453/55/57](../experiments/2026-12-12_discovery_atom-sibling-store.md) joined every original and generated FIT position exactly, with 825,570 additional slots. All 6,048 sampled directed products agreed with direct deletion.

Failure locus: data. Available edits inherit pooled roster precursor mass coverage despite no direct training-generation reads of those queries. Treat any reader assessment using these proposals as exposed to this support.

### 2026-12-12: Quantify generated rivals before reader training

[41451/59/67](../experiments/2026-12-12_discovery_atom-siblings.md) found 715,239 non-DB products across 48,748 of 61,952 training owners. Every one of the 228,457 anchored positions on the full FIT axis has the same seed and edit as a catalogue offer and a parent-plus-edit mass within 10 ppm of the nominated formula.

Failure locus: training-signal. Only 390 training owners have a retained sibling of their own answer. This mostly tests generated negatives against catalogue positives. Pooled historical route support remains a source of exposure.
