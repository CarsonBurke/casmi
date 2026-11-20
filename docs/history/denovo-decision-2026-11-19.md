# De novo reach and admission, 2026-11-19

The archived series-held-out writer misses 564/688 keys with the formula supplied, including
157/171 NP-like keys. The serving writer reaches 310/353 artificially pool-absent Enveda-180
C3 keys with W1's inferred formula, yet its relative credit among hits is .443 RR@25. Those
measurements support different investments. Increase probability on new graph identities
for series-held-out chemistry. Improve competition between writes and catalogue keys where
the writer already reaches the truth. Public C3 needs both. NP-ex has one W1-pool-absent
example. Use the NP-like clean-z read and separately report NP-ex deletion controls with
same-formula rivals left intact. A deletion control cannot estimate real catalogue-absence
rates or natural NP writer reach. [D0](../../ABLATIONS.md#d0--natural-writer-reach-and-protected-admission-on-510-2026-11-19-completed-cpu)

## What the spectrum can supervise

At a known precursor formula, the experiment supplies weighted ion observations under specific
adducts and collision conditions. Shared and shifted ions can identify compositions of
connected substructures and relationships among them. Their occurrence, relative intensity
and recurrence across acquisitions depend on competing fragmentation routes. The observed
correspondence supports some distinctions between distant isomers. It may leave attachments
and stereochemistry ambiguous. Measured pair assignments by the writer score .97 below
Tanimoto .5 and .77 at or above .7 on clean pairs. K1's writer likelihood ratio has .668 RR on a forced-truth
formula bucket. K1's result falls to .055 among writer-selected rivals under forced insertion
(ABLATIONS, Line 2). That contrast matters more for training the writer than the full-bucket
headline. The rival's selection favours the writer's own errors. Train against such errors
and test matched wrong spectra to find out whether the model actually uses query information.
[Measured assignments](rethink-2026-11-20.md) · [One-model evidence](../one.md)

Exact peak support selects the true local chemical alternative by itself on .041 of Line 2c
contests, even when the rest of the molecule is given. Requiring a peak for every bond decision
would give many missed targets zero support. Use spectral evidence jointly across decisions
and keep uncertainty over unresolved continuations. Failed exact joins, GEMS moves and the
first graph writer constrain those implementations. A sampler with a truncated edit neighbourhood
inherits that neighbourhood's reach bound.

## Highest-priority route on natural series absence

First measure where the current writer assigns mass under its actual decoder law. Formula
masking can remove probability assigned to impossible continuations. Graph support is a sum
across disjoint trajectories to the same accepted identity. An unmasked score for one
serialization measures neither. D1 reconstructs the mask law in teacher-forced batches
and computes a lower bound on the identity mass from nine cached spellings. It compares
simple, non-training changes to the law. Its 50%-reach draw counts are upper
bounds for the full identity under the same law. A positive proxy would need a fresh natural-list test at equal decoded-token cost and equal
verifier calls. D1 measured .1053 known-path reach for the canonical path and .1082 across
nine paths. The actual formula mask changed median canonical NLL by .0012 nats. None of
the four sampling changes passed the follow-up gate. This makes a new objective more
promising than the tested decoding adjustments. The cached-path result alone gives no
estimate of the gain from a new objective. [D1](../../data/tmp/denovo_20261119/decoder_law.json)

The representation bet is to train on the **mass of a graph under the actual proposal law**,
with spectrum-specific correction learned against competitors that the writer would emit.
This uses the writer as both an evidence reader and a generator, compatible with the shared
trunk and its cached graph and spectrum views. It differs from changing the mixture of
series-adjacent simulations or choosing local atom tokens with exact fragment support.

1. For one correct identity, reuse distinct cached traversals and sum their formula-masked
   sequence probabilities before taking the negative log. Distinct trajectories remain live
   alternatives until they reach the same metric identity. Use the same spellings for a graph
   under its measured and formula-only views. Compare against an equal-token ordinary CE
   control that draws from those same traversals. The lower bound trains the model to put
   probability on a real output, while random-spelling CE also rewards spreading mass according
   to a traversal distribution chosen by the preprocessing algorithm.
2. Train a separate evidence read of a partial or complete graph in the same trunk. Group
   out-of-fold writer proposals by metric key and keep their procurement blind. On measured
   same-formula pairs, compare the sum for both correct spectrum-to-graph assignments with
   the crossed assignments. This cancels additive candidate and query offsets. For naturally
   emitted negatives without a measured counterpart, use listwise supervision and a matched
   wrong-bag control with identical structures. A positive difference between correct and
   matched wrong bags is a test of query-conditioned evidence, even when a score separates
   measured structures from generated ones on both bags.
3. Give the generator the learnt evidence while it chooses what to retain from memory and
   what to build from the formula. Always keep an empty-start path. Prioritize atom groups,
   connected motifs and incompatible fragment routes as auxiliary prediction targets where
   they improve exact graph likelihood. Avoid requiring a literal donor, a fragment match,
   or a particular serialization. Test the graph-mass objective independently before adding
   partial-graph memory. If it gives no new keys, test whether whole-trajectory evidence from
   paired spectra predicts choices that per-token likelihood misses. A local edit model trained
   by the parallel editor effort is a complementary proposal control.

Hold out identities, close series, acquisitions and negative-generation models together.
Stratify by blind analogue proximity and by NP-likeness. Compare natural reach, conditional
judgement and all-query RR separately. Match the number of valid distinct candidates and the
verifier cost as well as raw decoder work. Score every competing proposal with the same
independent verifier, and include empty lists. The decisive read is additional exact keys
against a same-checkpoint decode restart and then additional RR with all new decoys present.
A forced positive helps diagnose the verifier. It earns zero recall or deployment credit.

## Admission

Keep the release as the comparator. Insertion requires two probabilities on a common scale:
the new key's probability of being true and that of each displaced incumbent key. The
generating score alone cannot substitute for the comparison, because the selection
distribution differs between origins. Train and evaluate on natural mixed-origin contests
against the strongest incumbent entries, with source/formula-held-out calibration and the
ranking team's placebo-spectrum checks. Report incumbent RR lost separately from novel
credit gained. The old lists are effectively full. Even perfect selection from the current
emissions earns at most +.00137 native-judge RR if all first 24 positions remain fixed. A larger
gain requires credible evidence to move a key higher, and incurs displacement risk on full lists.

Use a gain/loss surface over populations. For absence share h, mean novel credit gained g on
the absent cell, and mean incumbent credit lost d on the present cell, the two-term break-even
condition is h > d / (g + d) when the remaining changes are zero. This is decision sensitivity.
The public anchors admit absence from .002 to .451 under one bounded reweighting exercise.
The .32 loss-budget point estimate is unsuitable as a fixed training mixture or for translating
a local score delta to the hidden leaderboard. [Support bounds](../../data/tmp/toys_20261119/astra/challenge_mix/RESULT.md)
