---
idea: joint-token-cross-encoder
title: One joint token set: candidate atoms and query peaks
status: open
since: 2026-11-11
pitch: candidate atoms and query peaks as one token set with a fragment-match pair channel: a pairformer cross-encoder for the top rows
topics: architecture, neural-ranker
---

# One joint token set: candidate atoms and query peaks

## Claim

From the AlphaFold 3 mapping (2026-11-11, lead).

One joint token set ("complex"): candidate atoms + query peaks as tokens, atom-peak pair channel seeded
by "atom is inside an enumerated fragment whose formula matches peak u" (like AF3's token_bonds channel),
Pairformer over the union for the top rows. A cross-encoder with a structured pair prior instead of a
factorised dot product. Expensive, so top rows only (the judge's place), but potentially the strongest
reader of near-isomer differences (98 % of the near-pair deficit is relative intensity of shared peaks).

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-11-11: first-principles review (architect-wild, read-only; an argument, not a measurement)

Verdict: late, small residual (judge J/JD .174 alone, +.009 beyond forward+inverse).

Failure locus: review

### 2026-11-28: SpecReader B, a fragment-free deep cross-encoder (measured; [record](../experiments/2026-11-28_specworld_specreader-cross.md))

This is one joint sequence `[CLS | 64 peak tokens | atoms + bonds]`.
- Peak tokens carry every exact subformula annotation and its neutral loss, across up to four CE
  acquisitions.
- Molecule tokens carry a graph-distance attention bias.
- The model has 12 joint layers of full attention, 13.3M parameters, and no fragment enumeration.

It was pretrained on truth-conditioned masked ions with isomer decoys, then trained listwise on ranker-union's
sealed shared roster, without priors, at K 12. There were three reads.
- Read 1 (3 epochs) is void: precursor and ion masses were rounded under bf16 autocast (fixed in 87081561).
- Read 2 repeated it with exact masses and was cancelled after 2 epochs: W1-disjoint f .195 then .244, against
  Forward-v4 .457.
- Read 3 trained on pools re-mined near-first from each formula's whole union, with online hardest-k mining
  (24 screened, 11 trained, no offsets), for 2 epochs.

Verdict: negative.
- Read 3 gives W1-disjoint f .221, −.237 [−.259, −.214] against Forward-v4, and fell to .210 by epoch 2.
  NP500 and H1 are 17–26 points under Forward.
- Held SwapGuard fails (perm .125, rho .41).
- Paired against read 2 on one deterministic 200-bag sample, read 3 is worse everywhere: W1 slate .271 vs .332
  (Forward .584), validation nearest-63 .378 vs .441.

Diagnosis before read 3, a CPU 2x2 on read 2: the gap is in the rivals, not the queries.
- W1 queries on a training-style roster score .785, against .824 for validation queries.
- Validation queries against their 63 truth-nearest same-formula rivals fall to .392, near W1's .323.
- W1 slates sit at WL Jaccard .39 to the truth. Training pools sit at .16, and the pack's whole formula union
  reaches only .22.
- The old miner explored a pool uniformly, about 33 of 190 entries per owner in 3 epochs.

Failure locus: negatives. Giving the reader the near-isomer negatives the diagnosis called for made it
worse, not better. Training top-1 against the mined set rose .31 → .86 while validation on near pools fell
.356 → .320, so hard near isomers were fitted, not learned from. The hard-negative softmax (no sampling
offsets) changed in the same read, so negatives and objective are confounded.

Against Writer V5 near-isomers the reader stays near chance (.52 right vs .42 wrong spectrum) in every read.
Fragment-free attention at this scale and budget did not learn the evidence that orders near isomers. The
untested remedies are Forward-v4 or fragment matches as an input channel (arm A, and the Stage-2 feature
route), or much longer training with offset-corrected near-first mining.
