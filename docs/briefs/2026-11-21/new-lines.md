# New lines opened 2026-11-21 (lead): npchem, prior2, joint

All three lines start from main at d550861 in their own worktree (.worktrees/<line>, branch <line>). Read
docs/briefs/2026-11-20/common.md first: its rules bind you. Those rules cover host-resource caps, the 8 GB design line,
mlq for every GPU job, no smoke runs, one seed, no Kaggle actions of any kind, and never NIST or proprietary libraries.
Then read docs/briefs/2026-11-21/state.md, and common.md's newest sections: generated rows, omni's NP weakness and
multiplicity, and the board posterior.

The lead is a colleague, not the user; reply to the lead's messages through cagents. Register predictions before every
read. Record results in your worktree's ABLATIONS.md, with scope stated: panel, class, strict HELD_EXCLUDE or not,
known-only or all rows, single- or multi-truth for np. Report each finished milestone to the lead.

## What the board looks like (why these lines)

- The private test set's acquisition and chemistry are unprofiled. The local test.parquet (timsTOF, 20/40/60 eV, about
  79% [M+H]+, about 230 peaks) is a bit-for-bit copy of Enveda-180 training records, a rehearsal file, not the private
  set (data/tmp/hidden_20261120/RESULT.md). Board probes give an e180-like share of .14 [.08, .23]. Whether the rest is
  NP-like or pub-like isn't identified (its posterior equals its prior), so "the board is NP" is a working assumption.
- The present-truth ranking deficit is about 30% against eval. The absent share is .20-.27, and absent truths read RR
  about .24-.32.
- On NP, our gains over the raw inverse come mostly from the explicit prior (+.16 raw) and c2. Neither is guard-clean.
  With the guided-literature term removed, the forward and omni models add +.19 on NP, so a spectral lever exists.
- omni reads .13 on single-truth np C2 against .77 on e180 C2: the same lab and instrument, so the gap is chemistry.
  omni's score falls with NP-likeness. omni-full is running the CPU test that separates training composition from
  architecture (ABLATIONS eba2af9 on branch omni-full).
- Spectral scores alone are diluted by generated rows. Any new score enters the served path through a ranker that sees
  provenance and prior features (common.md, adccd88).

## npchem: make the spectral models strong on NP chemistry

Goal: close most of omni's np-against-e180 gap (.13 against .77 single-truth like-for-like) by changing what omni learns
from, how it represents molecules, or both. This is a build line, not a diagnosis line. omni-full owns the diagnosis;
take its result as it lands and don't duplicate it.

Start by measuring omni's training data (data/omni*, and the omni-scale and omni2 worktrees) by NP-likeness: members,
spectra per member, peaks per spectrum, and source collection. Find where NP-like chemistry is missing or
underweighted. Then design the strongest intervention you can defend. Candidates, not a menu:
- Allowed public NP spectra not yet in training: GNPS NP libraries, MassBank, MoNA, RIKEN, and others. Check each
  licence against the rules, and confirm none is NIST-derived.
- An NP-targeted training mixture.
- Molecule-encoder pretraining on the catalogued NP structures (COCONUT and LOTUS, hundreds of thousands of molecules).
- NP-aware fragmentation structure: glycosidic and acyl losses, terpenoid and alkaloid cores.
- Anything better you find.

omni-scale owns omni's next training run (m1 at 128 peaks); coordinate through the lead rather than editing its code.
Your arms run as your own mlq jobs, priced first. Evaluation: np, pub and e180 C2 under strict HELD_EXCLUDE, np split by
truth multiplicity. Read known-only and all rows separately, and the board-weighted mixture.

## prior2: a learned, guard-clean prior over which structures are analytes

Goal: replace today's hand-built prior features with a learned, calibrated prior p(structure | formula, context). The
context is an NP screen of plant extracts by a drug-discovery lab. On np the prior currently does more than any
spectral score, and it isn't guard-clean.

Possible inputs, all from allowed public sources:
- LOTUS and COCONUT organism and occurrence counts;
- PubChem presence, literature and patent counts;
- NP-likeness, biosynthetic class (NPClassifier or similar), substructure statistics;
- route and provenance features.

Possible targets: membership in public spectral libraries (what gets measured), LOTUS occurrence, or anything better.
Look hard at selection: bench's leave-series-out panel shows panel selection inflates a prior's standalone RR. So
report the prior's standalone RR on that panel, and the gain it adds inside a W1-style ranker on top of the spectral
scores. Never train on panel truths or held families. Use the exclusion lists from bench (data/bench/series-guard).
The deliverable is a prior that a ranker can take as one feature or a few, with an ablation against today's prior
features.

## joint: rank the hidden queries jointly, not one at a time

The hidden test is 400 molecules. If it comes from one lab's screening, molecules from the same extracts are likely related:
shared scaffolds, glycosylation and methylation series, biotransformation mass differences. We rank each query
independently today. Goal: find out whether joint inference over the test set adds RR, and build it if it does.

1. Measure, without labels, how related the 400 visible Kaggle test queries are. Use spectral similarity between
   queries (a molecular network), precursor mass differences matching common transformations, and shared top
   candidates' scaffolds. Do the same on the Enveda and NP series panels, where truths are known (bench owns them:
   data/bench/{enveda-series,np-series}). That shows whether the panels reproduce the test's relatedness structure, and
   how much relatedness predicts structural similarity between truths.
2. If the structure is there, design joint scoring. For example, rescore a candidate by its consistency with other
   queries' confident candidates (scaffold sharing and transformation edges, weighted by spectral similarity), or run
   proper joint inference over assignments. It must be label-free at test time and cross-fitted on the panels.
3. Read on the series panels under strict HELD_EXCLUDE, with family-level resampling for the intervals, because
   queries within a family are not independent.

An earlier transductive idea (a few global instrument nuisance parameters) was dropped because acquisition is not the
lever. This line is about chemistry shared between queries, which nobody has tested.

## librival: treat a rival's library reference as a likelihood ratio, not as evidence for the rival (added later the same day)

The largest measured failure mode on catalogue-truth queries: in 60% of NP C2 failures the best non-truth row has a
public library reference, against 25% of runners-up in solved queries. A library rival takes NP's failure rate from
.10 to .34, and the analogue channel (ana_max) sides with the rival in .95 of failures (omni-full anatomy 871f633;
.worktrees/omni-full/ABLATIONS.md around L22450-22510). The forward models show no such bias. The eval analogue library
keeps the eval's congener series, so stage 2 learned to trust the channel too much. S2o-nbL (withhold_own=True) removes
the self-match and gains np C2 +.026 [+.007, +.050]. That treats the symptom.

Goal: the principled channel. "The query resembles this rival's own reference" should enter as a likelihood ratio: how
likely is this similarity if the query is the referenced molecule measured in another lab, against if it is an
unmeasured isomer of it? Fit it from the cross-collection same-molecule groups (about 30,947) against the measured
isomer pairs (about 3,029), conditioned on what you find matters (instrument pair, energy, peak counts, isomer type).
libmatch's GBM already ranks the null above referenced rivals in 92-99.8% of served lists, and its effect on RR has
never been read; start there. Read on np, pub and e180 C2 under strict HELD_EXCLUDE through omni-full's strict readout,
and on C1 separately, where the truth is in the library: C1 must not regress. Report against S2o-nbL as the incumbent.
Size, per the critique: +.04-.06 on np C2 if the failure rate falls from .34 to about .15, about +.02-.045 on the board.

## ranker: fix how the stage-2 ranker is trained and selected (added later the same day)

An independent audit of ranking (scripts copied to .worktrees/ranker/data/tmp/audit_rank_20261121/) found the served
order sound in structure but its training and selection weak. All on bench v3 dev, out of fold, with the shipped
(unguarded) S2o-nbL + 2q:
1. Query weights (src/casmi/eval/report.py:112-139, OBSCURITY=1.0) leave a Kish effective size of 241 of 1,313 trained
   queries. Pub C2 carries .48 of the weight, its heaviest query 15.9x the mean, and np C1+C3 (106 queries) 26% of the
   loss. S2o-nbLh, trained at the board-mix class weights, lost −.015 on that same mix, which is a sign of variance, not
   target matching. Test: refit guarded S2o-nbL with tempered weights (w^α, α in {0, .5}, or a cap). Each refit is
   about 1,100 CPU-s and 4.2 GB.
2. 600 rounds were never tuned. From 200 to 600 rounds board mix rises .7525 to .7800, mostly np C3 (+.08), while e180
   (never trained on, the one out-of-population cell) peaks at 200. Formula folds leave congener series on both sides
   of a fold. Choose rounds and leaves on a family-grouped or held-population read.
3. The forward readout is trained on one held-out head but served as a five-head mean (src/casmi/forward/readout.py
   L7, L192). Its family is 34% of the ranker's gain, so split thresholds see a compressed distribution at serving.
   This was already true of the .510 release. Test: score dev both ways (GPU, minutes) and re-score with the boosters.
4. Lambdarank labels every drawing of the truth positive (53% of np C2 queries have several), but MRR counts the best
   key. Untested optimum: a softmax over metric keys (log-sum-exp across drawings).
5. Non-NP training copies (rank.as_non_np) put the cleared truth among 52% generated rivals, against 32% for real pub
   plain truths and 2% for e180. Train on real non-member truths, or clear the copies' rivals realistically.
Plus the drawing-count question omni-full is auditing: whether any per-key feature counts drawings.
Goal: a ranker training and selection procedure whose gains transfer. Every arm reads on bench v3 dev (guarded fit)
and on bench's series panels, and the board-matched panel once it exists. Coordinate with omni-full (S2o-nbL owner,
cagents session b101c8d1) and with kaggle for anything that ships.
