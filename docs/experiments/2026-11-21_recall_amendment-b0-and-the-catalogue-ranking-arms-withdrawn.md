---
date: 2026-11-21
line: recall
arm: amendment-b0-and-the-catalogue-ranking-arms-withdrawn
status: legacy
result: withdrawn: B0 and catalogue-ranking arms, since guard-clean A0@1k already reads enveda .997, np .954 (above predictions) so catalogue ranking is cost-only; 72 np truths off the mass window are 10-20 ppm precursors
topics: retrieval-recall, library-matching
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 27801 at b2b89c7b
---
### Amendment 2026-11-21: B0 and the catalogue-ranking arms withdrawn (nothing run on GPU)

- Evidence (bench, not this line): guard-clean catalogue recall, dev queries, sampled off-formula rows with
  simultaneous 95% intervals (`data/tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse/catalogue-recall-dev`).
  A0 (`inv_mean`) @1k: enveda .997 (1,550 queries), np .954 (1,488; 1,439 in mass, about .986 given mass); joint @500:
  .996 / .948. Both exceed B0's registered predictions (enveda .95-.99, np .85-.93): the exposed eval pool overstated
  the catalogue-truth loss, and the kill rule (A0@3k >= .99 in every band: catalogue ranking is cost-only) fires
  on this evidence. C0 / R1 / R1d, sized for +.02 at np A0@1k, are withdrawn.
- NP mass misses (CPU, roster v2, all 2,000 np-series bags): 72 truths outside the +-10 ppm window, all measured
  precursors 10-20 ppm off (riken 25, gnps 27, mona 14, massbank 6; none perturbed); enveda-series 0 / 2,000. In-window
  np |error|: median 1.15 ppm, p99 8.7. Interpretation: the panel's libraries' instruments, not the test's; not a
  recall lever on the test instrument.
- Open for the line: generated truths (reach vs ranking, via a guarded simulated-absence read once roster v2's edits
  stage lands), and Q3 (compression of a universe A0 scan; B0 re-scoped as its input, only if a two-tower universe
  scan is on the ship path).

