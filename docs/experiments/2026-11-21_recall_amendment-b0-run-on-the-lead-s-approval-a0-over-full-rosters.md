---
date: 2026-11-21
line: recall
arm: amendment-b0-run-on-the-lead-s-approval-a0-over-full-rosters
status: legacy
result: A0 over full rosters: served @1k enveda .9965, np .951 (@3k .961, roster cap .964); trails joint scorer by .003-.006; np familiarity<.4 @1k .910 [.882,.935]; catalogue ranking stays cost-only
topics: retrieval-recall, formula-adduct
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 27817 at b2b89c7b
---
### Amendment 2026-11-21 (2): B0 run on the lead's approval; A0 over full rosters next to bench's joint read

The lead approved B0 as registered (one slice, priority 2, 15 min) after the withdrawal above, as the before cost of
a make-fast change and as the exact full-roster A0 read. Job 22495, 615 s in the lease (predicted 5-10 min).

- Regime: **strict, HELD_EXCLUDE, series-guard v2 (whole-source v2)**; checkpoint sha256 f844f216 (bench's scored
  checkpoint, the same file). Artefacts `data/tmp/recall_20261121/b0/` (`read.json`, `read_per_bag.parquet`,
  `vs_bench.json`; `scripts/recall/b0_vs_bench.py`). Read: CPU, 1,528 CPU-s, 3.0 GB anon peak; 0 truth-row
  disagreements; every bag read.
- All 2,000 bags a panel, mean over spectra (max agrees within .005 everywhere):

| | served @25 | @500 | @1k | @3k | model @1k | model @3k | truth in roster |
|---|---|---|---|---|---|---|---|
| enveda | .967 | .994 | .9965 | .9985 | .9965 | .9985 | 1.000 |
| np | .709 | .938 | .951 | .961 | .986 | .9965 | .964 |
| np, familiarity < .4 (321) | | | .910 [.882, .935] | .938 | .960 | .988 [.978, .997] | .950 |

- Against predictions: enveda .95-.99 and np .85-.93 at served @1k, both exceeded (.9965, .951); far band .08-.20
  below near, observed .049 (np, @1k); library-only outrankers at their rival share, observed share .014 vs .007
  (enveda, 7 lost bags) and .003 vs .003 (np), too few to read.
- Same bags as bench (dev: 1,550 enveda, 1,488 np), recall @K. Bench intervals are simultaneous 95%; B0 is exact.

| | K | bench A0 (inv_mean) | bench A1 (xe_mean) | bench joint | B0 A0 served | B0 A0 model |
|---|---|---|---|---|---|---|
| enveda | 500 | .9942 | .9961 | .9961 | .9935 | .9935 |
| enveda | 1000 | .9968 | .9981 | .9974 | .9968 | .9968 |
| np | 25 | .7224 | .8192 | .8118 | .7224 | .7453 |
| np | 500 | .9409 | .9483 | .9483 | .9422 | .9711 |
| np | 1000 | .9536 | .9603 | .9583 | .9536 | .9859 |

- Agreement: the two reads agree on which truths are outside the mass window (49 np dev bags), and B0's
  catalogue-only rank falls inside bench's inv_mean interval for 99.5% (enveda) / 99.0% (np) of ranked queries. The
  rest are off by one to five in the exactly ranked same-formula outrankers, in both directions (bench's count higher
  in 48 queries, lower in 82): near-ties scored in bf16 by the joint path vs fp16 unit embeddings here (inferred).
  Library-only rows and the full roster's other formulas move no truth across K = 25-1000 (served = catalogue-only).
- Interpretation: over the full served roster, A0 loses nothing beyond what bench's window read shows, and trails the
  joint scorer by .003 (enveda @500) to .005-.006 (np @1k, @500). Of np's 4.9% A0 loss at @1k, 3.6 points are truths
  outside the mass window (the formula/mass step) and 1.3 are A0 ranking of truths in their roster. Kill rule as registered
  (A0@3k >= .99 in every band): served fails on np only through the .964 roster cap. Given the truth is in its
  roster, A0@3k passes everywhere except np < .4: .987 [.974, .997], n = 305. Catalogue ranking stays cost-only. The
  line's open questions are generated truths and the mass step.

