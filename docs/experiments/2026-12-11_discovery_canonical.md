---
date: 2026-12-11
line: discovery
arm: canonical
status: planned
result: unknown
topics: writer, generation, likelihood-q, shortcut-leakage, eval-protocol
code: scripts/discovery/canonical.py
scratch: data/tmp/discovery_canonical_20261211/
---

## 2026-12-11 · Does the canonical spelling used in training recover the signal?

The [uniform control](2026-12-11_discovery_uniform-grade.md) moved member standalone RR from .024 to .173 and masked from .703 to .237. The training sampler in src/casmi/aligned/wdata.py gives the first spelling at least half of training probability when canonical is present. The first spelling from aligned/pack.py is a canonical representation of the training graph. Try the same convention on the drawn graph, holding charges, hydrogens and bonds fixed. This isolates a learned preference for traversal. The training graph itself may still differ through upstream standardization. Records search for canonical, traversal, likelihood found the prior leader-channel and reciprocal studies and no matched three-way read.

### Predictions before scoring

On the same 839 development owners with family purges, whole-library exclusion and .85 member / .15 masked weights. N is summed log probability under the full writer, P the formula-only writer, both including EOS. Combined means Direct plus P and N−P, fitted as in 37753. Unsupported slots remain in Direct and abstain in standalone scoring. No clean holdout, no leaderboard fit and no promotion.

| Target | Point | Event | Probability |
|---|---:|---|---:|
| Canonical N member RR | .373 | > .25 | .80 |
| Canonical N masked RR | .533 | > .40 | .80 |
| Canonical P masked NP RR | .302 | < .50 | .75 |
| Canonical combined RR | .786 | > .781177 | .62 |
| Canonical combined masked RR | .626 | > .60521 | .65 |
| Canonical combined minus paired uniform | +.005 | > 0 | .62 |

If canonical improves both standalone values over uniform by .12 but adds at most .005 over Direct, measure the incremental evidence on close same-formula rivals with a joint conditional objective. If both fail to rebound by .12, stop prioritizing single spellings and move to a graph or multi-traversal objective. A mixed result calls for separating source selection from traversal.

### Protocol and cost

Sign the independent as-drawn projection and verify owner, slot, formula, token boundaries and one common support for all three arms. Reuse 37744 only for unchanged triples. Evaluate each distinct spelling within a changed triple once, in the same batch, width and context as its controls. Expose drift vs 37744 and 37801. Transfer only a signed triple to the external judge of the development run, before reading any outcome. No source, labels or ranks for the issuer.

Synthetic CPU tests via cpujob 3G 2 CPUs 39s, 3–10 CPU-s (.003 CPU-h) .85 GiB RSS vs 2 CPU-s/.4 GiB import floor. CPU input validation 3G 2 CPUs 42s, 2–8 CPU-s <1.4 GiB vs 1 CPU-s/.4 GiB. GPU 13–17M useful target tokens estimated from 37801 (9,979,467 in 17.65s). Predict 20–34s including load vs 6–11s dense arithmetic and transfers, .012 CPU-h, process RSS 2.25 GiB, anonymous 1.4 GiB vs minimum about 1.4 GiB mapped and 1.8 GiB VRAM. Use mlq with gpuscope, 3G host 6G VRAM 1 CPU 63s.
