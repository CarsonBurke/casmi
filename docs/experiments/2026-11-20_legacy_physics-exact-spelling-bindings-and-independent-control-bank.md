---
date: 2026-11-20
line: legacy
arm: physics-exact-spelling-bindings-and-independent-control-bank
status: legacy
result: infrastructure: 861 control drawings keep exact token bytes; control bank covers 61 of 64 owners; only 731 of 988 synth2 drawings have supported spelling (231 of 512 synthetic lists kept; 257 unsupported all stereo); no ranking result
topics: data-sources, neural-ranker
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 20110 at b2b89c7b
---
### Physics · Exact spelling bindings and independent control bank

Merged the c2-rank and hard-negative interfaces from trunk and reused
Astra's single literal-spelling cache. All 861 signed control drawings
retain their exact token bytes. The independent control bank covers
61 of 64 frozen owners, with 4,323 views, 1.440M edges, and 46.5 MB of
packed columns. It took 3.039 CPU-s, .391 GiB peak anonymous, and
.862 GiB process RSS. Its formulas are disjoint from the measured and
simulated training rosters.

Only 731 of 988 selected synth2 drawings had a supported literal
spelling in the frozen vocabulary and length limit. Keeping whole
lists leaves 231 of 512 synthetic lists and 806 pairs. No substitute
drawing was used. The two spelling sides took .520 total scoped CPU-s
and .083 GiB maximum anonymous. The paired axial price uses a nested
128-list subset of those 231 complete synthetic lists, all 122
measured fit bags, and all 61 readable controls. It recovers exact
candidate token positions on each of those stages.
[Control bank](data/tmp/physics_20261119/control64_prefix128/bank/build.json) ·
[Synth2 spelling support](data/tmp/physics_20261119/synth2_roster/cands/literal.json) ·
[Paired job price](data/tmp/physics_20261119/axial_first/price/price.json).

All 257 unsupported synthetic literal drawings are outside the fixed
vocabulary and all contain stereo notation. None hit the token-length
cap. This is a coverage restriction of the first synthetic comparison.
The cache-only lookup took .029 CPU-s and .028 GiB anonymous peak.
[Lexical exclusion counts](data/tmp/physics_20261119/synth2_roster/cands/unsupported_summary.json).

