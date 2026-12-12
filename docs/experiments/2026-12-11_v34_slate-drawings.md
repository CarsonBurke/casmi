---
date: 2026-12-11
line: v34
arm: slate-drawings
status: completed
result: "0/34,615 mismatched Direct endpoints. 19 missing neutral formulas restore 530 pairings. 12,403 identical-mask rival pairs all have distinct graphs, 8,151 differ ≥2× on a shared peak despite identical support."
topics: eval-protocol, metric-key, forward-model, shortlist
code: scripts/v34/slate_drawings.py
---

## 2026-12-11: slate-drawings (v34)

### 2026-12-11 · Before reading the slate

The [Direct audit](2026-12-11_discovery_direct-issue.md) reproduced all inverse terms but a key can represent several drawings. [Member structures](2026-12-11_discovery_member-structures.md) found 23 different graphs among 454 credited member winners and their label drawings. [Beam serialization](2026-12-11_v33_beam-drawing.md) found equal masks for two different structures in the omitted tail. Check the new [full projection](2026-12-11_v34_slate-inputs.md) independently of outcomes. No truth strings or labels, models, grade, protected owners or GPU.

Reconstruct every retained drawing from the primary max-score search row with lexical raw-key tie breaking, falling back to the V5 drawing only without a search representative. Match every inverse and physical endpoint to its exact spelling, formula, cached graph, key, nonempty Morgan mask and archived inverse values where available. Separate alternative search aliases and overlapping V5 proposals from actual disagreements. Measure the same endpoints having a distinct same-formula rival at Tanimoto ≥.50, ≥.70 or 1. Report missing cache entries separately. Predict fewer than 1% of retained slots use conflicting endpoints, more than 1% of dual offers supply genuinely distinct drawings. Where possible test one deterministic repair by rejoining to the selected exact spelling and recomputing the signed quantities from their cached values only. Keep the projection immutable.

Run all readbacks via cpujob, 2 CPUs. First check projected cache coverage and join shape, minimum one signed 34,615-row projection plus sparse indexes, 2 CPU-s and .5 GiB. Predict 4–11 CPU-s (.003 CPU-h), 1.5 GiB RSS with maps, 3G cap and 34s. Full checks require the same reads, exact formula and sparse graph comparisons, ~700k within-owner pairs and the inverse replay, floor 4 CPU-s and .8 GiB. Expect 9–28 CPU-s (.008 CPU-h), 1.2 GiB anonymous and 2.8 GiB RSS with maps, 4G cap and 75s per check. Synthetic tests cost an import plus tiny joins, 2–8 CPU-s vs 1 CPU-s floor, .6 GiB versus .4 GiB floor, 2G and 33s.

### 2026-12-11 · Projection and collision check

36865 stopped on empty formula strings. 36868 found 19 such slots, 18 C1 injections and one regio edit (3.81 CPU-s, 2.71 GiB RSS, .55 GiB anonymous including interpreter). 36919 matched every projected graph row and inverse number, and filling empty neutral formulas added 530 comparisons. A separate issue surfaced in 12,403 pairs with the same formula and identical inverse masks. Check whether their actual graph representations remain distinct and whether any raw search alias replaces the held representative under [prior clearing](2026-12-11_v34_slate-prior.md). Count reused acquisition rows independently. Same 4G, 2 CPU and 75s limits as the full check. 36919 took 9.64 CPU-s, 3.00 GiB RSS and .82 GiB anonymous with a cold sparse read. Bound the mapped hash index residency by splitting lookups into blocks. Forecast 10–28 CPU-s including the same reads and exact certificates for the additional 2,211 endpoints. No additional grades or new model executions.

### 2026-12-11 · Exact binding and proposed sensitivity

36962 ran the [audit](../../scripts/v34/slate_drawings.py) on 845 owners, 34,615 retained keys and 34,387 distinct selected drawings. All 84,107 scan and graph assignments matched, including the 10,749 prior projections. Every retained inverse and physical input used the same literal. Each agreed with the key cache. All seven inverse values and all 691,871 pair intersections and unions reproduced exactly. The v32 retrieval score differed by at most 2.67e−5. Of the 19,039 first-stage, 5,191 common-cache and 10,385 writer-only masks, 27,480 had a second source for direct byte checks. The 263 raw keys differing from their canonical identifier caused no disagreement. Among the 25,390 slots with a same-formula rival at Tanimoto ≥.50, including 13,825 at ≥.70, the discrepancy count was also zero.

Of 3,105 shared offers, 1,229 had the same spelling and 1,801 additional ones matched by exact stereo-free graph. 68 (2.19%) had different drawings on the same element skeleton and seven unselected writer graphs were unavailable. Seventy pairs had different fingerprints. Eighteen slots had additional raw search aliases. Six had alternative graphs on the same element skeleton. Recomputing the origin under prior clearing changed the spelling on five, four representing the same graph and one a different drawing. This concerns the two counterfactual search rank and gap features only. The primary endpoints stay fixed.

All 34,596 reported elemental formulas matched their graphs. Filling only the 19 missing neutral formulas on a copy adds 530 same-formula pairs among 391 endpoints on 14 owners, including 283 pairs at Tanimoto ≥.50 on eight owners. The [registered projection](2026-12-11_v34_slate-inputs.md) still isolates missing formulas as singletons. This correction only changes grouping. Check it consistently in all consumers before creating a new projection. No measured score effect.

Of 461,087 same-formula pairs, 12,403 on 147 owners (2,211 slots) share identical Morgan masks. Every one has distinguishable Forward inputs. Exact graph certificates separate 10,450 by element skeleton and 1,953 by different atom or bond labels on one skeleton. Maximum numerical inverse difference across the identical masks was 3.81e−6. [Aggregate](../../data/tmp/v34_slate_drawings_20261211/report.json) 3,625 bytes, SHA-256 9bc6b6707842c29894b10699f8c2f0df3322116d9d00956c2ea51bfa7c492804. Run python -m scripts.v34.slate_drawings. Splitting the sparse lookups reduced peak RSS to 1.86 GiB, .99 GiB anonymous, cost 18.91 CPU-s. 36975 passed all nine synthetic tests.

Now the [new physical array](2026-12-11_v34_slate-physics.md) is available. Check the tied masks on that frozen array without scores or labels from the judge. Predict at least half have identical usable peak support across all their scans but nonzero differences in predicted peak probabilities. Aggregate absolute per-pair separation and the fraction above .01, .1 and 1 in mean Forward log likelihood. Exact equality and usable support are separate checks. Use cpujob 2G, 2 CPUs, 29s, one digest and selected rows of 208 MB physics plus a signed mask read. Floor ~1 CPU-s/.3 GiB and forecast 2–7 CPU-s (.002 CPU-h) and .9 GiB RSS. No GPU or model call.

### 2026-12-11 · Forward differences on tied inverse masks

37002 ran [the physical check](../../scripts/v34/slate_drawings_physics.py) on projection 7bf65f43 and physics 075fa050. Across 21,608 scan comparisons and 932,524 peak comparisons, 9,159 of 12,403 pairs have the same usable support on every scan. A usable peak is matched, assigned positive probability, and carries positive observation weight. Of the 9,159 pairs, 219 have no usable peak. All remaining 8,940 differ on at least one shared peak probability and 8,151 differ at least twofold. Tiny probabilities can have large ratios. The 10th, 50th and 90th percentiles of the absolute difference in mean Forward log likelihood are .01324, .18005 and .71673. The difference exceeds .01 for 11,470 pairs, .1 for 7,806 and 1 for 472. Model precision and repacking can affect small differences. These pair counts weight owners with many collisions more heavily. The read establishes no preferred direction or improvement in accuracy.

2.10 CPU-s, .79 GiB RSS, .40 GiB anonymous. Reproduce via python -m scripts.v34.slate_drawings_physics. 37013 passed [all 10 tests](../../tests/test_v34_slate_drawings.py) including mismatched peak weights and empty scans. No production changes, protected read, grading or GPU.
