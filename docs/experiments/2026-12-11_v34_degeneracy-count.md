---
date: 2026-12-11
line: v34
arm: degeneracy-count
status: completed
result: "0 uniform-degree aliases in 691,871 within-owner pairs. Of 461,087 signed same-formula pairs, 147,676 tie on degree histogram, 4,710 after 3 bonded rounds and 0 after 11. No score read."
topics: forward-model, shortlist, eval-protocol
code: scripts/v34/degeneracy_count.py
---

## 2026-12-11: degeneracy-count (v34)

### 2026-12-11 · Prediction before measurement

[Drawings](2026-12-11_v34_slate-drawings.md) found 12,403 tied inverse masks among 461,087 signed same-formula pairs, all with distinct graphs. Different graphs can still collapse in Forward's atom attention and fragment pooling. The [synthetic cages](../../tests/test_v34_chem_degeneracy.py) have uniform atom and bond features and equal distance histograms. [Slate inputs](2026-12-11_v34_slate-inputs.md) binds 34,615 slots and 34,387 MolStore rows. Predict many equal degree histograms (>10% of same-formula pairs), fewer than 1% left after three rounds of bonded-neighbor refinement, zero uniform cage aliases and at most ten pairs surviving stable refinement.

Count unordered distinct slots once per owner, both unfiltered and grouped by signed formula_id (19 missing stay separate). The former bounds omissions from formula grouping. Check every occurrence against its slot. Progressively require equal degree and full atom-feature multisets, then refine atoms with sorted (bond type, neighbor color) multisets to stability or separation. If necessary check survivors with exact distance categories (16 hop cap), then cached fragment and formula counts. Report owners, slots and pairs, and the uniform-feature subset separately. These are necessary conditions for the particular structural symmetry, not bounds on learned score ties. No labels, predictions, spectra, descriptor rebuilds, protected reads, score fitting or grade. Development only. The placeholder-domain issue in 37032 cannot affect graph inputs.

One CPU job at priority 2, one thread, 2G cap, 54s limit allowing sparse page faults. Floor a signed slot and occurrence pass, graph slices once per distinct row plus tied neighborhoods, ~1.5 CPU-s, .25 GiB imports and active arrays. Expect 4–18 CPU-s (.005 CPU-h), .65 GiB peak RSS with periodically released maps, zero GPU-s. Keep aggregate JSON only under data/tmp/v34_degeneracy_count_20261211/. If a required signed source is missing, only synthetic fixtures via cpujob, 1 CPU, 2G, 24s, 1–5 CPU-s (.0014 CPU-h), .4 GiB RSS vs .2 GiB and 1 CPU-s floor, zero GPU-s.

### 2026-12-11 · Signed graph census

Job 37102, python -m scripts.v34.degeneracy_count, projection 7bf65f43, molstore_k3_f8192_b370d7adc364. Verified 84,107 occurrences, 34,615 slots, 34,387 distinct drawings on 845 owners. No two candidates of a single owner share an equal **uniform** degree multiset even across all 691,871 pairs. This rules out the synthetic cage mechanism here, including the 19 isolated formula IDs. Equal nonuniform multisets are common.

| Signed same-formula condition | Pairs | Slots with rival | Owners |
|---|---:|---:|---:|
| All | 461087 | 33803 | 845 |
| Equal degree histogram | 147676 | 28565 | 845 |
| Equal nine-field atom multiset | 64549 | 17998 | 843 |
| One bonded refinement | 16134 | 4639 | 498 |
| Three | 4710 | 1497 | 79 |
| Six | 772 | 604 | 47 |
| Ten | 2 | 4 | 2 |
| Eleven | 0 | 0 | 0 |

The round-three prediction missed narrowly (1.022%). All within-owner pairs separated by round eleven, so no distance or fragment reads were needed. The refinement is an exact discrete comparison using bond type and old atom colors. Forward can access longer-range distances immediately, and trained finite-width attention may also discard differences. These rounds do not measure required model depth, score equality, or accuracy. Pair totals overweight crowded owners. No evidence here to prioritize closed-walk features on the basis of the cage collision alone.

[Aggregate report](../../data/tmp/v34_degeneracy_count_20261211/report.json), 2890 bytes, SHA-256 0554f4a921cd6f6559f8cd78fd01697439d29f691b35b8f6f977362384ad04a5. Process 2.436 CPU-s (.00068 CPU-h), .383 GiB peak RSS, scope .234 GiB peak anonymous and 1.791 GiB including mapped file cache, 8s elapsed, zero GPU. The single pass finished below CPU and RSS estimates. Sparse reads charged file cache beyond resident working pages. No per-row derivatives retained.
