---
date: 2026-11-17
line: legacy
arm: a-fragment-join-search-as-a-second-open-set-source
status: legacy
result: fragment-join source dead as pre-registered: +7.2 pts beyond writer in 10k graphs, np/pub C2+C3 (line +10); post hoc +16.8 but only +1.5 beyond W1 pool; np/pub problem is ranking not reach
topics: generation, retrieval-recall, np-chemistry
parent: 2026-11-17: unlabelled spectra (GeMS) as supervision for the writer: feasibility (CPU only; nothing trained)
moved_from: ABLATIONS.md line 13990 at b2b89c7b
---
### A fragment-join search as a second open-set source: reconstructibility and blind budget (2026-11-17, agent assembly-oracle; CPU only, nothing trained)

Question: is a non-autoregressive way of reaching structures outside every database worth building? Hypothesis:
most missing natural products are familiar pieces in an unseen combination, so joining database pieces under the
exact formula, with pieces put first by fragment and neutral-loss formulas seen in the spectrum, reaches truths
the writer's free decoding (c2, 512 draws) never writes. Scratch `data/tmp/aligned_20261116/agents/assembly-oracle/`
(`frag.py`, `truths.py`, `donors.py`, `analyze.py`, `distinct.py`, `report.py`, `extra.py`; `report.txt`,
`extra.txt`, `rescued.txt`, `out/per_truth_report.parquet`, `out/distinct_all.parquet`). Predictions and fixed lines
written first (`data/tmp/aligned_20261116/predictions.md`, "assembly-oracle").

Setup. Population: every C3 query, plus np/pub C2 truths treated as absent. Pieces: every acyclic single bond
between heavy atoms is cut. BRICS was not used: it skips chain C-C bonds and would cap reconstruction by design.
A piece is its stereo-free canonical SMILES with a dummy at the attachment point. "Compatible" (L1) also requires
the atom type across the cut (element, aromatic, in ring) to match on both sides; L0 is the rooted piece alone.
Middle pieces (two cuts) are L1 only. Donors: the 383,442 natural-product prior rows of `wpack2`. Per query, donors
with the truth's InChIKey14 or an identical Morgan r2/2048 fingerprint (Tanimoto 1.0) are removed and subtracted
from piece counts. Haystack: every unordered pair of available L1-compatible pieces whose formulas sum to the
truth's formula. Peak key: a split counts as supported if a peak's kept subformula (`wpack2` annotations, any of 4
alternatives) lies within one H of either piece; support is the mean over the query's spectra of the share of
sqrt-intensity weight on supporting peaks. Pairs are counted by formula split and environment group, not
enumerated. Exact distinct-graph ranks come from enumerating and joining (molzip) every pair at or above the truth,
for all np/pub truths whose pair rank is at most 30,000; no truth beyond that could fall inside 10,000. Distinct
graphs are ~.75 of pairs. The truth's own pair rebuilt the truth in 1,222 of 1,222 cases. Cost: donor pass 1.56
CPU-h, 47 min wall on 3 workers (predicted .6 CPU-h before middle pieces); analysis ~6 min; distinct ranks ~5 min.

Coverage (unweighted share of n; "W1 pool" = the truth is a row of W1's served pool, `data/aligned/w1pool.parquet`
`truth_rank` not null):

| cell | n | writer @25 | writer @512 | W1 pool | 2 pieces L0 | 2 pieces L1 | L1, smaller piece >= 4 atoms | <= 3 pieces | keyed |
|---|---|---|---|---|---|---|---|---|---|
| e180 C3 | 464 | .856 | .918 | .239 | .080 | .028 | .028 | .237 | .026 |
| np C2 | 113 | .796 | .823 | 1.000 | .947 | .912 | .717 | .920 | .885 |
| np C3 | 97 | .763 | .794 | .990 | .948 | .876 | .649 | .897 | .784 |
| pub C2 | 779 | .632 | .685 | .988 | .828 | .788 | .655 | .854 | .607 |
| pub C3 | 585 | .638 | .679 | .768 | .831 | .800 | .665 | .853 | .607 |

- **W1's served pool already holds the truth for .990 of np C3 and .768 of pub C3** (np C2 1.000, pub C2 .988),
  through its structural-edit and guided generator plus retrieval, at a median of ~12.5k rows. Neither the writer
  (512) nor that pool holds it for np C3 .000, pub C3 .104, pub C2 .008, e180 C3 .073. That is all the room any
  new reach source has, so the premise that the writer is the only non-database source is false for np/pub.
- Among truths the writer misses in 512 draws, 2-piece reconstructible: np .70, pub .65. Natural-product donors
  do not cover the e180 host-library truths.

Budget, inside 10,000 graphs, and incremental beyond the writer = share of ALL truths in the cell that the writer
misses in 512 draws and the order places within 10,000:

| order | pooled np/pub C2+C3 (n 1,574) | np/pub C3 (682) | pub C3 (585) | np C3 (97) |
|---|---|---|---|---|
| pre-registered: support, then donor-count product (pairs); truth in 10k | .448 | .433 | .439 | .392 |
| the same, incremental beyond writer | .072 | .078 | .085 | .031 |
| POST HOC: donor-count product over every formula split, exact distinct ranks; truth in 10k | .749 | .774 | .762 | .845 |
| the same, incremental beyond writer | .168 | .182 | .190 | .134 |
| the same, beyond writer AND W1 pool | .015 | .031 | .036 | .000 |

- Fixed line (dead under +10 points, worth building over +25, beyond 512 draws in a 10,000-graph budget on np/pub
  absent truths): **dead as pre-registered** (+7.2 pooled, +7.8 C3; predicted ~+5). The post-hoc order was the
  third tried, chosen after the first was read. It uses no truth information, and it lands between the lines
  (+16.8 / +18.2). Of the 264 truths it rescues, 241 are already W1 pool rows, so beyond what is served it adds
  +1.5 (+1.8 if C2 truths W1 retrieves from the database count as absent). Verdict: not worth building as a reach
  source. For np/pub absent truths the binding problem is ranking, not reach.
- The peak key hurts: putting spectrum support first ranks the truth worse than donor frequency alone (median pair
  rank of np C3: 8,934 against 13). Frequency over ~7e5 joins (median haystack, every split; keyed ~5e4) places np
  truths at a median of 13-21. That is the structure prior of the catalogue, not the spectrum.
- Rescued under the post-hoc order (264): by the cut, C-C 121, C-O alcohol/ether 92, ester 26, C-N 11,
  glycosidic 5, amide 5 (predicted glycosides and esters over .6: refuted). The smaller piece is one heavy atom in
  126 and at most 3 in 187: one-substituent edits of a catalogued scaffold, which is what W1's edit generator
  makes. By pathway: terpenoids 73, alkaloids 50, shikimates/phenylpropanoids 45. By the truth's nearest library
  structure (writer misses), rescued .37 below .6, .47 at .6-.7, .68 at .7-.85, .84 above .85.
- Score, per query over `c insert`, rescued truths ranked first: beyond writer +.093 pooled / +.130 C3; beyond
  writer and W1 pool +.015 / +.031. The blind order alone: MRR@25 .096 pooled. An oracle taking the better of the
  blind order and `c insert` per query: +.017 pooled, +.026 C3.
- Measured: everything above. Inferred: that the rescued truths are reached by W1's edit generator (241 of 264 are
  pool rows; the generator's own provenance per row was not read); that a donor-count feature could help W1's
  ranker on pool rows (not tested; routed to the ranker work).
- Not verified: the writer's likelihood on the haystack's top candidates (the GPU job was not queued: the rescued
  truths are pool rows the fusion already scores, and the 23 outside the pool cap the gain at ~1.5 points); 3-piece
  haystacks (reconstructibility only). Middle-piece availability is slightly undercounted: the search stops after 5
  donors per worker, and a few lipids exclude up to ~2,100 fingerprint-identical donors. A differently drawn copy
  of the truth that shares only one of its two pieces would escape the exclusion. Every C3 term is a simulated
  deletion. An independent red-team reproduced the numbers: own-donor exclusion checked on spot-checked np C2
  truths; `count_pairs` brute-forced on 3,000 cases; 47,510 donor pairs of the truths' best splits scanned with
  no copy of the truth found.

