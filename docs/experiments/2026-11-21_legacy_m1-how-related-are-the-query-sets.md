---
date: 2026-11-21
line: legacy
arm: m1-how-related-are-the-query-sets
status: completed
result: linked (>=.6) query share: np-ex .600, pub .172, e180 .431, visible test .453; np-ex has 69 one-edit truth pairs (oracle .316); delta-share of links is a label-free relatedness detector (np-ex .186, e180/test .03-.045)
topics: dev-panels, prior-shift, analogs
parent: Joint line (2026-11-21): rank the hidden queries jointly
moved_from: ABLATIONS.md line 29405 at b2b89c7b
---
### M1 · How related are the query sets? (CPU, label-free and through truths; completed)

Spectral links are netseed's modified cosine (sqrt weights, .02 Da, >= 6 matched, floor .5), queries against each
other within a set, reduced to query pairs by their best scan pair. Eval and the visible test reuse netseed's frozen
links (`data/tmp/netseed_20261110/links_{eval,test}_*`); the two bench panels were linked fresh with the same
search (`relate_panel.py`, 31 CPU-s, 1.3 GB anon). "Delta" means the neutral precursor difference is one of
netseed's 22 tailoring masses (10 ppm, floor 2 mDa). Truth relations (`truthrel.py`): Morgan r2 Tanimoto; `edit` =
formula difference is one tailoring step and the smaller truth embeds in the larger with generic bonds (isomers: same
generic Murcko scaffold). Subsample sizes are means over 50 random subsets; connectivity grows with set size, so
compare at equal n. No predictions were written before the eval read; for the panels I expected (unwritten) far
lower relatedness than np-ex because they hold one query per scaffold and formula. Scope: all queries of each set,
no candidate lists involved, so HELD_EXCLUDE and known/all rows do not apply.

| set (n drawn) | linked >= .6 | linked >= .6 with delta | oracle: another truth one edit away | oracle: Tanimoto >= .7 | delta share of >= .6 links | edit precision of .6/.7/.8-delta links |
|---|---|---|---|---|---|---|
| eval np = np-ex (250 of 250) | .600 | .304 | **.316** | .192 | .186 | .50 / .63 / .71 |
| eval pub (400 of 1,500) | .172 | .036 | .071 | .103 | .102 | .27 / .30 / .42 |
| eval e180 (400 of 1,000) | .431 | .027 | .001 | .001 | .029 | 0 / 0 / 0 |
| visible Kaggle test (400, = e180 rehearsal) | .453 | .058 | (no labels) | | .045 | |
| np-series (400 of 2,000) | .315 | .045 | .017 | .046 | .039 | .15 / .17 / .17 |
| enveda-series (400 of 2,000) | .506 | .025 | .000 | .001 | .022 | 0 / 0 / 0 |

- np-ex, the only set from the hidden test's lab and pipeline with NP chemistry, is strongly related: 69 truth pairs
  are one tailoring edit apart (O 14, CH2 7, CO 6, H2 5, glucuronide 5, hexose 5, ...), and 28 of them carry a
  spectral link >= .6. Links with a tailoring delta are half true edit pairs at .6 and 71% at .8.
- Spectral links alone mean nothing structurally on synthetic chemistry (e180, enveda-series: 0 of 1,349 links >= .6
  join truths at Tanimoto >= .7); the visible test behaves like e180, as it should.
- The bench series panels do not reproduce np-ex's relatedness: they hold one query per scaffold and formula by
  construction, so joint inference cannot be read on them as built. (The lead's note that np-series reads easier than
  bench v3 np is a separate issue; both point to bench v3 np as the read.)
- The delta share of links (fraction of >= .6 links whose precursor difference is a tailoring mass) is a label-free
  relatedness detector: .186 np-ex, .102 pub, .02-.045 on e180, the visible test and both panels (chance about .03).
  It can be computed on the hidden set inside the kernel, so a joint term can gate on the hidden set's own
  relatedness.
- What the hidden set looks like is not observable offline. Kaggle's data page says "small molecules detected in
  complex biological extracts" and lists "confirmed natural products, hypothesised natural products, natural product
  analogs"; it says nothing about series. np-ex itself is "deliberately common" standards and is still related at .32.

