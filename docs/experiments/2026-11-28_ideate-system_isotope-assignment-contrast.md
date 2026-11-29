---
date: 2026-11-28
line: ideate-system
arm: isotope-assignment-contrast
status: completed
result: 'W1/H1 stored finalist pairs 1,449/134. One divergent natural M+1 geometry per panel, observed satellite on one W1 owner, zero rescue. W1 graph-covered isotope-only oracle +.01157 [.00754,.01616]. Even granting every unbound same-formula W1 rank-two truth first reaches +.00392 [.00152,.00708].'
topics: forward-model, formula-adduct, decision-layer-2q, eval-protocol
---

## 2026-11-28 · Predictions before reading

Use the archived native W1/H1 top-two ledgers and stored fragments. Read pairs only on exact (qid, InChIKey14, metric key) join, rejecting ambiguous packed rows. Fix the samples independently of which finalist is true. Restrict to same precursor formula, recorded high resolution, and [M+H]+ or [M-H]-. For each structure, gather its archived fragment subformulas and add hydrogen shifts −2 to +2 and the measured monomer carrier, forbidding negative ion hydrogen. For each observed monoisotopic fragment anchor, retrieve every candidate-specific mass within max(3 mDa, 10 ppm). Compute each candidate’s interval of natural M+1/monoisotopic ratios using the existing isotope table. Distinct eligibility requires both candidates to explain the anchor and disjoint ratio intervals separated by at least .02. This is a natural-abundance geometry screen, not a fitted model of precursor transmission. Use the same registered observed-spacing and intensity predicate at M+1 and four fixed nearby offsets. Allow multiple anchors and scans but take union within a query.

Measure the perfect .5 rank-two gain on covered natural truths and the mass of correct-first pairs exposed to a possible wrong change, with all owners in denominators. Report exact graph-join missingness separately. Predict that the W1 C1/C2 perfect gain after this structural screen is less than .01 (P=.85), that it is less than half of the graph-covered isotope-only oracle (P=.75), and that the number of covered structural M+1 witnesses exceeds the average sideband witness count (P=.65). Drop the proposed stand-alone strict ratio test as a +.01 route if its 95% upper gain is below .01. State unscored graph coverage as a limit on the observed archive rather than proof about all exact rivals. No true labels or learned model choose the matched fragments.

Compute floor one projected archive key scan, one gather per needed structure and adduct, then two sorted array searches for each observed anchor. Forecast 4–30 CPU-s and .6–1.2 GiB RSS including isotope-table import and packed arrays (floor .1 GiB active metadata, arrays and runtime). Queue one CPU priority 2 with 3 GiB cap. No fits, third-party weights, GPU jobs or H2 reads.

## 2026-11-28 · Same-anchor disagreement

| Panel | Same-formula finalists | Valid packed pairs | Any disjoint M+1 ratio geometry | Geometry with observed M+1 / mean sideband hits | Isotope-only rank-two oracle | Disjoint-geometry M+1 rank-two oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W1 1,713 | 1,657 | 1,449 | 1 | 1 / 0 | +.01157 [.00754,.01616] | .00000 |
| H1 154 | 150 | 134 | 1 | 0 / 0 | +.00649 [.00000,.01656] | .00000 |

W1 score contributions use only C1 .16 and C2 .45. The graph-bound pair count includes valid packs in all W1 classes. Granting each unbound same-formula rank-two W1 truth a perfect swap adds at most +.00392 [.00152,.00708], and the same H1 credit is +.00649 [.00000,.01887]. No shift at a qualifying observed candidate-specific fragment can rescue an archived rank-two truth. This is why total isotope evidence in the last cycle was misleading as ranking support. The fixed fragment grammar considers all competing masses in the window. Broader ion-origin uncertainty can thicken those intervals. A calibrated joint precursor-transmission model could exploit overlapping distributions, a separate mechanism from this strict test.

All three registered predictions held, although the one-versus-zero sideband contrast offers no evidential precision. Brier .069 across three calls. The strict-ratio route fails the +.01 ceiling even if every W1 key on an unbound same-formula pair is rescued. Reduce +.01 odds for this mechanism from .15 to .02. The initial JSON used nulls for absent second keys. The completed read counts those as no rescue or harm and adds the optimistic unbound allowance. MLQ 29899 used 3.51 CPU-s and 1.05 GiB process RSS at .43 GiB scoped anon and 3.33 GiB with cached files. Both jobs ran on one CPU, priority 2. [Code](../../data/tmp/ideate_system_20261128/isotope_assignment.py) · [Bound tapes and exact results](../../data/tmp/ideate_system_20261128/isotope_assignment.json)

Failure locus: inputs. Existing formula matches in both graphs almost never imply different nonoverlapping natural satellite ratios at measured anchors. No labeled observation here supports a useful correction, even though globally the fragments display abundant isotope-like peaks.
