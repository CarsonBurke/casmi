---
date: 2026-11-21
line: omni-full
arm: np-multi-drawing-bags-the-scorer-credits-any
status: completed
result: in every multi-drawing bag (np C2 60/60, pub C2 110/110) truth spellings canonicalise to one key under metric_key and the official scorer: best-of-drawings is correct; canonical-drawing read (omni .231, ranker .871) is pessimistic
topics: metric-key, eval-protocol
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 26971 at b2b89c7b
---
### 2026-11-21 · omni-full: np multi-drawing bags, the scorer credits any spelling · correction to 10c5d13

The npchem/prior2 conflict, settled (inline check, no script kept). In every multi-drawing bag (np C2 60/60, pub C2 110/110), every truth spelling canonicalises to the bag's one answer key, both under `chem.metric_key` and under the official scorer's `canonicalize_smiles_to_ik14`. The latter is RDKit TautomerEnumerator then InChIKey14, with no stereo strip, run at the scorer's pinned RDKit 2026.03.3 (`docs/history/casmi-mean-reciprocal-rank.ipynb`). The spellings are tautomers with distinct standard InChIKeys: keto/enol, amide/imidic acid, quinoid. Examples are qid 20 (valsartan) and qid 123 (lasalocid). So prior2's one metric-key truth per bag is right. npchem's "the metric key does not merge them" is wrong for these bags.

The scorer gives 1/position of the first guess whose canonical key matches, so it credits any spelling. In a key-deduplicated submission, the key's slot is its best spelling. Every truth spelling here is a retrieved pool row. Best-of-drawings, bench's rule, is therefore the correct metric, and the panels keep it. 10c5d13's open question is answered: the canonical-drawing read (omni .231, ranker .871) is a pessimistic bound, not the like-for-like number. The as-issued .276 and .898 stand. The truth keys' surplus of spellings (2.65 against 1.07 per rival key in np C2) is a real test-time property of these molecules in the database.

