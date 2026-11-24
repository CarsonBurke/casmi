---
date: 2026-11-21
line: omni-full
arm: the-np-multi-truth-split-is-multi-drawing
status: legacy
result: np C2 multi-truth split is multi-drawing: best-drawing rule inflates np C2 (omni .276 -> .231 canonical, ~.045; served ranker ~.027); multi-truth confound withdrawn
topics: metric-key, eval-protocol, omni
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 26889 at b2b89c7b
---
### 2026-11-21 · omni-full: the np "multi-truth" split is multi-drawing · correction

Regime: strict HELD_EXCLUDE, bench v3 dev, np C2 (113), bench's "all" roster. Scripts `data/tmp/omnifull_20261120/npmult{,2,3,4}.py`, about 25 CPU-s in total. This answers prior2 407a1ef, which found exactly one metric-key truth per np C2 bag.

**What the split counted.** I counted distinct standard ik14 among the shortlist's is_true rows. Each np C2 bag has exactly one metric-key truth; bags with more than one counted ik14 are bags with several drawings of that truth. On this roster that is 60 multi-drawing bags and 53 single, the same 60 either way. prior2 counts 67 on its own roster. The drawings are tautomer, aromatisation and stereo variants, for example qid 130's flavonol glucoside against its quinoid tautomer. Every truth drawing is a pool row, none a written row. The red team's "several distinct true keys … 4 different structures" was wrong, and I passed it on unchecked.

**The RR did not score drawings as separate truths.** Bench's query_rr gives each metric key one slot with expected ties, and the best-scored true drawing stands for the truth. A recomputation that scores drawing by drawing reproduces bench's RR exactly with the best drawing. The split comes from that best-drawing rule instead. np C2 truth keys average 2.65 drawings in the list, rival keys 1.07 (pub 1.29 against 1.05; e180 1.00 against 1.02), so np truths get a best-of-k that rivals do not.

**omni_total restated** (np C2, metric keys, expected ties; single / multi bags):

| truth represented by | all | single (53) | multi (60) |
|---|---|---|---|
| best drawing (as issued) | .276 | .127 | .408 |
| canonical drawing only (most PubChem CIDs, chosen without scores; other truth drawings removed) | .231 | .127 | .323 |
| average over drawings | .160 | .127 | .190 |

The same canonical restatement for other scorers (all / multi): fwd_ll .215 → .153 (multi .306 → .188), joint_mean .148 → .121, S2o-nbL + 2q .898 → .871 (multi .939 → .889). pub C2 moves less: omni .286 → .277. e180 is unchanged.

**Does the split mean anything?**
- About .085 of omni's .28 single/multi difference is the best-of-drawings rule.
- With the canonical drawing, multi bags still read .20 higher for omni. Rough standard error ±.07, not bootstrapped. The residual is mostly omni's own: fwd_ll +.075, joint_mean +.017, S2o-nbL + 2q +.038.
- Multi bags differ as a population: less NP-like (median NP-likeness 1.41 against 1.72), smaller (25 against 28 heavy atoms), and with farther training neighbours (median NN .59 against .80). Peaks are similar (133 against 120), and no truth is in the library. That is not the "better-studied, more library copies" profile. Which property of these molecules makes omni read them better is not established.
- So "multi-truth" as a protocol confound is withdrawn. What remains: (1) a best-of-drawings inflation of np C2, about .045 on omni and .027 on the served ranker; (2) an omni-specific population difference between the drawing groups, unexplained.
- The earlier note that np's falling NN trend is confounded by multi-truth (78% of the closest tercile) now reads as drawing count, which has its own RR effect.

**Open, for bench or prior2.** Whether the hidden board's pool would also carry several drawings of a truth key. Truth keys carry 2.5× the drawings of rival keys in np C2. If that comes from how the pool absorbed labelled drawings, the canonical-drawing read is the like-for-like np number.

