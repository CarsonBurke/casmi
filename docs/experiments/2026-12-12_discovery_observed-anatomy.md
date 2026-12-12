---
date: 2026-12-12
line: discovery
arm: observed-anatomy
status: running
result: unknown
topics: inverse, eval-protocol, retrieval-recall, dev-panels
code: scripts/discovery/observed_anatomy.py
scratch: data/tmp/discovery_observed_anatomy_20261212/
---

## 2026-12-12 · Why the same instrument can give radically different chemical accuracy

Records search for source collapse, acquisition mismatch, NP examples, natural incidence and same skeleton found [historical matching with only 15 pairs](2026-11-28_ideate-prior_selection-transfer.md), [poor absence transfer](2026-12-11_discovery_natural-incidence.md), the [measured role draw](2026-12-12_discovery_prospective-raw.md) and [38738/38739](2026-12-12_discovery_observed-issue.md). The latter found .07409 reciprocal rank on 38 prospective Enveda natural product examples despite 38/38 present, versus .61060 on Enveda-180 and .05578 on 99 historical NP cases. Restricting to known composition raised prospective NP only to .11857. What explains this concentration of error?

This is an answer-side audit on exposed owners. Freeze the exact two grading receipts and use the signed arrays without modifying a prediction. Never open the visible test or reserve for this audit. Report all owner counts separately from conditional reads on offered targets, never as leaderboard estimates. Include historical C2, NP250, and all four development sources, without presuming disjoint historical coverage or shared acquisition support. Treat chemistry and acquisition matching as descriptive because source selection can affect both.

1. Decompose the observed gap. Compare available isomers, true rank percentiles, pairwise error, and exact expected reciprocal rank on 25, 128 and 1,024 uniform competitors drawn without replacement from that very owner's formula. Compute with a hypergeometric distribution including true ordering and ties, truncating rival count only where fewer exist. Contrast the learned coordinates against the explicit fingerprint prediction on the same candidate positions. Count which arm each missed identity needed. Inspect instrument, supported scans, carriers, precursor overlap and fine fragment and neutral loss occupancy, including weight at learned bins absent or rare among the 70,902 FIT owners.
2. Check physical chemistry directly on issued formula and FIT supports. Quantify density of close Morgan analogs and Tanimoto to winners using the registered bit store. Condition on equal measured acquisition and chemical competition where supported. Test whether spectra have similar feature neighbors to the available chemical neighbors. Distinguish false leads unrecognizably different in chemistry from genuine close isomer confusion. A source classifier or a catalogue membership statistic alone is insufficient.
3. Use measured diagnostics to choose within-owner interventions that might isolate scan pooling or channel effects under the same weights. Register the comparison before running it. Every planned grade-side comparison, including a counterfactual with truth-directed access, is diagnostic only.

Prior predictions on offered cases. At fixed 128 uniform rivals the Enveda-180 minus NP gap remains above .20. NP first confusers have median Morgan similarity <.45 to the true target, with at least half lacking any competitive neighbor above .65 in their entire inventory. The median best FIT similarity is at least .04 lower for prospective NP. Rare or unseen input bins alone do not dominate. Both explicit and learned projections show the disparity. At most half the original raw RR gap can be closed by moving NP to the easier pool size and wider acquisition of similar Enveda-180 cases.

CPU first. Fixture admission 2 CPUs, 3 GiB, 31s, 2–5 CPU-s (.0014 CPU-h), .8 GiB process RSS vs .45 GiB imports. Project all signed axes once per role, owner diagnostics, acquisition and width controls, forecast 13–27 CPU-s (.0075 CPU-h), 3.4 GiB process RSS, 1.8 GiB anonymous per role vs .7 GiB imports and ~1.0/2.0 GB score hash plus literal key and skeleton lookup already costing 14–17 CPU-s per grade. Use cpujob 2 CPUs, 7 GiB and 57s per role. Count molecular address volume before costing a structural read. Zero GPU. Only small exposed summary tables persist for cross-role pairing.
