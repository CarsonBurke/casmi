---
date: 2026-11-19
line: legacy
arm: toy-observe
status: completed
result: replicate-noise ceiling: e180 rivals with spectra RR .962; rivals without spectra carry 93% of np-ex confusions; the .61-.79 full-window cap was withdrawn (range .40-.93); corrected c2 .707 vs F .348 on rivals
topics: toy, eval-protocol, np-chemistry
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11280 at b2b89c7b
---
### toy-observe (2026-11-19, completed; CPU only)

Question: how often can MS/MS at replicate noise tell a truth from its same-formula rivals, per domain? Is c2's ranking loss (".12 in the top 25, not first") an observability limit or a modelling failure? The ceiling is stated as a pair: (a) separability among rivals that have spectra, and (b) the share of rival confusion mass that has none. No prediction was written before the runs. That breaks the toy protocol and is recorded here.

Method: a query spectrum is contested against the truth's other replicate spectra and each same-formula rival's spectra under the same condition (library, domain, adduct, CE, formula). There are 2.32M pairs and 1.19M truth-vs-rival margins. Four scorers were used: cosine, entropy, a 35-cell peak-class logistic model and a pairwise gradient-boosting comparator. The learned scorers are cross-fitted over formula-hash folds. Each pair is typed from structure: relation (glycoside position, substituent position, side-chain isomer, substituent exchange, chain isomer, ring change, skeletal), Morgan Tanimoto band, and an aglycone SMARTS family computed for every structure. NPClassifier labels come from `data/db/structures.parquet`. For np-ex, the measured per-rival confusion rates (within-run libraries, relation x band, rescaled to e180 timsTOF) are transferred to all of each truth's DB same-formula rivals. The transfer has four adjustments:
- far rivals are set to 0 for informative spectra, with a bad-spectrum mixture pi = .014;
- a per-band multi-CE factor is applied to the 193 of 250 queries with at least 2 (adduct, CE) conditions;
- queries with a near-copy truth template (cosine > .995) are dropped from the rate tables;
- the confusion rates are computed both under independence and under a gamma frailty shared by one query's rivals (1/k = 1.49, moment fit).

Observation:
- **Rivals with spectra.** Multiway RR is .962 at e180 and .990 at pluskal. For multi-lab libraries it is .87-.90 (pairwise; entropy is within .003). Per-pair e180 confusion by band is .0007 (<.3), .010 (.3-.5), .076 (.5-.7), .196 (.7-.85) and .63 (>=.85, n = 8). Over np-ex windows restricted to rivals with spectra, (a) is .940 (independent) and .946 (frailty).
- **Full DB windows** (median 882 rivals, of which .46% have spectra). The np-ex spectrum-only RR is .610 for a single spectrum and .653 multi-CE under independence (top-1 .472), and .731 under frailty. (b): rivals without spectra carry 93% of the expected confusions, 1.37 of 1.48 per truth.
- **Calibration** on measured queries binned by expected confusions holds up to about 0.5. At 1-2 (pluskal, n = 53) the observed value is .75, against .59 (independent) and .69 (frailty). So the defensible range is about .61-.79.
- **By domain** (multi-CE, independent / frailty): Flavonoids .46/.60 (flavone/flavonol .37/.53), Triterpenoids .44/.59, fatty-acid pathway .52/.62, steroids .58/.68, Alkaloids .73/.79, Coumarins .74/.79.
- **Confusion mass by relation**, per truth: substituent position .41, chain isomer .33, substituent exchange .33, skeletal .19, side-chain isomer .10, glycoside position .06, ring change .05. Truth popularity does not move the ceiling.
- **c2 on the same rivals:** RR .669. Among the rivals c2 ranks above the truth on its rank 2-25 queries, 4.3% are ceiling-confusable. Within run, the loss splits into .030 observability (.026 under frailty) and .30 to separable rivals. The cross-acquisition observability share is .10, or .16 with rates conditioned on c2's own errors. c2 exceeds the spectral ceiling on its rank-1 queries (.94 vs .68), so it already uses non-spectral evidence; "separable" is not headroom for a spectral term alone.
- **F on the same rivals:** RR .348, with 82 far rivals above the truth per query, where replicate confusion is .0007 per pair. Its loss splits into .11 observability and .54 separable. F therefore cannot bound (b): its error on separable rivals is larger than the quantity to be bounded.
- **Prior tie-break:** a literature prior that orders only the confusable rivals lifts .663 to .994. np-ex truths are popular (214 of 250 have literature > 100), so this does not transfer.
- **Withdrawn:** a cross-acquisition full-window ceiling of .05 is an independence artefact. A per-truth beta-binomial gives P(no far confusion) .40, against .06 homogeneous. The range is about .05-.4 for an untrained cross-instrument scorer.
- **Cost:** annotation 650 CPU-s, 1.8 GB anon. Fit 183 s wall, 6.7 GB RSS, against a minimum of about .35 GB; the excess comes from materialised joins and was not removed. Ceiling 29 CPU-s, 1.3 GB.

Interpretation (inferred; scope is np-ex windows and within-run replicate noise):
- **The ranking term is mostly modelling.** c2's rank 2-25 loss and F's whole deficit are mostly losses to rivals a spectrum at e180 replicate fidelity separates.
- **Over full DB windows, spectra alone cap at about .6-.8.** The cap comes from near substituent-position, substituent-exchange and chain isomers, almost all without spectra. It is worst in flavonoids and triterpenoids. This floor is larger than `docs/one.md`'s "~.12 within one acquisition": .12 is the measured-rival floor, while the DB-window floor is .27-.39.
- **The part beyond the spectrum needs a prior over near isomers that does not rely on popularity.** The literature prior works on np-ex only because np-ex truths are popular.
- **Acquisition fidelity decides which regime applies.** Matching against references from other instruments loses even far rivals (.06-.34 per pair).
- **The same cap applies to the never-listed (.32) term.** For it, a writer that lists the truth still meets this cap against DB rivals. How much of the .32 it covers depends on the hidden truths' isomer density, which is not measured here.

Unresolved:
- Rate transfer to rivals without spectra is untestable directly. Popular rivals confuse slightly more, so the transfer is slightly pessimistic.
- Frailty is a model choice.
- Far p = 0 is optimistic by up to about .03.

Decision at 2026-11-19 (proposed to the lead):
- **Spectral effort:** spend it on fidelity against mid and far rivals in the timsTOF condition. That means an instrument-conditioned forward/inverse term, where F loses most. Do not spend it on near isomers, where replicates themselves fail.
- **Near positional/substituent isomers:** budget a structure prior that does not rely on popularity (biosynthetic plausibility) as a component of the one model.
- **one.md:** revise its observability floor statement.

Code: `src/casmi/studies/observe.py`, `tests/test_observe.py`, `scripts/toys/observe/` (branch `toy-observe`). Reads: `data/tmp/toys_20261119/observe/{NOTES.md,ceiling.log,vs_models.log,npex_*.parquet,measured.parquet}`.


**Corrections (2026-11-20, Astra challenges; `data/tmp/toys_20261119/astra/challenge_observe/`).**
- **The full-window cap (.61-.79) is withdrawn as a cap.** 145 of 250 np-ex windows, carrying 94% of the modelled
  confusions, lie beyond every e180 calibration query, and all Tanimoto >= .85 margins come from one pair. Across
  confusion scale and dependence, the ceiling spans .40-.93 (`result.json`).
- **Null-policy bug in `vs_models`.** A missing candidate score was counted as tied with a finite truth. With the
  normal fill-below-finite policy on the same 656,711 rivals, c2 goes from .669 to .707 (84 missing negatives, 48
  queries); F stays .348 (`nulls.json`). The one-sided "separable" allocation goes from .30 to .26. It is one-sided
  in any case: the modelled two-sided change from replacing c2 is -.054 (independence) / +.024 (frailty).
- **On rivals with reference spectra** (796 rivals, 166 queries), expected RR@25 is reference .8775, c2 .8723 and
  F .8559. The reference minus c2 nets +.005 (95% CI -.034, +.043); `cross.json`.
  This does not put c2 at a reference oracle. The comparator is one cross-library entropy readout with
  truth-conditioned availability, and the zero mean nets swings of .069 (reference better) and .064 (c2 better), so
  measured-rival cases remain recoverable.

