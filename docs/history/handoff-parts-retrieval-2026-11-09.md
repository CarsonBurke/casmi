# Handoff to lead: part-keyed retrieval and four redesign bets (2026-11-09)

Source session: casmi-41. Evidence: `ABLATIONS.md`, "2026-11-09: part-coupling reachability of no-DB truths".
Scripts: `data/tmp/parts_probe/{cuts,probe,bb}.py`. Nothing below is built; the probe is recall upper bounds only.

## Measured

- **Corrected by the lead, 2026-11-09.** `data/eval/pool.parquet` holds 0 of 464 e180 C3 truths because the
  split deletes them: against the raw PubChem dump 443 of 464 (.955) are PubChem compounds, as are .968 of
  e180 C2. About 4% of e180 eval truths are in no DB, in either class. Everything below about "no-DB truths"
  measures regenerating withheld vendor compounds (ABLATIONS 2026-11-09, "e180 C3 is a simulated deletion").
- .690 of e180 C3 truths are one amide/ester/acetal coupling whose two parts both occur in other enveda-180
  molecules (29,767 parts shared by two or more of 179,758 molecules). .707 have both parts in the structure DB.
- Unreached pub C3: .325 both parts in DB, .183 with the large part in COCONUT/LOTUS.
- Mass-only pair join, parts from a 30k-molecule sample: median 7.8k, p90 19k pairs per e180 query. No role
  typing, formula or peak filter applied; full vocabulary about 3x larger.
- 2,259 enveda-180 molecules also have Orbitrap spectra (2,246 pluskal_ms2).
- 171,293 of 179,758 enveda-180 molecules share a formula with another measured one (153,094 in groups >= 5).

## Not established

- Whether the hidden set holds e180-like no-DB truths. Forensics: obscure non-member plus unreachable block
  .3 to .6. Probe-consistent mixes: e180 near .06, unreachable near .37.
- Ranking among coupled candidates; cost to C2 rows; other disconnections (sulfonamide, N-alkylation, urea,
  C-C couplings).

## Do first (CPU only)

1. Parts index: hydrolysis products of enveda-180 and DB molecules, typed by role (acid, amine, alcohol,
   glycosyl donor), keyed by formula. Start from `cuts.parts`; add role typing.
2. Per query: pairs with formula(A) + formula(B) - H2O = top formula, roles compatible, and one part's ion or
   neutral loss among the observed peaks. Recouple to SMILES.
3. Measure on e180 C3 (464) and unreached pub C3 (191): recall, candidates per query, then MRR with the existing
   fwd-v2 stage-2 scoring. Also measure the paired change on e180 C2 and pub C2 with these rows admitted.
4. If e180 C3 MRR is material and C2 cost is small: one LB submission, W1 plus coupled rows. Its delta against
   W1 .484 also tells whether the hidden unreachable block is this population.

Prediction, low confidence: recall .5 to .65 of e180 C3 after filters; LB +.04 to +.12 if the hidden block is
e180-like, +.01 to +.03 if it is novel natural products. Main risk: the known pattern that generated rows
displace C2 truths; coupled site isomers are closer rivals than PubChem isomers.

## Later bets, in order

- **Instrument operator.** Fit a structure-blind map (fragment m/z, depth, carrier, CE) from Orbitrap to timsTOF
  on the 2,259 paired molecules; translate non-timsTOF spectra for library, analogs and inverse training. Test:
  held-out paired molecules, translated vs untranslated similarity to the real timsTOF spectrum.
- **Shared-support scorer.** Formula is solved, so candidates share the precursor's sub-formula lattice. Predict a
  normalised distribution over it; train listwise on measured enveda-180 isomer groups in both directions
  (truth wins on its spectrum, loses on its isomers' spectra). Close to forward v4; the new part is measured
  on-instrument negatives with known spectra. Replaces mixture likelihood, noise gate, readout, cross head.
- **CE-tied kinetic head.** Per fragment: onset, depletion, amplitude; 20/40/60 eV spectra are one curve.
  P4's failure is the nearest precedent (55.6k params, no fragment graph).
- **Fusion.** Three separable terms: log p(S|M), population prior, per-query population gate; drop the global
  `in_pubchem` intercept and route-density features.

## Update, same day: measured, and the plan it changes

Evidence: `ABLATIONS.md`, "2026-11-09: two-part generator with a network-free composed-spectrum ranker" and its
follow-ups. Scripts: `data/tmp/parts_probe/{compose,compose2,mixed}.py`.

- Generic cut (any acyclic single bond, attachment atom marked): .954 of e180 C3 truths are an exact
  recombination of two parts of other enveda-180 molecules; .915 survive the peak key; median 28.9k candidates.
- Ranker with no parameters (candidate spectrum = union of the peaks each part's other parents share below the
  part's ion; cosine): e180 C3 MRR@25 .338 over all truths (served: 0), top-25 .776 of reached. On e180 C2
  among database isomers the same scorer gets .677.
- Pooled with database rows, generated rivals bury C2 truths (.677 to .242); a constant database prior gives
  .480 on e180's C2/C3 mix against .363 database-only and .549 with an oracle membership gate.
- Off enveda-180 (pub, np; all-library vocabulary) reach is .39 to .44 and the ranker is weak (pub MRR@25 .260
  of reached, np .102): measured parts on other instruments do not carry it.

Supersedes "Do first" above:

1. Productionise `compose2` as a candidate source for the kernel: parts table (key, mass, end types, signature)
   built offline from enveda-180; per query a mass join plus peak key, composed-cosine shortlist to about 500,
   recoupled to SMILES and deduplicated against database rows by InChIKey14.
2. Score the shortlist with the served stage 2; add the composed cosine as a feature for every candidate
   (database rows included, best cut or all cuts). Measure e180 C2/C3 and np/pub C2 paired against W1.
3. One LB submission with a conservative database prior. Its delta against W1 .484 measures the hidden share of
   this population, which nothing offline can.
4. Then the learned part-spectrum model: part (with attachment mark, partner end type, CE, instrument) to its
   ion peaks, trained on the pooled parent signatures (621k parts); it supplies signatures for database parts
   that were never measured, which is what pub and np lack.

## Update 2: module built; corrections to the numbers above

Evidence: `ABLATIONS.md`, "`casmi.generate.partspec`, the part-spectrum generator and scorer as a module".

- Step 1 exists as `src/casmi/generate/partspec.py` (separate from the lead's role-typed `casmi.generate.couple`;
  generic single-bond cut over measured enveda-180 parts). API: `PartSpectra.build/load`, `shortlist` (pairs for
  a list of neutral masses), `products` (SMILES, one row per molecule), `score_smiles` (feature for any candidate
  list, best cut), `withheld` (exact leave-one-molecule-out). CLI: `build`, `eval`, `rows`.
- Candidate rows for all e180 eval queries: `data/tmp/partspec/rows_e180.parquet` (qid, smiles, part ids, bound,
  partspec, n_pairs; 500 per query).
- The probe's C3 numbers used richer queries than eval/test queries have. On real queries: e180 C3 MRR@25 .41
  (exact mass, sample of 90), .306 over all 464 with precursor-derived masses; C2 among database rows .83.
  The per-energy gain (+.105) and the database-offset result (.480 on the e180 mix) are not re-measured on real
  queries.
- Open, in order: (a) feed `rows_e180` plus `score_smiles` on served rows through the served stage 2 and measure
  paired against W1 (step 2 above; InChIKey14 dedup against database rows still to do); (b) masses from the
  pipeline's formula step instead of the precursor; (c) a negative-mode index (16% of test spectra are [M-H]-);
  (d) the three-bin double credit in the cosine; (e) step 4, the learned part-spectrum model.

## Update 3: premise withdrawn, feature measured (no gain)

Evidence: `ABLATIONS.md`, "e180 C3 is a simulated deletion" and "part-spectrum score as a feature of W1's served
rows".

- e180 C3 is not a no-database population (.955 of its truths are PubChem compounds). Update 2's open items (a)
  and (b), admitting recombined rows, are stopped; `partspec_admit rows` was never completed.
- `score_smiles` as a feature of W1's stage-2 shortlist, blended or boosted on top of the stored W1 score: no
  cell moves (e180 C2 +.000 [-.007, +.008]; headline +.0001 / -.0009). np and pub are nearly uncovered offline
  (truth has an indexed cut in 20 of 602 queries with a usable spectrum).
- The 38 e180 eval truths truly outside PubChem: partspec generation alone puts 19 in the top 25 (MRR@25 .210).
- Still open if anyone returns to this: a negative-mode / other-adduct index, the three-bin double credit, a
  learned part-spectrum model, and the column inside W1's own stage fits (not run).
