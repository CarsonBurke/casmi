---
date: 2026-11-20
line: legacy
arm: rethink-frame-label-audit-dedupe-salts-depositors-rank-shape
status: legacy
result: eval sound: label audit 7 rows on 5 queries, dedupe <=.001, no salt loss; hidden hit@25 about .62; T1 2x2 assignment writer inter .93 pub/.95 np, but >=.7 Tanimoto writer .77 (F .69); lookup .64-.69 by library alone
topics: eval-protocol, shortcut-leakage, popularity, writer
parent: 2026-11-19: ms-pred multi-CE spectrum weighting on F's np-ex read (CPU, 1 s; null)
moved_from: ABLATIONS.md line 12240 at b2b89c7b
---
### rethink-frame: label audit, dedupe, salts, depositors, rank shape and the T1 2×2 assignment readout (2026-11-20, completed; CPU only; agent `rethink`, branch `rethink`; design and full tables `docs/history/rethink-2026-11-20.md`; scripts `scripts/rethink/`; scratch `data/tmp/rethink_20261120/`)

Question: is the evaluation instrument sound, where is the hidden score lost, and do the existing readers (c2
writer, F v2) read the spectrum inside formula groups? These are the measured parts of the frame rethink. Each
prediction below was written before its run.
- **Label audit** (`label_audit.py`). W1's top 25 relabelled by the competition key (cached metric key on every
  same-heavy-composition row, 63,299 of 68,691). Prediction: < 1% of queries, |ΔMRR| < .005. Observed: 7 rows on 5
  queries disagree (584, 767, 773, 1,711, 2,295); pub C2 .7458 → .7478, pub C3 .3174 → .3176, other cells 0. Labels are
  sound.
- **Dedupe** (`dedupe_audit.py`). Prediction .01-.03 (wrong). Metric-key dedupe of the top 60 moves offline MRR by
  ≤ .001 in every cell (3,495 duplicate rows on 930 queries). The duplicates sit among rivals, not above truths.
- **Salts** (`salt_check.py`). 0 multi-component answers in every training library; charged answers .6% (e180) to
  11% (massbank). Not a loss term.
- **Depositors** (`depositors.py`, `dep_analyse*.py`, `enamine_tilt.py`; PubChem CID-InChI-Key and SID-Map, 51,460
  CIDs, 233,627 ik14-source pairs). e180 truths are Enamine-deposited at .93 against .36 for literature-0
  competitors. A tilt gives +.027 on e180 C2, but that is tautological (e180 is the Enamine set, and the flag mostly
  encodes PubChem membership). The +.07 on np C2 and +.20 on C3 are the popularity confound and the pool's C3 masking.
  np-ex at literature 0-10 shows no enrichment, but those rows are alternate drawings of famous molecules, so a
  low-popularity NP selection prior is untested, not refuted. Parked. Gate for unparking: held-out pair
  discrimination on physical collections against popularity, PubChem membership and missingness.
- **Rank-shape identity.** hit@25 = P-A + (MRR − P-A)/r̄, with r̄ the mean RR of truths at ranks 2-25. r̄ is .29-.40 in
  cells with n ≥ 30 (np C1 .20 at n 4; pooled .327). From LB W1 .484 and P-A .417, hidden hit@25 is about .62
  (.59-.65), and the rank-2-25 loss is .067(1/r̄ − 1), about .13 [.10, .16+]. This is an offline shape transferred to
  the hidden set, consistent with basin's budget but not independent of it.
- **T1** (`t1.py`). 2×2 assignment on measured same-formula pairs: A is a non-C1 eval truth, B a measured molecule
  whose adduct-matched spectra are a c2-rank background bag and whose IK14 is in A's W1 group. 4,549 pairs; cells
  from the cached c2-rank scores, with no re-encoding.
  - Readouts:
    - inter = AA + BB > AB + BA (free of structure and spectrum offsets);
    - row_A = AA > AB (what serving needs);
    - col_A = AA > BA.
  - References:
    - lookup `ref` over G's other corpus spectra, excluding mirror copies of S_A and S_B;
    - `xref`, the same with other libraries only (same-library references read provenance);
    - library-metadata probe `meta`.
  - Run 2 is after the red team's fixes: query weights are set within each cell, `xref` is added, and B a C1 eval
    molecule (clean for c2 only) is split off. Clean pairs, where B is a non-C1 eval molecule, with formula-cluster
    90% CIs:

    | pool | pairs / formulas | writer inter | F inter | ref / xref inter | meta inter | writer row_A raw / -mean / -pmi |
    |---|---|---|---|---|---|---|
    | pub | 170 / 97 | .93 [.90, .97] | .92 | .96 / .85 | .64 | .80 / .83 / .87 |
    | np | 41 / 31 | .95 [.88, 1.0] | .82 | .94 / .86 | .69 | .81 / .61 / .80 |

  - By Tanimoto band, clean:
    - < .5: writer .97, F .95, xref .92;
    - .5-.7: .90 / .90 / .83;
    - ≥ .7 (26 pairs, 15 formulas): writer .77 [.61, .93], F .69, xref .64.
  - Contaminated train-B pairs at ≥ .7 with a cross-library reference (94): writer .61, F .81, xref .79.
  - Background centring trades error between the two rows (np row_A .81 → .61, row_B .74 → .89). Subtracting c2's own
    prior (pmi) is best on the two-row average (np .85, pub .83, against raw .78 / .80).
  - Run 1 put the clean ≥ .7 writer at .59 because of the weighting defect. That number and its "near chance"
    reading are withdrawn.
  - Predictions: writer inter .85 (got .93-.95), F .75 (.82-.92), ref .85 (.94-.96), meta .55-.65 (.64-.69).
    DESIGN P1, "c2 2×2 ≤ .70 at Tanimoto ≥ .5", failed.

Interpretation (revisable):
- On measured rivals, both readers assign spectra as well as a cross-library lookup or better, in every band. So the
  C2 loss is not missing spectrum reading. It is structure offsets plus, by inference, transport to unmeasured
  (mostly generated) rivals.
- Near isomers (≥ .7) are hard for every reader, the lookup included. Part of that may be physical ambiguity across
  acquisitions. The one sign of a reader gap is the writer at ≥ .7 on contaminated pairs (.61 against F's .81).
- Centring at serving is not rank-safe, as Astra's counterexample shows and the row trade confirms. Serve the
  uncentred joint score. For an inverse reader, the principled subtrahend is its own training prior, which pi
  replaces.
- Library membership alone reads .64-.69 of the 2×2, so pair- or column-trained verifiers need within-library
  negatives and a meta-only control.
- Not measured: a column-trained head (T2, GPU). On measured pairs its room is small.

Cost and memory (anon peak of the job's scope against the prediction):
- label_audit: 0.73 GB / 24 CPU-s, against 0.6-1.0 GB. Run 1 was 7.8 GB.
- dedupe: 0.72 GB, against 7.4 GB in run 1.
- depositors: 0.47 GB / 153 CPU-s, against ≤ 2.5 GB. Run 1 was 24 GB.
- t1: 0.89 GB / 88 CPU-s, against 0.8 GB.

The defects that were fixed:
- full-table sorts, replaced by streamed per-row-group top-k;
- polars zero-copy results pinning row-group buffers;
- duckdb building its hash join on a gzip CSV it estimated at 42 rows;
- `casmi.cache.cached_values` joining against every cached key: +3.3 GB for 67k of the 20M metric keys, and OOM for
  1M of the 71M identities. It is now a streamed scan that binary-searches the wanted keys' sorted 64-bit hashes:
  +0.49 GB / 5.8 s, and +0.61 GB / 18 s for the identities case. A per-batch pyarrow `is_in` took 359 s on the
  identities. The fix is on branch `rethink`, and every `cached_values` caller benefits.

Re-run outputs are identical.

Decision: none for serving. Proposed order for the lead, by expected gain per compute:
1. a mixed-list replay of emitted writes (CPU);
2. a verifier readout on generated near rivals with held-out measured truths, by Tanimoto band, against a
   cross-library lookup; then Astra's row/row+column × raw/centred cross on the same candidates (GPU, needs
   approval);
3. the repair menu's natural recall, stratified by Tanimoto, before any editor fit.

Writing at current rates is worth about .01. +.02 needs about 2.7x the NP conditional RR, half of it from ordering
(`docs/history/rethink-2026-11-20.md` §2.5).

