---
date: 2026-11-19
line: legacy
arm: mirror-audit-acquisition-copies-in-w1-s-training-and
status: completed
result: library copies do not leak into served W1: offline inflation ~+.001 headline (pub C1 +.011); real defect is the lib_sim >= .93 exclusion, est. LB cost ~.0003; no W1 retrain; 13.1% of library rows have a copy
topics: shortcut-leakage, library-matching, data-sources
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11974 at b2b89c7b
---
### mirror-audit: acquisition copies in W1's training and evaluation (2026-11-19, completed; CPU only; `data/tmp/mirror_20261120/NOTES.md`)

Question: c2-rank found that libraries mirror each other's records (its C1 self-cosine fell from 1.000 to .90-.98
without copies). Do copies of a query's own spectra leak into the served pipeline (W1) and its eval, and what does
that cost on the LB? Predictions were written before each run (NOTES.md). Not submitted.
Exclusion sites (code read): the split withholds C1 query spectra (full lists) plus `c1_mirrors` (same mol and mode,
entropy similarity >= .95) in `train_excluded_spectra`, and C2/C3/validation mols in `train_excluded_mols`;
`eval_library` reapplies both for library_k and the analog index (analogs drop only the own mol of C2/C3). The inverse,
forward and e2s trainers read the same two files. Every other site excludes by mol_id or key, except novel_z's
`SPECTRAL_TWIN` (cosine .99, precursor .01 Da, peaks .01 Da, equal count), which misses MS-DIAL copies whose
precursor was recomputed. Serving excludes nothing, which is correct.
Copy map: `casmi.data.mirrors` -> `data/library/mirrors` (docs/data.md). The rule is n >= 4 peaks, equal count,
sorted m/z within 1 mDa, intensity cosine >= .99, same mode and precursor within 1.5 Da; it was fixed from a pair
survey. It gives 207,443 pairs; 286,543 of 2,187,858 rows (13.1%) have a copy. Share of a library's rows with a copy
in another library: msdial .65, mona .60, massbank .37, gnps .29, riken .11, spectraverse .05, pluskal .04,
massbank_ext .01, enveda-180 0, enveda-np-examples 0. The build took 3.8 CPU-s with anon peak 0.54 GiB.
Observations (`scripts/mirror/{eval_copies,c1_classes,c1_rescore,c1_probe}.py`):
- The served masks keep 0 exact same-mol copies for any query, and np queries have no copy anywhere. pub queries with
  a copy of an own spectrum somewhere: C1 56/136, C2 184/779, C3 158/585. All of these are removed.
- `c1_mirrors` removed 852 pub rows: 466 exact copies, 303 processed copies and 83 others. Restoring the 83 changes
  no RR.
- Processed copies are subset copies: every peak of the smaller spectrum (>= 8 peaks) lies within 1 mDa of the
  larger's, and the matched intensities have cosine >= .99. At 4-7 peaks the test is not specific: it matches np
  queries, whose spectra have no copies. The served mask keeps 98 such rows on 31 pub C1 queries (np 0).
  Excluding them moves pub C1 expected RR from .772 to .761 (non-NP from .737 to .715; np .920 in every arm), so the
  inflation is .011 on pub C1 and about .001 on the headline. Every C1 truth stays within the Stage-1 top 500
  (maximum rank 170).
- Truncation: the split's mirror rule thresholds the library feature's own similarity, so no eval truth has
  lib_sim_max >= .95 (max .944), while 90 non-truth rows do. Probe: W1's out-of-fold Stage 2 with the truths'
  features set to v.
  - All three library features at v: pub rises from .774 (v = .5) to .826 (v = .9) and falls to .755 at v >= .97.
    np: .939 at .8-.93, .889 at v >= .97.
  - lib_sim_max alone: pub .782 at .9, .754 at .93, .738 at v >= .97; np .927 to .895.
  - lib_sim_mean alone is monotone. lib_frag_max alone falls by .01 above .95.
  - From v = .93 to 1.0, 24/136 pub queries lose RR and none gain.
  - The analog features are not truncated: they use a different similarity, and truths reach ana_max 1.0.
  - Record-ID exclusion (record_only) puts 54 truths near 1 and scores .762, below served: it triggers the penalty.
- Test incidence, with np-examples (the test instrument) against public references for the same mol and mode, all
  spectra: 249/250 molecules have a reference. Per-molecule maximum entropy similarity: median .861, >= .93 for 15
  (6%), >= .95 for 1 (0.4%), max .968. No np-examples molecule has an enveda-180 spectrum.
- C1 class: the split's C1 rule (`libs >= 2`) accepts a copy as the second library. 16/136 pub C1 queries have no
  same-mol spectrum outside the query library except copies of their own records, so they are C2 in fact (np 0/40).
  Their served RR is .685, against .786 for the rest.
- Other-label copies: 25 copy pairs on 12 queries (pub C2 6, pub C3 5, e180 C3 1) carry another mol_id. None
  shares the metric key and 16 share the formula, so a library labelled an isomer. The served masks keep them for 10
  queries. They are pessimistic offline and absent at test.
- Not measured: the kept processed copies are in the inverse, forward and e2s training sets under the truth label.
  For 38 pub C1 queries (min-4 rule) served RR is .859 against .739 for the rest, but that comparison is confounded
  by better-studied compounds. Headline bound: .16 x .5 x 31/136 x Δ, at most about .002.
  Also not measured: 16 pairs on 8 pub C1 queries where every peak lies within 0.2 mDa but matched cosine is
  .82-.99 (re-merged data). No rule here catches them.
- Costs: eval_copies 5.3 CPU-s with anon 1.2 GiB; c1_classes 5.8 CPU-s, 0.92 GiB; probes 66 and 218 CPU-s, ≤ 1.0 GiB.
  c1_rescore took 362 CPU-s with anon 5.65 GiB against a prediction under 2. The 11.1 GiB of the first run was
  `casmi.rank.read_rows`, now fixed. The remaining excess is not diagnosed (likely analog_features over the 2.7M C1
  pool rows).
Interpretation: copies do not leak into W1's served score. Offline inflation from them is about +.001 on the headline
(pub C1 +.011), roughly cancelled by the 16 copy-only "C1" queries, which deflate C1. The real defect is the
similarity-threshold exclusion, which taught W1 to demote a truth whose reference matches at >= .93. Its expected LB
cost is about .16 x .06 x .03 + .16 x .004 x .05, about .0003 (range 0 to .001), because test-instrument spectra
rarely match a public reference that closely. A retrained W1 would recover at most the flattening: an honest rule
leaves about 12 truths against about 90 non-truths at >= .95, and the same penalty correctly demotes C2/C3 isomers.
Decision (2026-11-19): do not retrain W1 for this. At the next split rebuild:
- withhold by copy group (`Mirrors.copies` on every query's full lists, all mols) plus processed copies, instead of
  the entropy threshold;
- require an independent reference for C1;
- rebuild `train_excluded_spectra`, library_k, analogs_k and the analog index, and retrain the consumers on them.
For any model that attends over the spectral library (the e2s target), apply the copy-group exclusion to its
training, references and donors from the start: self-retrieval of a query's copy is the failure c2-rank measured.
Open: processed copies are not in the store, so it needs a subset index (the per-query test here covers only
same-mol rows), and the rescore's memory excess is not explained.

