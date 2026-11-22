---
date: 2026-11-20
line: legacy
arm: gnps-ext-gnps-libraries-as-a-library-extension-not-adopted
status: completed
result: GNPS library extension not adopted: W1 rescore t minus cp +.0022 (90% CI -.0009..+.0054), library channel +.00001, analog +.0022, 89% from one NP C3 query (+.0003 without); 0 eval truths gain references
topics: library-matching, data-sources, analogs
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11199 at b2b89c7b
---
### gnps-ext: GNPS libraries (MULTIPLEX-SYNTHESIS first) as a library extension: not adopted, near-zero (2026-11-20, agent; `data/tmp/gnps_ext_20261120/` NOTES.md, `census/census.json`, `match/match.json`, `harm/marginal.parquet`, `rescore/rescore.json`, `rescore/per_query_rr.parquet`)

Question: what GNPS's open libraries add to the reference library and to W1's score, and on which hidden-set
evidence. Census of 98 GNPS MGF exports (`data/raw/gnps2`, 2,091,737 records): admitted GNPS direct contributions
(CC0), GNPS-NIST14-MATCHES (explicitly allowed), MULTIPLEX-SYNTHESIS ALL 1-6 and SYNTHESIS-CARNITINES; refused
propagated/MassQL/suspect/Dereplicator labels, REFRAME, vendor (SCIEX, SUMNER), libraries read elsewhere
(MassBank, MoNA, HMDB) and those with an unverified licence (CASMI, RESPECT, BMDMS-NP, BIRMINGHAM); MULTIPLEX
FILTERED 1-4 refused as a re-release (270,082 of 271,019 spectra copy an ALL spectrum of their key). Exclusion of
eval truths by metric key (mol id, `eval_library`) and by acquisition copy (`casmi.data.mirrors`), never by record.
- Content: MULTIPLEX ALL 492,376 spectra, 143,327 keys, 140,017 new to the library, 92.5% of them absent from the
  structure store; 0 copies of library rows; 83% of its records copy another of its records under another key (one
  measurement filed under a median 6 isomer labels; labels are m/z matches to in-silico reaction products). The 59
  other admitted libraries: 94% copies of corpus rows (pluskal_ms2 310k, gnps 153k); 165 independently referenced
  new keys; their 29 added spectra of 1-3 peaks all repeat a corpus row's peaks under another label.
- (a) Eval truths gaining a first reference: 0 on np-ex, pub, e180 (eval truths are library structures by
  construction; 238 np / 1,095 pub / 1 e180 truths have GNPS records, all of keys the library has).
- (c) Truths that become listed: 0 (no eval truth is a GNPS-new key; np-ex 0/250, 95% bound ~1.2% of hidden truths).
- (b) RR change, exact (`scripts/rescore.py`): W1's Stage-2 boosters out of fold on its shortlist (top 500 of Stage
  1, 1,371,319 rows, 2,749 queries), library and analog features recomputed on `data/library_gnps` with the GNPS
  rows masked (cp) and present (t), every other score as stored; eval masks as served. Harness: the stored inputs
  reproduce W1 on 2,748 of 2,749 queries (headline .54148 vs .54149; qid 773 off by a constant .008, undiagnosed).
  t - cp headline +.0022 (90% CI -.0009 to +.0054, p_better .84): library features +.00001 (651 rows join the
  library through GNPS structures), analog features +.0022. Changed queries np 5 (4 up), pub 75 (38 up), e180 2
  (down); headline share np +.0016 (n 250, n_eff 61), pub +.0006 (n 1,500, n_eff 258). One np C3 query (rank 3 to 2,
  importance weight .0115, new MULTIPLEX analogs at sim .70) carries 89%; without it +.0003. 2,087 of 2,097 new
  analog entries are MULTIPLEX, often several isomer labels at one similarity. Recompute drift without GNPS (cp -
  c0, the analog index generation): +.0014. An earlier calibrated estimate (`harm.py`, W1's served library rows by
  (class, DB, sim bin)) priced the raised rows at -.0004 to -.0008; the exact score shows no such harm.
  Library match (`library_match.py`): GNPS gives the best library match above .5 on np C1/C2/C3 0 / 2 / 1, pub
  2 / 3 / 6 (pub C1's 2: the truth's own records), e180 C2/C3 1 / 1; every C2/C3 one a MULTIPLEX structure, none the
  truth. Unmeasured: Stage 1 (fixed shortlist), library-only rows a GNPS structure would add (priced 0: every served one
  below sim .8 costs 0), seed generation. Zero-event cells bound by the rule of three at about -.001 to -.0015.
- Reading: the library channel is 0. The analog channel is a positive point estimate resolved by one query; expected
  LB effect through W1 about +.001 (range -.002 to +.004), below one public-LB molecule (~.008). No evidence of a
  hidden benefit through references (0/250 np-ex truths are GNPS keys). Public notebooks: the MULTIPLEX overlay never
  moved a public score by itself. Not adopted; adopting for the analog index needs the Kaggle index rebuilt (+17%
  spectra) and a Stage-1 rescore first. MULTIPLEX's open value is as references and training data for unlisted
  conjugates (136k measured DB-absent structures) under isomer-set labels; untested.
- Built and kept: `data/library_gnps/` (373,086 added spectra, 135,994 new structures, 3.5 GB; `docs/data.md`) for
  panel evaluation; delete when no issuer evaluates against it. Panel exclusion: `library.panel_withheld` binds
  Astra's frozen `data/splits/panel_gnps_fresh.parquet` (6 spectra, 2 keys); both keys turn out to be relabels of
  corpus pluskal_ms2 spectra (2-3 peaks, below the copy rule's N_MIN, so the census flag missed them), withheld at
  n_min 1.
- Fixed on the way: `cache.cached_values` hashed the whole cache per lookup (12.5 -> 1.8 GB anon, 46 -> 25 CPU-s for
  244k of 71M identities); `corpus.identities` chose representatives in row order (mass, hence the precursor filter,
  varied between identical runs); `library_build.duplicates` materialised all pairs; `build_structures` recomputed
  cached RDKit values (the HMDB entry's open defect); `cached_values` could return a key once per part holding it.
  Build: 333 CPU-s, 146 s, anon 8.7 GiB (predicted ~7; ~4 GiB above need, open). Costs: census 6,487 CPU-s (metric
  keys of 243,664 SMILES at ~26 ms, now cached), match 82, harm 18, rescore ~4,100 CPU-s (predicted 1,330: the
  analog search of 3,101 queries, unprofiled, under a load average of ~170), anon peak 5.1 GiB.

