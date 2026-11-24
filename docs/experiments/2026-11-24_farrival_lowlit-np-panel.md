---
date: 2026-11-24
line: farrival
arm: lowlit-np-panel
status: running
result: unknown
topics: dev-panels, eval-protocol, np-chemistry, catalogue-prior, shortcut-leakage, kaggle-serving
scratch: data/tmp/farrival_20261123/panel/
---

## 2026-11-24: lowlit-np-panel (farrival)

**Question (lead).** Dev np contains essentially no catalogued but obscure natural products: 2 lowlit_np truths,
both at rank 1 (`2026-11-24_farrival_deep-truth-spectral-demotion`). The board fit points at that stratum. Build a
held-out panel of labelled MS/MS whose truths pass the D1 mask:
- in PubChem with `pc_literature` <= 10;
- in COCONUT or LOTUS.

Constraints:
- leak-free against every training set of S1-P, omni, the ranker and the writer, by ik14 and by spectrum;
- deduplicated against the eval catalogues' truth lists;
- a few hundred queries, in genrank's npex_e2e hidden schema.

Report counts by source, instrument and adduct, offline .510 RR, and whether the truths are in our catalogue. If it
cannot be built leak-free from local data, say so with numbers and stop. No new downloads without the lead.

**Prior records.**
- `2026-11-24_kaggle_d1-rows-lowlit-np-board-probe`: the D1 mask; dev credit np .008, pub .227.
- Dev at .510 (genrank `data/tmp/lowlit_20261123/stratum.parquet`): pub lowlit_np RR .744 (458 queries, C2 .749),
  np non-lowlit .756.
- `2026-11-20_legacy_exact-510-replay-on-catalogue-present-casmi-2022-h1`: H1 (CASMI 2022, Q Exactive HF,
  catalogue-present) .370 [.307, .432].
- `casmi.data.library`: `panel_gnps_fresh` (Astra) found 6 GNPS standards new to the corpus. Local GNPS2 is almost
  entirely in the corpus or the serving library already.

**Predictions (before the build; the RR prediction stands before any scoring).**
1. Yield. Local labelled sources hold 50–300 lowlit_np structures that are absent from the corpus (274,194
   structures) and from both serving libraries. MoNA records outside the competition's MoNA subset and HMDB's own
   runs supply most of them. CASMI 2016/2017 and MassSpecGym add under 20, since they mostly derive from corpus
   sources. Below about 100, the panel is too small for "a few hundred" and I report that.
2. Instruments: Orbitrap and Q-TOF, with under 5% timsTOF. Adducts are [M+H]+ dominated (over .6).
3. Offline .510 RR: **.33 [.22, .45]** (the lead's prediction is about .45; dev np .75). The reasons are no
   measured series neighbour (low library coverage), a catalogue prior that disfavours obscure structures, and the
   instrument shift H1 shows (.37 on better-studied truths).
4. Catalogue: at least .95 of truths are in the retrieval database (PubChem, COCONUT and LOTUS are its sources and
   the mask requires one of them). At least .80 are listed in W1's top 500.

**Cost.** CPU only. A structure-only pass streams the local sources: the MoNA export (9.4 GB unzipped, streamed,
InChIKey lines only), GNPS2 mgf SMILES (4.3 GB), MassBank JSON, HMDB, MassSpecGym and CASMI. It filters
`data/db/structures.parquet` (2.6 GB, streamed, 3 columns) by ik14. Predicted peak under 3 GB, declared 4 GB, at
most 4 threads.

**Built (before any scoring).** Scripts are in the scratch dir. Each ran through cpujob; `cpujob_retry.sh` resubmits
only when mlqd is unreachable.

1. `records.py` reads the metadata of 3,773,799 local records:
   - MoNA 1,317,264;
   - GNPS2 2,085,974 (GNPS-NIST14-MATCHES not read);
   - MassBank 139,006;
   - MassSpecGym 231,104;
   - CASMI 2016/2017 451.

   HMDB is not read: its records are copies of these or its own triple-quad runs.
2. `mask.py`: ik14 from SMILES for GNPS (262,488 SMILES, 164 unkeyable). The D1 mask comes from
   `data/db/structures.parquet`: 12,284 lowlit_np structures across 216,023 records.
3. Not in the corpus, the serving library or the GNPS serving library: 589 structures.
4. High-resolution LC MS2, not NIST, not in silico: 194.
5. Ten hidden adducts and precursor within 10 ppm of the DB mass: 177.
6. GNPS library admission (`casmi.data.gnps.LIBRARIES`): REFRAME is refused (provenance unclear). The synthesis
   libraries are dropped (computed, isomer-ambiguous labels on reaction mixtures), as is GNPS quality 4. One
   CASMI 2016/2017 truth is dropped. That leaves 128.
7. `exclusions.py`, the audit (`audit.parquet`, `exclusions.json`), on the 128:

   | set | structures hit |
   |---|---|
   | corpus (S1-P, omni, ranker and writer training; dev eval truths) | 0 |
   | serving library (corpus + massbank_ext) | 0 |
   | GNPS serving library (gnps_ext, multiplex), by accession and ik14 | 0 |
   | structure-only training negatives (decoys, foreign, generated, generated_far, hard, mined, switch1) | 18 |
   | eval lists (eval v1, H1, gnps_fresh, enveda_ext, bench series-guard held corpus, CASMI 2016/2017) | 1 |
   | Morgan twin of a corpus structure (Tanimoto 1 under another key) | 4 |

   A panel accession found in the serving library: 0. Panel: 108 structures.
8. `build_panel.py`: the GNPS rows come from `casmi.data.gnps.read_release` on the candidate libraries; its
   admissibility drops 1 more (VPNRLNAIVJHRND). MassSpecGym-only structures are built from its tsv. The mount is
   `lowlit_e2e/`: `test.parquet` in the visible schema, `sample_submission.csv` and `labels.parquet`, with ids
   `l_` + sha256[:8], as `stress_sets.as_test`.

*The panel (`panel_summary.json`).*

| | |
|---|---|
| molecules / spectra | 107 / 357 (3.34 per molecule; the hidden placeholder has 3.03) |
| source (molecules) | GNPS2 admitted libraries 75, MassSpecGym only 32 |
| instrument (molecules) | Orbitrap/FT 70, QTOF/TOF 36, both 1; timsTOF 0 |
| adduct (spectra) | [M+H]+ 172, [M+Na]+ 115, [M-H]- 63, [M+K]+ 3, [M+NH4]+ 2, [M+Cl]- 2 |
| mode (spectra) | positive 292, negative 65 |
| precursor m/z p10/p50/p90 | 345 / 498 / 676 (np-ex 223 / 388 / 677) |
| collision energy | unknown on all 357 (GNPS records carry none; MassSpecGym's are not in eV) |
| catalogue | in COCONUT 107, in LOTUS 61; pc_literature 0 for 24, median 2 |
| in the kernel's structure DB (`data/kaggle/assets/data/db/structures.parquet`) | 107 of 107 |
| in the kernel's corpus (analogs and library lookups) | 0 of 107 |
| NPClassifier pathway | polyketides 36, alkaloids 27, shikimates and phenylpropanoids 19, terpenoids 14 |
| nearest-corpus Morgan Tanimoto p10/p25/p50/p75/p90 | .45 / .57 / .67 / .76 / .83 (dev np median .80) |

*Shortfalls against the brief.*
- 107 is below "a few hundred". Local data cannot do better under the leak rules: after the corpus and serving
  exclusions, 589 lowlit_np structures remain. 395 of them are lost to non-MS/MS or low resolution (354 MassBank
  EI-B GC spectra), and the rest to admissibility and the audit.
- Expanding it means new data (for example, GNPS libraries released after 2026-11-20, or MoNA records not
  exported locally). That needs the lead.

*Caveats on the panel.*
- **MassSpecGym-only provenance.** The 32 MassSpecGym-only structures came from a source MSG does not name per
  record. Some may come from libraries `casmi.data.gnps` refuses. The GNPS-only sub-panel (75) is the clean
  headline; the full 107 is reported beside it.
- **Collision energy.** CE is unknown on every spectrum, while the hidden set's CE is eV. The kernel passes a null
  CE through as the corpus's unknown-CE GNPS spectra do.
- **Instrument.** Orbitrap and Q-TOF, with no timsTOF. That is a known instrument shift from the hidden set (as H1).
- **Unlabelled pretraining.** Any unlabelled-spectrum pretraining (GeMS) is unused in `src` (grep). An unlabelled
  copy of a panel spectrum in such data would carry no label in any case.

**RR prediction stands (registered above, before scoring):** .510 RR .33 [.22, .45] on the panel, against the
lead's about .45 and dev np's .75.

**State at the night suspend (2026-11-24); nothing has been scored.**
- Approved by the lead, gated on the build red-team passing: the red-team was still running at suspend, with no
  verdict, so rerun it on resume. genrank confirmed after the suspend notice that the DUMP=1 frame suffices. It
  needs the `sub` table, stage2_score, the qid -> molecule_id map and labels.parquet, and nothing from stage 1 or
  the guided ranker; the fusion comes from work/writer/ if kept.
- The run, kaggle's exact npex-510 setup, one per part (TIME_LIMIT 30m; 40 molecules took about 35 min on a T4, so
  the panel is split into 4 parts of 26-27 molecules, `lowlit_e2e_p{1..4}`):
  ```
  cd R && KERNEL=$PWD/data/tmp/kaggle_d1/kernel/casmi_w1_writer.py MEM=13G VRAM=15 NO_RECEIPT=1 TIME_LIMIT=30m DUMP=1 \
    scripts/kaggle/local_e2e.sh $PWD/data/tmp/kaggle_stress/lowlit-510-pK $PWD/data/tmp/farrival_20261123/panel/lowlit_e2e_pK \
    $PWD/data/kaggle/casmi-overlay-v10-guided $PWD/data/kaggle/assets $PWD/data/kaggle/casmi-writer-c2-insert \
    > $PWD/data/tmp/kaggle_stress/lowlit-510-pK.log 2>&1
  ```
  Run it from a plain shell (run_in_background), with no probe, casmi-torch or casmi-torch-site, and without
  E2E_SPLIT, CPUS, WARM or the rerun flag. kaggle cleaned casmi-writer-c2-insert's stale caches before the suspend.
- DUMP=1 fires on .510's stage 2: `submit.py:307 predict(ranker_s2, sub)`, and casmi_e2e_dump wraps
  `casmi.submit.predict` when the booster directory is named ranker_s2. It writes `stage2/*.parquet`, the full
  feature frame with qid, ik14 and stage2_score, which is what genrank needs for the arm_full and arm_noPRIOR rescore.
- Score with genrank's `data/tmp/zero_20261123/e2e_score.py` logic: scorer key, RR@25 against
  `lowlit_e2e/labels.parquet` (molecule_id, inchikey14, smiles). Report:
  - the GNPS-75 headline and the 107 beside it;
  - RR by instrument (Orbitrap, QTOF) and by adduct (protonated or not);
  - rank depth: 1, 2-25, 26-500, cut;
  - then the spectral split (truth low against rivals inflated, `../spectral/analyse.py`, adapted to the dump's
    frame), which the lead now names as the main read.
- Scratch: `data/tmp/farrival_20261123/panel/`; the scripts are records.py, mask.py, exclusions.py, build_panel.py and
  summary.py, with cpujob_retry.sh as the wrapper.
