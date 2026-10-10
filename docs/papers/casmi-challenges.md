# CASMI 2016 / 2017 / 2022 (+ 2026): Critical Assessment of Small Molecule Identification contests: design, winners and what they used

| | |
|---|---|
| Authors, venue, year | 2016: Schymanski, Ruttkies, Krauss, Brouard, Kind, Dührkop, Allen, Vaniya, Verdegem, Böcker, Rousu, Shen, Tsugawa, Sajed, Fiehn, Ghesquière, Neumann. "Critical Assessment of Small Molecule Identification 2016: automated methods", J Cheminform 9:22, 2017. 2017: organisers Nikolic, Shahaf, Schymanski, Neumann (contest web pages; no overview paper found). 2022: Fiehn lab, UC Davis (web pages; no paper found). 2026: Enveda Biosciences on Kaggle |
| Links | DOI 10.1186/s13321-017-0207-1 (PMC5368104) / http://www.casmi-contest.org/2017/ / https://fiehnlab.ucdavis.edu/casmi / http://www.casmi-contest.org/2026/ |
| Full text | [full/casmi2016.md](full/casmi2016.md) (the 2016 paper; Tables 2 and 6 hand-transcribed from images); [full/casmi2017.md](full/casmi2017.md) (contest web pages: rules, categories, challenge descriptions, results tables, plus a Böcker-lab news post; not a paper); [full/casmi2022.md](full/casmi2022.md) (Fiehn-lab contest, FAQ and results web pages, plus casmi-contest.org 2022/2026 index pages; not a paper) |
| Task | benchmark (blind contest) |
| Input → output | 2016/2017: MS/MS peak list (+ MS1, RT; candidate list in 2016 and 2017 Cat. 4) → scored candidate list. 2022: raw LC-MS/MS + target m/z and RT → single answer each for adduct, formula, class, 2D structure |

## Claim in one paragraph

The three contests evaluate identification under increasingly realistic conditions.

- **CASMI 2016:**
  - 208 challenges; ChemSpider candidate lists by ±5 ppm mass (mean 1114 candidates); in silico only (Cat. 2)
    or any metadata (Cat. 3).
  - Fingerprint-prediction machine learning (CSI:FingerID / CSI:IOKR) dominated Cat. 2: at best 70/208 top-1.
  - Metadata pushed Cat. 3 to 146/208 top-1 (MS-FINDER + MS/MS library search + DB lookup). A post-contest
    MetFrag+CFM+RT+references entry reached 163/208 top-1.
  - ChemSpider reference count alone gave 143/208 top-1, which shows how much "known unknowns" reward a
    popularity prior.
- **CASMI 2017:**
  - 243 natural-product challenges on Waters QTOF; no candidates except in Cat. 4 (PubChem by ±6 ppm over
    several adducts).
  - SIRIUS/CSI:FingerID ("kai") won Cats. 1, 2 and 4: Cat. 4 top-1 66/198 (33.3%), more than 6 times the best
    non-CSI method. "tkind1" (pseudonym; presumably Tobias Kind, unverified) won Cat. 3 with 91/238 top-1.
- **CASMI 2022:**
  - 500 LC-MS/MS targets absent from public spectral libraries, no candidate lists, single answers.
  - Best 2D-structure accuracy on the priority set was only about 25–26% for the full-coverage teams
    (Dührkop 57/222). Nikolic_KUCA reached 38% on 55 attempts.
- **CASMI 2026** is the Kaggle contest this repo targets.

## Method

This section describes how each contest was designed and how the winning entries worked.

**CASMI 2016 (full/casmi2016.md, Methods).**
- Data: Q Exactive Plus Orbitrap, ESI, stepped HCD 20/35/50; 22 mixes of standards.
- Challenges: 208 spectra of 188 substances, 127 [M+H]+ and 81 [M−H]−.
  - Challenges were the spectra with no MassBank match above 0.85 similarity.
  - Training set: 312 spectra (285 substances), identities given.
- Candidates:
  - Retrieved "from ChemSpider via MetFrag2.3 using the monoisotopic exact mass ±5 ppm of the correct
    candidate". Correct answer always present. **Not formula-restricted**: "often included different
    elemental formulas" (Team Vaniya).
  - Average list size 1114 (Team Dührkop perspective), or 1116 after stereo de-duplication (Team Verdegem).
  - The range is "one to over 8000".
- Categories:
  - Cat. 1: 18 natural-product challenges, any method; reported in a separate paper, not fetched.
  - Cat. 2: in silico fragmentation only. "The use of mass spectral library searching or additional information was not allowed"; the ML entries trained on GNPS, MassBank, METLIN and NIST data.
  - Cat. 3: full information (RT, libraries, reference counts, etc.).
- Evaluation:
  - Rank of the correct structure after collapsing stereoisomers by InChIKey first block, keeping the highest
    score.
  - Tied scores receive the average rank.
  - Winner: most per-challenge gold medals (best rank among entrants, even if that rank is 100).
  - Also reported: Top-1/3/10, mean/median rank, RRP, Formula 1 score (25, 18, 15, 12, 10, 8, 6, 4, 2, 1 for
    ranks 1–10) and Medal score.
- Winning methods:
  - **Brouard, CSI:IOKR_A** (Cat. 2 winner): SIRIUS 3.1.4 fragmentation trees; spectrum and tree kernels
    combined by ALIGNF multiple kernel learning; Input Output Kernel Regression into a fingerprint-kernel
    output space (about 6000 CDK properties). Trained on about 7300 positive and 816 negative spectra.
  - **Dührkop, CSI:FID** (2nd): CSI:FingerID 1.0.1 SVMs with Platt probabilities. Trees are computed for every
    candidate formula; trees scoring below 80% of the best are dropped. Candidates are scored against the
    predicted fingerprint of their own formula's tree. Trained on 7352 GNPS + MassBank spectra (4564
    compounds). **Positive mode only.**
  - **Vaniya, MS-FINDER** (3rd): rule-based hydrogen-rearrangement fragment annotation and bond-dissociation
    energy. No ML; intensities not used for scoring.
  - **Kind, MS-FINDER+MD** (Cat. 3 winner):
    - MS-FINDER 1.60 with a formula prior from large databases (top 5 formulas) and an internal structure
      database bonus.
    - MS/MS library search via the NIST MS Search GUI over **NIST**, MoNA, ReSpect and MassBank.
    - STOFF-IDENT cross-referencing.
  - **Allen, CFM_retrain+DB** (Cat. 3, 2nd): CFM-ID with a +10 DB_SCORE for each hit in **HMDB**, ChEBI,
    FooDB, DrugBank or a plant DB. CFM_retrain was trained on METLIN + **NIST 2014** MS/MS (positive mode).

**CASMI 2017 (full/casmi2017.md; web pages).**
- Data: 243 natural-product challenges on a Waters SYNAPT QTOF.
  - Challenges 1–45: individual compounds with metadata. Includes "unknown" unreported natural products or
    synthetic analogs with no PubChem/SciFinder hit as of 03/2017.
  - Challenges 46–243: MS^E data; 46–131 negative, 132–243 positive.
  - **No isotope patterns** (Böcker-lab post).
- Categories:
  - Cat. 1: 1–45, any approach.
  - Cat. 2: 1–243, in silico only, **no candidate lists**.
  - Cat. 3: 1–243, any information.
  - Cat. 4 (added 22/06/2017): 46–243 with fixed PubChem candidate lists, full and stereo-collapsed
    "nonredundant". Retrieved by 6 ppm accurate mass under [M+H]+, [M+Na]+, [M+NH4]+ (positive) or [M−H]−,
    [M+Cl]−, [M+FA−H]− (negative); "ion species are not specified".
- Evaluation: same stereo collapse and average-rank ties; ranked by **Formula 1 score**. Up to 3 submissions
  per approach, best one counts.
- Winner methods:
  - "kai", "kai_iso", "kai112" are SIRIUS/CSI:FingerID (Kai Dührkop, per the Böcker-lab post).
  - "IOKR..." entries are CSI:IOKR variants (same post).
  - The others ("tkind1", "yuanyue...", "metfrag", "SamuelB", "CStacey", "seeslab", "Rakesh") are pseudonyms
    whose abstracts were not fetched. "tkind" is presumably Tobias Kind (MS-FINDER) but **unverified**.

**CASMI 2022 (full/casmi2022.md; web pages).**
- Data: raw LC-MS/MS (mzML, optional .RAW/.MSP) in +ESI and −ESI with target m/z and RT for 500 compounds:
  250 priority and 250 bonus.
  - "Compounds are not included in public libraries" (spectral libraries; FAQ). They comprise metabolites and
    exposome chemicals.
  - Each challenge appears in one polarity only.
  - Acquisition used an inclusion list and 0.8 s dynamic exclusion (FAQ).
- **No candidate lists; one answer per challenge**, scored by exact first-block InChIKey match.
- Four tasks: adduct, formula, compound class (ClassyFire-keyed, "higher-order"), 2D structure. Partial
  participation was allowed.
- Participant methods are in a Google Drive folder; not fetched.

**CASMI 2026 (full/casmi2022.md, last section).**
- The casmi-contest.org/2026 index (news "Sept 15th, 2026") says it is organised by Enveda Biosciences on
  Kaggle ("Enveda CASMI 2026 - Molecule ID From Mass Spectra"), "$50,000 in Kaggle Awards Points &
  Medals". The rules and challenges pages return 404.
- Repo docs (docs/DESIGN.md, AGENTS.md): return at most 25 SMILES, scored by MRR@25 on tautomer-canonical
  connectivity, ignoring stereo. Candidates come from our own retrieval (PubChem, COCONUT, LOTUS) and
  structural edits; the repo docs do not mention organiser candidate lists.

## Data

- **2016:**
  - Challenges are authentic standards from 22 mixes. The paper says "the training set consisted of mostly
    environmentally relevant compounds" (Team Kind). In Kind's library search, "around 100 out of the 208"
    had no MS/MS information.
  - A 312-spectrum training set with identities was released.
  - NIST was used by CFM_retrain (NIST 2014) and by Kind's library search.
  - HMDB was used in Allen's DB_SCORE and is mentioned by MAGMa+ as an option.
  - CSI entries were trained on GNPS + MassBank; the paper does not say NIST for them.
- **2017:** natural products only (plant-derived, a few human-endogenous). The fetched pages describe no organiser training set.
- **2022:** metabolites + exposome chemicals. The fetched pages describe no training set. Solutions were released on Google Drive.
- **Forbidden-data note for us:** several historical winners relied on NIST and/or HMDB (Kind 2016, Allen
  2016). The SIRIUS/CSI:FingerID models after 2017 were trained with NIST 2017 (see
  sirius-csifingerid-cosmic.md).

## Results

**CASMI 2016 Table 2** (official). Candidate lists given (ChemSpider, ±5 ppm, not formula-restricted);
208 challenges; counts are numbers of challenges.

| Entry (Cat.) | Gold | Top 1 | Top 3 | Top 10 | Mean rank | Median rank | Formula 1 |
|---|---|---|---|---|---|---|---|
| Brouard CSI:IOKR_A (2, winner) | 86 | 62 | 93 | 118 | 127.34 | 5.2 | 2276 |
| Dührkop CSI:FID (2, 2nd; positive only) | 82 | 70 | 90 | 100 | 25.17 | 1 | 2156 |
| Vaniya MS-FINDER (2, 3rd) | 70 | 46 | 79 | 101 | 19.75 | 3 | 1867 |
| Allen CFM_orig (2) | 63 | 39 | 77 | 123 | 47.98 | 6 | 1957 |
| Verdegem MAGMa+ (2) | 44 | 24 | 59 | 105 | 70.79 | 9.8 | 1524 |
| Kind MS-FINDER+MD (3, winner) | 159 | 146 | 162 | 174 | 6.4 | 1 | 4011 |
| Allen CFM_retrain+DB (3, 2nd) | 156 | 120 | 160 | 182 | 13.72 | 1 | 3861 |

- Positive-mode top-1: CSI:FID 70/127 vs CSI:IOKR_A 53.
- Negative-mode top-1: MS-FINDER 14, CFM_orig 12, CSI:IOKR_A 9 (Table 2).
- Source inconsistency: Kind's Top 1 (neg) 59 plus Top 1 (pos) 47 does not equal 146. The text's
  "64 positive, 95 negative" gold split also conflicts with the table rows. Both are noted in
  full/casmi2016.md.
- Post-contest Cat. 2 (Table 3): CSI:IOKR_AR (retrained on CSI:FID's data) 78 top-1 and 131 top-10;
  MetFrag+CFM 41; MetFrag alone 24; MAGMa 21.
- Post-contest Cat. 3 (Table 4): MetFrag+CFM+RT+Refs 163 top-1 and 199 top-10; MetFrag+RT+Refs 162.
- Metadata alone (Table 5), top-1:
  - ChemSpider reference count: 143.
  - Lowest ChemSpider ID: 113.
  - MoNA library: 70.
  - Retention time: 1.
  - Equal-weight combination of 6 fragmenters: 82. With RT + Refs: 164.
- Leakage (Discussion):
  - CSI:FID_leaveout, with all challenge compounds removed from training: 36 positive top-1 vs 70.
  - Global leave-out over the 87 challenges in nobody's training set (Table 7): best top-1 CSI:IOKR_AR 16,
    CSI:FID_leaveout 13, MetFrag+CFM 13, CSI:FID 9.
- Library search on CSI's training data (Team Dührkop): 63 of 69 correct, with an average of 2.4 candidates;
  40 cases were "trivial".

**CASMI 2017** (results.shtml; F1 = Formula 1 score; Top = top-1 count):

| Category | Winner (pseudonym) | F1 | Top 1 | Top 10 | N | Runner-up |
|---|---|---|---|---|---|---|
| 1 (45 challenges, any method) | kai (SIRIUS/CSI:FingerID) | 469 | 11 | 28 | 45 | kai112 350 F1 / 12 top-1; CStacey 330 / 7 |
| 2 (243, in silico, no candidates) | kai_iso | 2775 | 77 | 147 | 243 | kai112 1373 / 38; yuanyuesimple 942 / 16 |
| 3 (243, full info) | tkind1 | 3707 | 91 | 193 | 238 | tkind2 1704 / 29; TsugawaYamamoto 1559 / 28 |
| 4 (198, PubChem candidates) | kai_iso | 2306 | 66 | 119 | 198 | kai112 55; IOKRtransferAvgScore 36; IOKR_TanimotoGaussian 33; yuanyuesimple 10; metfrag 7 |

- Cat. 4 extra, submitted after the deadline: IOKR_TanimotoGaussian_AvgScore 38 top-1 (would have ranked 3rd).
- Böcker-lab post: kai's 66/198 (33.3%) is "more than 6-fold" the best non-CSI:FingerID contestant
  (yuanyuesimple 10 in the table).
- The post attributes some losses to missing isotope patterns: "in many cases" the correct formula was not top-ranked, which excluded the correct structure (the post's assessment, not quantified). kai_iso had 4 misses in Cat. 2.

**CASMI 2022** (results page). Single answer; % correct of attempts. Priority set has 250 targets.

| Team | 2D structure, priority (correct/attempts) | 2D, bonus | Formula, priority | Adduct, priority |
|---|---|---|---|---|
| Dührkop | 57/222 (26%) | 64/219 (29%) | 208/222 (94%) | 207/222 (93%) |
| Nothias | 58/228 (25%) | 62/219 (28%) | 211/228 (93%) | 209/228 (92%) |
| Rutz | 58/228 (25%) | 62/219 (28%) | 208/228 (91%) | 162/228 (71%) |
| Nikolic_KUCA | 21/55 (38%) | n/a | 86/102 (84%) | 96/102 (94%) |
| Mehta | 32/156 (21%) | 7/33 (21%) | 117/156 (75%) | 133/156 (85%) |
| Xing | 37/246 (15%) | 31/246 (13%) | 184/246 (75%) | 187/246 (76%) |
| Tsugawa | 30/241 (12%) | n/a | 186/249 (75%) | 222/249 (89%) |

- Wei_MSKU best: 18/247 (7%).
- Hong (pub / pred and pub): 3/249 (1%).
- No ranking or winner is declared on the page. The full tables (including the class task) are in
  full/casmi2022.md.
- The team methods are not on the page. Dührkop (Jena) and Nothias/Rutz (Geneva) are known SIRIUS-ecosystem
  users, but the page does not state their methods.

## Limitations and caveats

- **Candidate setting differs from ours in every contest.**
  - 2016 and 2017 Cat. 4 used mass-window lists, not formula-restricted. Lists were ChemSpider in 2016 and
    PubChem over several adduct hypotheses in 2017, so formula and adduct inference was part of the task.
  - 2017 Cat. 2 and 2022 had no lists at all.
  - Top-1 counts are not directly comparable to our formula-known MRR@25.
- **Leakage was severe in 2016.** The best Cat. 2 numbers fall by about half when challenge compounds are
  removed from training (70 to 36 for CSI:FID positive mode). Only 87/208 challenges were in nobody's
  training set.
- **"Known unknowns" reward popularity priors.** In 2016, reference count alone (143 top-1) beat every
  in-silico method. That says more about the candidate source than about MS/MS interpretation.
- The gold-medal winner rule depends on who else entered. The paper itself notes MS-FINDER beat CFM for
  third place partly through this.
- Source gaps:
  - 2017 has only pseudonymous result tables. Abstracts were not fetched, so the methods behind tkind1,
    yuanyue* and the others are unverified.
  - 2022 has no paper. Methods are in an unfetched Google Drive folder, and the class task depends on an
    ad-hoc ClassyFire key.
  - 2016 Cat. 1 is reported in a separate paper, not fetched.
  - "Revisiting Five Years of CASMI Contests with EPA Identification Tools" (PMC7345619) was not fetched.
- The 2016 Table 2 has internal arithmetic inconsistencies for Kind's entry (noted above).

## Relevance to CASMI

- **CASMI 2022 is the closest precedent to 2026.** It had no candidate list, single structure answers,
  compounds absent from spectral libraries, and metabolites plus exposome chemicals.
  - The best teams (SIRIUS/CSI:FingerID-based, presumably) got about 26–29% 2D structures right with about
    93–95% correct formulas.
  - That is a rough prior for top-1 on library-novel compounds when candidate generation is open. With MRR@25
    and a known formula we should expect better, but the 2022 number is a sober baseline.
- **Fingerprint-prediction retrieval won every in-silico category 2016–2017.** CSI:FingerID and CSI:IOKR
  belong to the same family as our contrastive spectrum-molecule retrieval.
  - Fragmenter-style methods (MS-FINDER, CFM, MetFrag, MAGMa) were complementary: the equal-weight 6-fragmenter
    combination gave 82 top-1 vs 70 for the best single entry.
  - MetFrag+CFM was much better in negative mode (20 top-1 vs 9 for CSI:IOKR_A).
  - This supports our design: an inverse retrieval model plus a forward/fragment model plus a learned
    combiner. It also suggests checking negative-mode performance separately.
- **Metadata priors are large in "known unknown" settings.** Reference count alone gave 143/208 in 2016.
  - For us the analogue is a structure-prevalence prior: PubChem patent/literature counts, COCONUT/LOTUS
    membership. It is legal (PubChem, COCONUT and LOTUS are allowed) and could matter a lot if the hidden test
    molecules are mostly known compounds.
  - It hurts if the test emphasises novel or generated structures. 2017 deliberately included unreported
    natural-product analogs.
- **Leakage checks.** The 2016 global leave-out (87 challenges, best top-1 16) is a reminder to evaluate on
  structures absent from our 2.18M-spectrum training set. Ideally the evaluation should also be scaffold-novel.
- **Stereo and tautomers.** Every CASMI collapsed stereoisomers via the InChIKey first block. Our metric
  likewise ignores stereo, so time spent on stereo discrimination is wasted.
- **Natural products.** 2017 was all natural products on QTOF. Even with PubChem candidate lists the
  winner reached only 33% top-1, and non-CSI methods at most 5% (10/198). Natural-product candidate lists with
  many same-scaffold near-isomers are hard, which matches our experience with same-formula decoys.
- **Data rules.** Historic winning pipelines (Kind 2016: NIST library search; Allen: NIST 2014 training and
  HMDB prior; SIRIUS after 2017: NIST 2017 training) are not reproducible under our NIST/HMDB ban. Only
  their ideas transfer.
