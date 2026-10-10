# CASMI 2017 (Critical Assessment of Small Molecule Identification, fifth round): contest pages and results

Source: the official contest web pages at http://www.casmi-contest.org/2017/ , fetched 2026-10-09:
index.shtml, rules.shtml, rules-categories.shtml, rules-submit_evaluate.shtml, challenges.shtml,
challenges_1-45.shtml, challenges_46-243.shtml, results.shtml, results-cat4extra.shtml. Text below is copied
from those pages (navigation, news ticker and mailing-list boilerplate removed); participant summary tables
are converted from the HTML tables. Per-challenge rank tables and the participants' submission abstracts are
not reproduced (abstracts were not found at a fetchable URL). No peer-reviewed overview paper of CASMI 2017
was found; the SIRIUS 4 paper (see full/sirius4.md) and a Böcker-lab news post (quoted at the end) comment on
the results.

## Overview (index.shtml)

The experimental and computational mass spectrometry communities are invited to participate in the fifth round
of an open contest on the identification of small molecules from mass spectrometry data.

This year the contest will test the applicability of MS and MS/MS on natural products chemistry
identifications. With 45 (Category 1) and up to 243 (Categories 2&3) natural products challenges - including
a few tricky ones - there's something for everyone!

CASMI 2017 is organised by Dr. Dejan Nikolic (University of Illinois at Chicago, USA), Dr. Nir Shahaf
(Weizmann Institute of Science, Israel), Dr. Emma Schymanski (Eawag, Switzerland) and Dr. Steffen Neumann
(IPB Halle, Germany).

News items (dates as on the page): rules and challenges public April 26th, 2017; challenges 29, 42, 71, 89,
105, 106 and 144 improved May 22nd, 2017; "We added the Category 4 on a subset of the data files." June 22nd,
2017; intensities in the TSV archive for challenges 046-243 fixed July 09th, 2017; preliminary results Aug
23rd, 2017; "Update for Challenge 15 available, but will not count in evaluation." Sept 8th, 2017; solutions
Oct 30th, 2017; results Oct 31st, 2017.

## Contest rules (rules.shtml)

The goal of the participants is to determine the correct molecular structure, based on the data provided by
the contest organisers. Spectral data will be available as peak lists in MGF and TSV formats. For challenges
1-45, additional metadata is available in CSV format. The contest has four categories this year, with
different aims and restrictions on the information available and allowed to be used. In each category the
performance of different approaches can be compared.

[...] This year, we will introduce a two-stage submission procedure, inspired by the Dream challenges: Teams
send in an initial submission, which will undergo the CASMI evaluation. We will resolve any technical issues
in the submissions with participants, and publish a summarised and pseudonymised leaderboard showing the
current overall performance, where only participants know their own pseudonym. It is possible to send
incomplete submissions, although then the summary will not resemble the real potential of the approach on
the full contest dataset. All participants can update their submissions for the final deadline.

Participants can enter a maximum of three submissions per approach and category, if they wish to assess the
influence of different strategies on the outcomes. Only the best submission will count for declaration of the
winners and followup ranking. The rationale behind the different submissions must be detailed clearly in the
abstract.

## Contest categories (rules-categories.shtml)

In all categories, the goal is to determine the correct molecular structure (connectivity) determined by
matching the first block of the InChIKey between the submissions and the correct solutions.

**Category 1: Best Structure Identification on Natural Products.** The challenges for Category 1 are
plant-derived compounds and a few that are endogenous to humans. Due to often unique distribution of some of
the compounds, only limited metadata on the compounds' origin are provided (see the page on challenges 1-45
data). We provide the MS, MS/MS and additional data, which may include sample background, experimental
factors and retention information in some cases. Any external information can be used by the participants.
Whether you use this information or not is up to you. [...] All kinds of approaches, including manual,
semi-automatic and automatic are allowed and encouraged!

**Category 2: Best Automatic Structural Identification - In Silico Fragmentation Only.** Category 2 consists
of all Challenges 1-243 measured in two different analytical labs. Based on the MS/MS data (and for
Challenges 1-45 optionally also the MS data), the goal is to determine the correct molecular structure using
in silico fragmentation techniques alone (i.e. neither retention time, nor spectral library lookup nor
additional metadata should be considered). Mass spectral libraries can only be used for training of
prediction models, but not to solve the challenge by querying with the peaklist against the library. The aim
of this category is to compare different fragmentation approaches, ranging from combinatorial, to
rule-based, to simulations; the number of challenges means this is aimed specifically at automatic
approaches. The abstract should describe the computational method, including the parameters used for the
submission.

**Category 3: Best Automatic Structural Identification - Full Information.** This category uses the same
data files as for Category 2, but in Category 3 any form of additional information can be used (retention
time information, mass spectral libraries, patents, reference count, ...). This allows to demonstrate
whether/how much additional information can improve the results of the unknown annotation. The approach(es)
used should be well documented in the abstract submitted with the results file.

Update 22/06/2017: We have been asked by several participants to provide candidate structures. These are
provided in a new category, Category 4. Categories 2 and 3 are designed to evaluate a broader piece of the
"identification puzzle"; Category 4 evaluates how different methods rank relative to one another on
consistent candidates. We encourage participants to consider submitting to multiple categories.

**Category 4: Best Automatic Candidate Ranking.** This category uses a subset of the data files in
Categories 2 and 3, Challenges 46-243. Two fixed candidate lists (full and nonredundant InChIkey block 1
filtered) are provided for each challenge. They are stored as InChI or SMILES, packed as ZIP files, and
available from the challenge data page. The evaluation logic is the same as for the other categories. Since
we will apply the InChIKey block1 filter on the submissions, participants can choose whether to use the
pre-filtered candidate set with one (arbitrarily chosen) stereo configuration per 2D structure, or the full
candidate set with all stereo isomers retrieved from PubChem. If your method gives identical scores to
different stereoisomers, the pre-filtered candidates will be more efficient and result in the same
evaluation.

## Submission and evaluation (rules-submit_evaluate.shtml)

[Submission format paragraph abridged: one abstract file per submission plus, per challenge, a
tab-separated file whose first column is a standard InChI or SMILES and whose second column is a
non-negative score, higher = better.]

**Evaluation and declaration of winners.** To be considered, your submissions will have to pass the automatic
evaluation without manual intervention. The evaluation pipeline filters and remove all stereo-isomers, i.e. we
will calculate the InChIkey for each submission, and for all compounds with identical InChIkey first block,
only retain the one with the highest score for the following ranking.

For each unknown, the absolute rank of the correct solution (ordered by score) will be determined and, if
the score is equal among several candidates, the average rank over all these candidates will be used. This
year, we will use the "Formula 1 Score", based on the method used in Formula 1 racing, which is the sum of
the Top 1 to 10 ranks of the correct candidates weighted by the points 25 (Top1), 18, 15, 12, 10, 8, 6, 4, 2
and 1 for correct solution ranked 10th. See also the CASMI 2016 paper.

## Challenges (challenges.shtml, challenges_1-45.shtml, challenges_46-243.shtml)

CASMI 2017 will focus on testing current mass spectrometric approaches for identification of natural
products. This year, CASMI will again have 3 categories based on (subsets of the) 243 challenges. These are:
Category 1 Manual approaches: Challenges 1-45; Category 2 Automated approaches (spectral data only):
Challenges 1-243; Category 3 Automated approaches (all metadata in): Challenges 1-243.

### Challenges 1-45 (Categories 1, 2 and 3)

Most of these challenges are plant-derived compounds and a few that are endogenous to humans. Note that some
of these compounds may be charged in their natural state! Due to often unique distribution of some of the
compounds, only limited metadata on the compounds' origin are provided.

There are a few "unknown" compounds, i.e. structure search in e.g. PubChem or the SciFinder database results
in no hits (as of 03/2017). The compounds are either unreported natural products (NP) or synthetic analogs of
known natural products. The main idea behind inclusion of this subset is to test the ability of current
approaches to identify structural analogs of known natural products. Thus, the structural modifications of
known compounds are those that either occur or could conceivably occur in nature.

Update 20170522: We have fixed MS1 data for challenges 29 and 42. Update 20170908: We have fixed MS2 data for
challenge 15, but due to the late timing will not count Challenge-15 in the evaluation.

Analytical conditions: All challenge data were acquired on a Waters SYNAPT quadrupole/time-of-flight mass
spectrometer using electrospray ionization. Typical mass accuracy is ≤10 ppm in the MS mode and ~10 ppm or 2.0
mDa in the MS/MS mode. Some low intensity ions may have accuracies outside of these limits. Most compounds were
analysed using a generic LC method (Method A). Challenges analysed with different methods are indicated; the
corresponding methods are listed below. The flow rate was always 0.2 mL/min. Challenge 28 was measured via
direct infusion. Details (including some background information, mode, collision energies, method and
retention times) are given in the summary below.

| ChalNo | Description | Method | RT | ESI.Mode | CollisionEnergy.eV. | MS_files | MSMS_files |
|---|---|---|---|---|---|---|---|
| 1 | Plant-derived | A | 13.80 | Pos | 15 | challenge-001-ms.txt | challenge-001-msms.txt |
| 2 | Isolated from the Fabaceae family | A | 19.30 | Pos | 20 | challenge-002-ms.txt | challenge-002-msms.txt |
| 3 | Plant-derived | B | 13.30 | Pos | 15 | challenge-003-ms.txt | challenge-003-msms.txt |
| 4 | Common natural product | A | 12.70 | Pos | 25 | challenge-004-ms.txt | challenge-004-msms.txt |
| 5 | Common natural product | A | 11.90 | Pos | 25 | challenge-005-ms.txt | challenge-005-msms.txt |
| 6 | Common natural product | A | 13.10 | Pos | 30 | challenge-006-ms.txt | challenge-006-msms.txt |
| 7 | Common natural product | A | 14.10 | Pos | 30 | challenge-007-ms.txt | challenge-007-msms.txt |
| 8 | Plant-derived | A | 13.60 | Pos | 20 | challenge-008-ms.txt | challenge-008-msms.txt |
| 9 | Isolated from the Fabaceae family | A | 18.90 | Neg | 25 | challenge-009-ms.txt | challenge-009-msms.txt |
| 10 | Plant-derived | A | 1.80 | Pos | 15 | challenge-010-ms.txt | challenge-010-msms.txt |
| 11 | Found in several plant species | C | 9.84 | Pos | 6-50 ramp | challenge-011-ms.txt | challenge-011-msms.txt |
| 12 | Plant-derived | A | 5.80 | Pos | 25 | challenge-012-ms.txt | challenge-012-msms.txt |
| 13 | Relatively common NP isolated from many plants | A | 12.40 | Pos | 25 | challenge-013-ms.txt | challenge-013-msms.txt |
| 14 | Relatively common plant-derived compound | A | 12.20 | Neg | 25 | challenge-014-ms.txt | challenge-014-msms.txt |
| 15 | Relatively common plant-derived compound | A | 13.60 | Neg | 25 | challenge-015-ms.txt | challenge-015-msms.txt |
| 16 | Isolated from hops | A | 14.90 | Pos | 15 | challenge-016-ms.txt | challenge-016-msms.txt |
| 17 | Isolated from multiple plant species | D | 5.10 | Neg | 15 | challenge-017-ms.txt | challenge-017-msms.txt |
| 18 | Isolated from Ferula species | E | 11.60 | Pos | 15 | challenge-018-ms.txt | challenge-018-msms.txt |
| 19 | Found in human fluids | A | 1.80 | Pos | 15 | challenge-019-ms.txt | challenge-019-msms.txt |
| 20 | Plant-derived | A | 5.80 | Pos | 25 | challenge-020-ms.txt | challenge-020-msms.txt |
| 21 | Identified in the Ranunculaceae family | A | 3.10 | Pos | 15 | challenge-021-ms.txt | challenge-021-msms.txt |
| 22 | Isolated from Ferula species | A | 25.10 | Pos | 6-50 ramp | challenge-022-ms.txt | challenge-022-msms.txt |
| 23 | Isolated from several plants | F | 9.70 | Pos | 15 | challenge-023-ms.txt | challenge-023-msms.txt |
| 24 | Identified in plants and human tissues | A | 1.80 | Pos | 15 | challenge-024-ms.txt | challenge-024-msms.txt |
| 25 | Product of endogenous metabolism | A | 1.80 | Neg | 15 | challenge-025-ms.txt | challenge-025-msms.txt |
| 26 | Isolated from multiple plant species | G | 20.30 | Neg | 25 | challenge-026-ms.txt | challenge-026-msms.txt |
| 27 | Isolated from Crotalaria species | A | 3.80 | Pos | 25 | challenge-027-ms.txt | challenge-027-msms.txt |
| 28 | Identified in various food preparations; artefact of sample processing | Infusion | - | Pos | 15 | challenge-028-ms.txt | challenge-028-msms.txt |
| 29 | Common constituent of fruit and vegetables | A | 9.20 | Pos | 15 | challenge-029-ms.txt | challenge-029-msms.txt |
| 30 | Relatively common NP isolated from many plants | A | 12.10 | Pos | 6-50 ramp | challenge-030-ms.txt | challenge-030-msms.txt |
| 31 | Plant-derived | H | 12.30 | Neg | 30 | challenge-031-ms.txt | challenge-031-msms.txt |
| 32 | Common plant-derived NP | A | 14.10 | Pos | 15 | challenge-032-ms.txt | challenge-032-msms.txt |
| 33 | Rare plant-derived NP | A | 7.30 | Pos | 15 | challenge-033-ms.txt | challenge-033-msms.txt |
| 34 | Rare plant-derived NP | A | 8.70 | Pos | 15 | challenge-034-ms.txt | challenge-034-msms.txt |
| 35 | Isolated from Apiaceae family. Extensive in-source fragmentation | A | 23.40 | Pos | 15 | challenge-035-ms.txt | challenge-035-msms.txt |
| 36 | Plant-derived | C | 15.30 | Pos | 25 | challenge-036-ms.txt | challenge-036-msms.txt |
| 37 | Isolated from Ferula species | A | 22.80 | Pos | 15 | challenge-037-ms.txt | challenge-037-msms.txt |
| 38 | Plant-derived | A | 19.40 | Neg | 25 | challenge-038-ms.txt | challenge-038-msms.txt |
| 39 | Identified in legumes | A | 18.10 | Neg | 15 | challenge-039-ms.txt | challenge-039-msms.txt |
| 40 | Common constituent of fruit and vegetables | A | 8.80 | Neg | 15 | challenge-040-ms.txt | challenge-040-msms.txt |
| 41 | Plant-derived | C | 17.60 | Pos | 25 | challenge-041-ms.txt | challenge-041-msms.txt |
| 42 | NP or synthetic analog | A | 1.80 | Pos | 15 | challenge-042-ms.txt | challenge-042-msms.txt |
| 43 | NP or synthetic analog | A | 10.50 | Pos | 15 | challenge-043-ms.txt | challenge-043-msms.txt |
| 44 | NP or synthetic analog | A | 1.80 | Pos | 15 | challenge-044-ms.txt | challenge-044-msms.txt |
| 45 | NP or synthetic analog | F | 2.80 | Pos | 15 | challenge-045-ms.txt | challenge-045-msms.txt |

| Method | Conditions |
|---|---|
| Method A | YMC AQ 2.0x100 mm, 3µm; 10-95%MeCN/0.1%formic acid over 30 min |
| Method B | Hypersil GOLD 2.0x150mm; 18-62%MeCN/0.1% formic acid over 12 min |
| Method C | Hypersil GOLD 2.0x150mm; 6-65% MeCN/0.1% formic acid over 30 min |
| Method D | XBridge 2.0x50mm; 20-80%MeCN/0.1% formic acid over 10 min |
| Method E | Hypersil GOLD 2.0 x150mm; 50-95%MeCN/0.1% formic acid over 10 min |
| Method F | Hypersil GOLD 2.0x150mm; 6-36%MeCN/0.1% formic acid over 30 min |
| Method G | XBridge 2.0 x 50mm; 10-95%MeCN/0.1% formic acid over 30 min |
| Method H | YMC AQ 2.0x100m; 50-95%MeCN/0.1% formic acid over 15 min |

### Challenges 46-243 (Categories 2, 3 and 4)

These challenges are all natural products, Challenges 46-131 are measured in negative mode and Challenges
132-243 in positive mode.

For Category 4, the candidate lists for Challenges 46-243 are available as InChI or SMILES, either with all
stereoisomers retrieved from PubChem ("full"), or pre-filtered with an arbitrary stereo configuration per 2D
structure ("nonredundant"). If your method gives identical scores to different stereo isomers, the
pre-filtered candidates will be more efficient and result in the same evaluation.

Since the ion species are not specified for these Challenges, candidates were retrieved from PubChem using an
accurate mass search (6 ppm deviation) for compounds assuming the adducts [M+H]+, [M+Na]+, [M+NH4]+ in
positive mode, and [M-H]-, [M+Cl]- and [M+COO]- (i.e. the formic acid adduct [M+FA-H]-) in negative mode.
The candidates were retrieved as InChI structures from PubChem (mirror dated 2017-02-03) using MetFrag 2.4.2
and converted to SMILES with OpenBabel 2.4.1.

Analytical conditions: Challenge compounds were acquired on a Waters HDMS SYNAPT quadrupole/time-of-flight
mass spectrometer using electrospray ionization in MS^E mode, with the ultra performance liquid chromatography
(UPLC) column connected online to a photodiode array detector and then to the MS detector. Typical mass
accuracy was <6 ppm in both positive and negative ionization modes, however, some low intensity ions are
outside of these mass error limits. The collision energy was set to 4 eV for low-energy function and to 10–30
eV ramp for the high-energy function in the positive ion mode (15–35 eV in the negative ion mode). Scan time
for each function was set to 0.25 s. [Chromatographic method paragraph omitted: 100×2.1-mm, 1.7-μm UPLC BEH
C18 column, acetonitrile/water/0.1% formic acid gradient.]

## Results (results.shtml, results-cat4extra.shtml)

Participant names are pseudonyms/team labels as printed on the page. The page legend: "F1 score: The Formula 1
score awards points similar to the scheme in F1 racing for each challenge based on the rank of the correct
solution. In the participant table, these are summed over all challenges. Please note that the F1 score is thus
not neccessarily comparable across categories. Mean/Median rank: Mean and median rank of the correct solution.
For tied ranks with other candidates, the average rank of the ties is used. Top, Top3, Top10: Number of
challenges where the correct solution is ranked first, among the Top 3 and Top 10. Misses: Number of
challenges where the correct solution is missing. TopPos, TopNeg: Top1 ranked solutions in positive or
negative ionization mode. Mean/Median RRP: The relative ranking position, which is also incorporating the
length of candidate list. N: Number of submissions that have passed the evaluation scripts."

### Category 1: Best Structure Identification on Natural Products (45 challenges)

|  | F1 score | Mean rank | Median rank | Top | Top3 | Top10 | Misses | TopPos | TopNeg | Mean RRP | Median RRP | N |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kai | 469 | 235.02 | 4.0 | 11 | 19 | 28 | 4 | 9 | 2 | 0.965 | 0.999 | 45 |
| kai112 | 350 | 266.00 | 3.0 | 12 | 14 | 16 | 17 | 9 | 3 | 0.985 | 1.000 | 45 |
| CStacey | 330 | 7.74 | 3.0 | 7 | 13 | 17 | 22 | 7 | 0 | 0.751 | 0.875 | 45 |
| SamuelB2 | 319 | 12.12 | 4.0 | 6 | 12 | 21 | 16 | 4 | 2 | 0.929 | 0.982 | 45 |
| SamuelB3 | 318 | 12.74 | 4.0 | 6 | 12 | 20 | 16 | 4 | 2 | 0.921 | 0.982 | 45 |
| seeslab | 237 | 18.29 | 13.0 | 4 | 10 | 15 | 12 | 3 | 1 | 0.926 | 0.957 | 45 |
| SamuelB | 229 | 15.43 | 9.0 | 4 | 8 | 17 | 16 | 2 | 2 | 0.904 | 0.931 | 45 |
| Rakesh | 192 | 1.89 | 1.0 | 6 | 8 | 9 | 36 | 4 | 2 | 0.998 | 1.000 | 45 |

### Category 2: Best Automatic Structural Identification - In Silico Fragmentation Only (243 challenges)

|  | F1 score | Mean rank | Median rank | Top | Top3 | Top10 | Misses | TopPos | TopNeg | Mean RRP | Median RRP | N |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kai_iso | 2775 | 585.67 | 5.0 | 77 | 110 | 147 | 4 | 55 | 22 | 0.922 | 0.999 | 243 |
| kai112 | 1373 | 513.93 | 9.0 | 38 | 55 | 74 | 102 | 28 | 10 | 0.937 | 0.999 | 243 |
| yuanyuesimple | 942 | 214.54 | 31.0 | 16 | 31 | 72 | 10 | 9 | 7 | 0.970 | 0.990 | 243 |
| yuanyuesqrt | 912 | 203.51 | 34.0 | 16 | 32 | 68 | 10 | 11 | 5 | 0.970 | 0.990 | 243 |
| yuanyuelogsum | 368 | 1165.47 | 260.0 | 7 | 14 | 27 | 10 | 5 | 2 | 0.831 | 0.941 | 243 |
| Rakesh | 109 | 939.83 | 333.0 | 0 | 0 | 5 | 28 | 0 | 0 | 0.852 | 0.906 | 243 |

### Category 3: Best Automatic Structural Identification - Full Information (243 challenges)

|  | F1 score | Mean rank | Median rank | Top | Top3 | Top10 | Misses | TopPos | TopNeg | Mean RRP | Median RRP | N |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tkind1 | 3707 | 4.33 | 2.0 | 91 | 148 | 193 | 34 | 52 | 39 | 0.644 | 0.750 | 238 |
| tkind2 | 1704 | 15.20 | 6.0 | 29 | 63 | 107 | 72 | 15 | 14 | 0.755 | 0.846 | 240 |
| TsugawaYamamoto | 1559 | 19.99 | 7.0 | 28 | 56 | 104 | 64 | 16 | 12 | 0.841 | 0.900 | 243 |

### Category 4: Best Automatic Candidate Ranking (198 challenges, 46-243, fixed PubChem candidate lists)

|  | F1 score | Mean rank | Median rank | Top | Top3 | Top10 | Misses | TopPos | TopNeg | Mean RRP | Median RRP | N |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kai_iso | 2306 | 658.28 | 5.0 | 66 | 91 | 119 | 0 | 46 | 20 | 0.913 | 0.999 | 198 |
| kai112 | 2117 | 498.20 | 6.0 | 55 | 85 | 116 | 0 | 38 | 17 | 0.939 | 0.999 | 198 |
| IOKRtransferAvgScore | 1402 | 2740.56 | 201.0 | 36 | 59 | 73 | 0 | 20 | 16 | 0.681 | 0.955 | 198 |
| IOKR_TanimotoGaussian | 1212 | 3691.67 | 393.0 | 33 | 50 | 61 | 0 | 21 | 12 | 0.613 | 0.844 | 198 |
| IOKRtransfer | 1172 | 3733.52 | 396.0 | 31 | 48 | 60 | 0 | 19 | 12 | 0.609 | 0.832 | 198 |
| yuanyuesimple | 718 | 192.59 | 31.5 | 10 | 23 | 58 | 0 | 5 | 5 | 0.973 | 0.990 | 198 |
| yuanyuesqrt | 681 | 160.84 | 33.5 | 10 | 24 | 53 | 0 | 7 | 3 | 0.974 | 0.990 | 198 |
| metfrag_plus | 634 | 1750.18 | 142.0 | 6 | 21 | 51 | 0 | 2 | 4 | 0.811 | 0.966 | 198 |
| metfrag | 523 | 749.61 | 93.2 | 7 | 15 | 42 | 0 | 4 | 3 | 0.914 | 0.980 | 198 |
| yuanyuelogsum | 305 | 1248.99 | 253.2 | 5 | 12 | 22 | 0 | 4 | 1 | 0.833 | 0.956 | 198 |
| Rakesh | 301 | 607.01 | 135.5 | 0 | 2 | 19 | 2 | 0 | 0 | 0.904 | 0.962 | 198 |

### Category 4 extra (results-cat4extra.shtml)

"Category 4 extra contains the scores from two methods that were submitted on 19.10.2017 after the contest
deadline. The initial submissions before the deadline were unfortunately identical to IOKR_TanimotoGaussian.
With these updated files, IOKR_TanimotoGaussian_AvgScore would have achieved the 3rd rank in Category 4."

|  | F1 score | Mean rank | Median rank | Top | Top3 | Top10 | Misses | TopPos | TopNeg | Mean RRP | Median RRP | N |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| IOKR_TanimotoGaussian_AvgScore | 1446 | 2721.84 | 201.0 | 38 | 60 | 73 | 0 | 22 | 16 | 0.683 | 0.957 | 198 |
| MPIOKR_GaussianRFF | 1066 | 3862.30 | 582.5 | 33 | 43 | 52 | 0 | 22 | 11 | 0.587 | 0.726 | 198 |

## Commentary from the SIRIUS/CSI:FingerID team

Böcker lab news post "CASMI 2017 results are out" (https://bio.informatik.uni-jena.de/2017/11/casmi-2017-results-are-out,
dated 01/11/2017, by Sebastian Böcker), verbatim:

> CASMI (Critical Assessment of Small Molecule Identification) 2017 results are finally out! Kai participated
> with SIRIUS/CSI:FingerID, and won categories 1 (Best Structure Identification on Natural Products), 2 (Best
> Automatic Structural Identification – In Silico Fragmentation Only), and 4 (Best Automatic Candidate
> Ranking). He did not participate in category 3.
>
> For category 4 (in silico methods for searching in molecular structure databases), CSI:FingerID correctly
> identified 66 of 198 compounds (33.3%). This is more than 6-fold of what the best non-CSI:FingerID
> contestant reached. (Submissions containing "IOKR" in their name, correspond to different variants of the
> Input Output Kernel Regression version of CSI:FingerID.)
>
> Unfortunately, CASMI 2017 data did not include isotope patterns. It appears that in many cases, SIRIUS was
> not able to find the correct molecular formula among the top candidate. This resulted in several cases
> where the correct structure was excluded due to the "wrong" molecular formula. We will investigate how many
> compounds would have been correctly identified if isotope pattern data would have been available.
