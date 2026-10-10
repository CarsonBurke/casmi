# CASMI 2022 ("Revisiting CASMI", UC Davis / Fiehn lab) and the CASMI 2026 announcement: contest pages and results

Source: web pages only. No peer-reviewed CASMI 2022 overview or results paper was found (the organisers' pages say
submitters would be "invited to participate in manuscript writing afterward"; no such paper was located). Pages
fetched 2026-10-09:

- https://fiehnlab.ucdavis.edu/casmi ("Revisiting CASMI", main contest page)
- the Fiehn-lab FAQ page linked from it ("Frequently Asked Questions (FAQ)")
- the Fiehn-lab results page ("CASMI 2022 - Results")
- http://www.casmi-contest.org/2022/index.shtml and http://www.casmi-contest.org/2026/index.shtml
  (2026 rules.shtml and challenges.shtml return 404)

Text is converted from HTML with navigation removed; wording is otherwise unchanged. Results tables are converted
from the HTML tables of the results page. The participants' methods and submissions are only in a Google Drive
folder linked from the results page and were not fetched.

## Main contest page ("Revisiting CASMI")

Showcase your success in compound identification for up to 500 new unknowns, using raw LC-MS/MS data

In untargeted assays, approximately 80% of all MS/MS spectra remain unidentified. Yet, the last CASMI contest was performed five years ago. As molecules of former CASMI contests are now well known, new datasets must be provided for testing compound ID strategies in 2022. A new CASMI comparative assessment of small molecule identifications is overdue. Hence, the UC Davis West Coast Metabolomics Center is spearheading such a workshop to take place for the Metabolomics Society 2022 Conference in Valencia, Spain.

To make this new CASMI 2022 similar to an actual metabolomics study, we here provide raw LC-accurate mass MS/MS data in both +ESI and - ESI mode , with a list of 500 compounds and their retention times and accurate m/z values. Compounds are not included in public libraries but comprise both metabolites and exposome chemicals. If participants would be interested to participate but would struggle to extract mass spectra from these raw files, please contact us to receive the target MS/MS spectra as an .MSP files. If participants would like to receive .RAW instead of .mzml files for the full chromatograms, please contact us.

As these are many compounds, perhaps too many for some, feel free to only use a select number of targets. We will prioritize 250 of these 500 compounds, but certainly would be curious to see if automated processes could work on all of them or at least some of them?

Results will be discussed based on four different categories:

1. Correct annotation of adducts

2. Correct elemental formulas

3. Correct compound structure classes

4. Correct 2D chemical structures

Please, feel free and invited to test your skills, your workflows, your software, or your databases on any or all of these tasks!

Anyone can utilize this data and submit results. Submitters will be notified, and we will then select six submitters to showcase their results and approaches at the Metabolomics Society meeting (if necessary, even remotely or via recorded contributions - but preferred 'in person', of course!). All submitters will be invited to participate in manuscript writing afterward about this CASMI 2022 exercise.

*NEW* Check out the Frequently Asked Questions page: here

*NEW* Solutions & results are up now!

Download workshop data + solutions here: https://drive.google.com/drive/folders/1h3Hf8vxDQUhDN9aIRKIOBKGR91qgg3cL?usp=sharing

Download the list of challenges, RT, and precursor m/z here:

Priority Challenges 1 - 250

Bonus Challenges 250 - 500

*UPDATE* Errors on Challenges 81, 282, 432, & 476 have been fixed. Click on the links above to find Excel with corrected information. These challenges will not count in the evaluation.

Challenge 81 the correct precursor is m/z 408.2592, please use file A_M24_posPFP_01

Challenge 282 the correct precursor is m/z 384.2381

Challenge 432 please use the correct file A_M16_posPFP02

Challenge 476 the correct precursor is m/z 315.2278

Results will need to be submitted back to us by June 06, 2022.

Instructions to submit results:

1. Please provide an Excel or CSV document, you can download these templates for either Priority Challenges or Bonus Challenges.

2. For the fourth category listed above, please provide either InChIKey or SMILES. We will count the first block of the InChIKey when assessing the results.

3. Please provide a short abstract about your approach (150 words max.) & a method section detailing your approach (i.e., the format of data used, how data was handled, software parameters, etc.).

To upload your results and other documents click here: https://ucdavis.app.box.com/f/c842f7871478487a8ad66ffeeb9ea56d

Contact Information: Arpana Vaniya

Additional Information:

Who is the intended audience for this workshop: Anyone, but mainly advanced users in metabolomics with 2+ years of experience.

Objectives for your workshop:

Enable comparison of the current performance in compound ID approaches from raw data – generate new public datasets and write a manuscript

Understand the advantages and pitfalls of different compound identification approaches

Advance expertise across disciplines toward compound identification

Learning Outcomes for participants:

Learn about current tools, software, and compound identification approaches.

Ask panel experts how to use tools, including pitfalls or barriers to applying tools for your own research.

Understand the different levels and hierarchies in compound identification, from determining adducts to elemental formulas, and structure classes to structure isomers.

## FAQ page

Please see below several questions from participants, answers are provided in blue.

Is it possible to only participate in one of the categories (e.g. structure prediction?)

Yes, you can participate in one category of your choice.

How will the tasks be evaluated? For example, the structure prediction task looks like there is a single InChIKey or SMILES. Will that task is evaluated based on similarity to the actual, or exact match? How will those be measured?

We plan to evaluate matches by the first block of the InChIKey. It should be an exact match in the first block. If SMILES are provided then we will use that to match, but our preference is InChIKey. They'll be measured by match or no match.

“Compounds are not included in public libraries” [is stated] on the website. [Do] public libraries refer to the molecular database or spectral database?

They refer to spectral databases or libraries.

While MS/MS spectra of Compound numbers 81, 282, 432, and 476 are missing in the msp file, is it available?

Those challenges have been fixed but will not count in the evaluation. Please see the main page for correct information. Excel sheets with corrected information are shared in the Google drive folders 1 & 2 here .

In previous CASMI competitions, a candidate list was provided, and certain metrics (topk, rank, etc.) were computed. I suppose this year that no candidate list is provided, and only the top-ranked compound is relevant?

Yes, there is no candidate list. We are only looking for your best-ranked compound or answer in this year's contest.

Is it possible to participate in the challenge with external software and still submit the results?

Yes, you can participate with external software. The idea behind CASMI is to get an evaluation and feedback on the status of compound ID. So, if it's a workflow you have with external software or even your own software you've developed - this is the space to test those different approaches.

It seems that some data are missing. From what I can download there are only 21 folders in positive mode. Is this really all for approx. 120 or so compounds?

The data is not missing, what you are referring to is the Bonus challenges in neg mode, which has 21 files. If you refer to the bonus challenge sheet which contains the file to be used, RT (min), precursor m/z, and category then sort by neg only it shows that there are 77 compounds, but sometimes there are multiple compounds in a single file.

Previous rounds specified which compounds are natural and which are synthetic. I know you try to mimic reality, but the reality is that we do know where the sample is coming from. Labelling which compound is synthetic and which is natural would be realistic and fair.

At this stage of the CASMI - we don't want to change the rules or information that is provided thus far unless there is an error that impacts results like incorrect precursor m/z .

Based on the submission template it appears that this time you are going only for a single answer submission. Is that correct?

Yes, we are going for single-answer submissions.

What do you mean by compound class in the submission template? For example, what do you put for delaviridine?

Compound class refers to the use of chemical classification, many use ChEBI, ClassyFire, ClassyFire Batch, NPClassifier, etc. For the example you provided, I would say that the class is Diazinanes, but more specifically:

Kingdom: Organic compounds

Superclass: Organoheterocyclic compounds

Class: Diazinanes

Subclass: Piperazines

Parent Level 1: Pyridinylpiperazines

Are all compounds known? I figured few if any spectra are in the databases, but are the compounds themselves known?

In the priority set, compounds are not included in public libraries.

From "we here provide raw LC-accurate mass MS/MS data in both +ESI and - ESI mode, with a list of 500 compounds and their retention times and accurate m/z values » -> It isn’t clear whether *each* sample/compound has both positive and negative ion mode data available? Or not (necessarily).

A challenge is only found in either pos or neg, but not both.

"Compounds are not included in public libraries » -> Trying to make sure this is the exact meaning here: the *compounds* are not included in public fragmentation spectra libraries? Meaning there are no corresponding fragmentation spectra for the given compound in public fragmentation spectra libraries? Instead, the corresponding fragmentation spectra were not deposited in public fragmentation spectral libraries.

Yes, they were neither deposited nor are there any corresponding fragmentation spectra for the given compound in public fragmentation spectra libraries.

Evaluation: the meaning of « Correct compound structure class » is a bit vague and might be problematic for the evaluation. First, there are many ontologies available so it will be quite challenging to compare results. Then the ontologies have different depths possible for a compound, plus there are cases where multiple classes are possible. For example, one case that comes to my mind is: if the annotation is correct at the superclass level but not at the class level, will the class results be considered as wrong? And inversely if only the superclass is provided (and correct) will the class challenge be considered, correct?

This CASMI explores how the community approaches such challenges. Hence, we do not prescribe which classification tools scientists use. We will use our best judgment to make rational calls for "correct classifications", but by and large, we anticipate that we would use higher-order classifications (such as 'flavonoids' rather than 'flavonoid-O-glycosides"), but certainly more detailed than "organic oxygen compound.

The mass spec data have very limited MS2 coverage: was an inclusion list used? Some dynamic exclusion? Or some filters were used during the mzML file conversation?

Yes, an inclusion list was used during the acquisition, dynamic exclusion was set to 0.8 s, and no filters were used during mzML file conversion.

Are multiple submissions (with different tools) possible per users/team?

There is no limit on the number of submissions with different tools per user/team for example if you have 2 tools you can submit LF1 and LF2. However, for any given challenge we ask for single answer submissions.

On the website ( https://fiehnlab.ucdavis.edu/casmi ), it is stated that evaluation will be discussed based on 4 criteria, when opening the submission template, it looks like a 5th one appears as 'Monoisotopic Mass’. Is it then disregarded? Can we then leave it empty? I assume having the right monoisotopic mass when having the formula is trivial so just wanted to be sure this can be skipped.

Yes, that's correct that column shouldn't have been there it's been removed to avoid any confusion.

What is the formalism to respect when reporting the adducts? Can those also include clusters or neutral losses?

Yes, you can add anything you wish - we don't have any restrictions on what adduct a participant should use.

Why are the InChIKey and SMILES confounded? I am not very confident about this, especially for compounds absent from databases.

They were selected because they are the most common compound identifiers.

What is the ‘chemical classification’ to use to report the compound class? Using ChEbi, Classyfire, NPClassifier to only cite a few will lead to very different results…I did not read any rules about it, so I was just wondering.

This CASMI explores how the community approaches such challenges. Hence, we do not prescribe which classification tools scientists use. We will use our best judgment to make rational calls for "correct classifications", but by and large, we anticipate that we would use higher-order classifications (such as 'flavonoids' rather than 'flavonoid-O-glycosides"), but certainly more detailed than "organic oxygen compound.

Considering the number of challenges [is it possible to do a subset]?

Yes, we welcome any amount that you can do within your schedule, even if it's 10. We just really want to know which approach people use today, compared to 5 years ago. If time permits, we still encourage your participation!

Submitters are allowed to participate in some or all of the 4 tasks, however, the former task results will affect the latter ones. In cases that the adduct is annotated incorrectly, will any following formula annotations be counted as incorrect? For example, an adduct of [M+H-H2O]+ is wrongly annotated as [M+H]+ in Task 1, and a formula annotation of C16H20O2 is provided (correct: C16H22O3) in Task 2. Will this formula annotation result be counted as, correct?

Yes, participants are allowed to participate in some or all four tasks. If the adduct selection is incorrect it's most likely that the formula will also be incorrect. For your example, it will not be counted correctly. Even so, you don't have to do all 250 or 500 to participate. We welcome any amount that you can do within your schedule, even if it's 10. We just really want to know which approach people use today.

If you have additional questions please contact: Arpana Vaniya

## Results page

Thank you for your participation in the CASMI 2022! This CASMI trial was aimed mostly to gauge which methods are used by the community, with which method or parameter variants, and how close we are with respect to compound ID of unknowns.

An excerpt of methods used by the participants, and uploaded submitted results, can be found here: https://drive.google.com/drive/u/3/folders/12cCAdUjV_mXZ7tavdz9A_r18B6rDk437

A big round of applause and a "Thank you" shoutout also to the CASMI panelists and those of you who sent in recordings to share your thoughts on the CASMI 2022 trial.

List of participants:

Adamo Young - U. of Toronto

Adriano Rutz - U. of Geneva

Armando Alcazar - U. of British Columbia

Carl Namini & Jonathan Mosley - the United States Environmental Protection Agency

David Elser - U. of Strasbourg

Dejan Nikolic - U. of Illinois Chicago

Fei Wang - U. of Alberta

Gianfranco Frigerio & Begona Talavera Andujar - U. of Luxembourg

Hiroshi Tsugawa - Tokyo U. of Agriculture & Technology

Kai Dührkop - U. of Jena

Louis-Félix Nothias - U. of Geneva

Sajjan Mehta & Paolo Bonini - oloBion

Shipei Xing - U. of British Columbia

Si Wei - Nanjing U.

Habtom Ressom - OmicsCraft LLC

Yuhui Hong - Indiana U.

Results will be discussed based on four different categories:

1. Correct annotation of adducts

2. Correct elemental formulas

3. Correct compound structure classes

4. Correct 2D chemical structures

View workshop presentation here: https://drive.google.com/drive/folders/1h3Hf8vxDQUhDN9aIRKIOBKGR91qgg3cL?usp=sharing

### Correct annotation of adducts: priority set

| Group | Priority/Bonus | Total Attempts for Adducts | Correct number of Adducts | Correct % of Adducts |
|---|---|---|---|---|
| Hong_pub | priority | 249 | 32 | 13 |
| Hong_pred and pub | priority | 249 | 45 | 18 |
| Wang | priority | 249 | 135 | 54 |
| Ressom | priority | 234 | 129 | 55 |
| Young | priority | 130 | 74 | 57 |
| Alcazar | priority | 223 | 149 | 67 |
| Frigerio/Andujar_msdial | priority | 196 | 131 | 67 |
| Namini/Mosley | priority | 239 | 166 | 69 |
| Rutz | priority | 228 | 162 | 71 |
| Xing | priority | 246 | 187 | 76 |
| Frigerio/Andujar_patroon | priority | 22 | 17 | 77 |
| Wei_MSKU_1 | priority | 249 | 208 | 84 |
| Wei_MSKU_2 | priority | 249 | 209 | 84 |
| Wei_MSKU_3 | priority | 249 | 209 | 84 |
| Mehta | priority | 156 | 133 | 85 |
| Tsugawa | priority | 249 | 222 | 89 |
| Nothias | priority | 228 | 209 | 92 |
| Duhrkop | priority | 222 | 207 | 93 |
| Nikolic_POSO | priority | 79 | 74 | 94 |
| Nikolic_KUCA | priority | 102 | 96 | 94 |
| Elser | priority | Did not submit | Did not submit | Did not submit |

### Correct annotation of adducts: bonus set

| Group | Priority/Bonus | Total Attempts for Adducts | Correct number of Adducts | Correct % of Adducts |
|---|---|---|---|---|
| Hong_pub | bonus | 247 | 40 | 16 |
| Hong_pred and pub | bonus | 247 | 51 | 21 |
| Wang | bonus | 247 | 147 | 60 |
| Mehta | bonus | 33 | 24 | 73 |
| Rutz | bonus | 219 | 167 | 76 |
| Xing | bonus | 247 | 214 | 87 |
| Nothias | bonus | 219 | 208 | 95 |
| Duhrkop | bonus | 219 | 210 | 96 |
| Elser | bonus | Did not submit | Did not submit | Did not submit |

### Correct elemental formulas: priority set

| Group | Priority/Bonus | Total Attempts for Formulas | Correct number of Formulas | Correct % of Formulas |
|---|---|---|---|---|
| Young | priority | 130 | 0 | 0 |
| Hong_pub | priority | 249 | 8 | 3 |
| Hong_pred and pub | priority | 249 | 20 | 8 |
| Frigerio/Andujar_patroon | priority | 22 | 5 | 23 |
| Ressom | priority | 234 | 74 | 32 |
| Wang | priority | 249 | 91 | 37 |
| Namini/Mosley | priority | 238 | 136 | 57 |
| Frigerio/Andujar_msdial | priority | 196 | 113 | 58 |
| Alcazar | priority | 222 | 145 | 65 |
| Wei_MSKU_3 | priority | 248 | 172 | 69 |
| Wei_MSKU_1 | priority | 248 | 181 | 73 |
| Wei_MSKU_2 | priority | 248 | 184 | 74 |
| Tsugawa | priority | 249 | 186 | 75 |
| Xing | priority | 246 | 184 | 75 |
| Mehta | priority | 156 | 117 | 75 |
| Nikolic_KUCA | priority | 102 | 86 | 84 |
| Nikolic_POSO | priority | 79 | 69 | 87 |
| Rutz | priority | 228 | 208 | 91 |
| Nothias | priority | 228 | 211 | 93 |
| Duhrkop | priority | 222 | 208 | 94 |
| Elser | priority | Did not submit | Did not submit | Did not submit |

### Correct elemental formulas: bonus set

| Group | Priority/Bonus | Total Attempts for Formulas | Correct number of Formulas | Correct % of Formulas |
|---|---|---|---|---|
| Hong_pub | bonus | 247 | 12 | 5 |
| Hong_pred and pub | bonus | 247 | 21 | 9 |
| Wang | bonus | 247 | 86 | 35 |
| Mehta | bonus | 33 | 20 | 61 |
| Xing | bonus | 246 | 211 | 86 |
| Rutz | bonus | 219 | 206 | 94 |
| Nothias | bonus | 219 | 206 | 94 |
| Duhrkop | bonus | 219 | 207 | 95 |
| Elser | bonus | Did not submit | Did not submit | Did not submit |

### Correct compound structure classes: priority set

"*For several challenges the class could not be determined by ClassyFire, therefore a key could not be found. These challenges were removed and only challenges with a key were kept."

| Group | Priority/Bonus | Total Attempts of Classes | Correct number of Classes | Correct % of Classes |
|---|---|---|---|---|
| Nikolic_POSO | priority | 36 | 1 | 3 |
| Nikolic_KUCA | priority | 52 | 5 | 10 |
| Hong_pub | priority | 183 | 52 | 28 |
| Hong_pred and pub | priority | 179 | 56 | 31 |
| Frigerio/Andujar_msdial | priority | 135 | 47 | 35 |
| Namini/Mosley | priority | 185 | 83 | 45 |
| Frigerio/Andujar_patroon | priority | 13 | 6 | 46 |
| Tsugawa | priority | 187 | 106 | 57 |
| Alcazar | priority | 135 | 77 | 57 |
| Nothias | priority | 178 | 107 | 60 |
| Rutz | priority | 176 | 106 | 60 |
| Mehta | priority | 122 | 77 | 63 |
| Wang | priority | 195 | 131 | 67 |
| Duhrkop | priority | 168 | 116 | 69 |
| Young | priority | Did not submit | Did not submit | Did not submit |
| Ressom | priority | Did not submit | Did not submit | Did not submit |
| Wei_MSKU_3 | priority | Did not submit | Did not submit | Did not submit |
| Wei_MSKU_1 | priority | Did not submit | Did not submit | Did not submit |
| Wei_MSKU_2 | priority | Did not submit | Did not submit | Did not submit |
| Xing | priority | Did not submit | Did not submit | Did not submit |
| Elser | priority | Did not submit | Did not submit | Did not submit |

### Correct compound structure classes: bonus set

| Group | Priority/Bonus | Total Attempts of Classes | Correct number of Classes | Correct % of Classes |
|---|---|---|---|---|
| Hong_pub | bonus | 175 | 53 | 30 |
| Hong_pred and pub | bonus | 176 | 58 | 33 |
| Mehta | bonus | 28 | 16 | 57 |
| Rutz | bonus | 172 | 120 | 70 |
| Nothias | bonus | 172 | 122 | 71 |
| Duhrkop | bonus | 165 | 123 | 75 |
| Wang | bonus | 194 | 149 | 77 |
| Xing | bonus | Did not submit | Did not submit | Did not submit |
| Elser | bonus | Did not submit | Did not submit | Did not submit |

### Correct 2D chemical structures: priority set

| Group | Priority/Bonus | Total Attempts of 2D Structure | Correct number of 2D Structure | Correct % of 2D Structure |
|---|---|---|---|---|
| Young | priority | 130 | 0 | 0 |
| Elser | priority | 97 | 0 | 0 |
| Hong_pub | priority | 249 | 3 | 1 |
| Hong_pred and pub | priority | 249 | 3 | 1 |
| Ressom | priority | 234 | 10 | 4 |
| Frigerio/Andujar_patroon | priority | 22 | 1 | 5 |
| Wei_MSKU_3 | priority | 247 | 12 | 5 |
| Alcazar | priority | 215 | 12 | 6 |
| Frigerio/Andujar_msdial | priority | 196 | 11 | 6 |
| Wei_MSKU_2 | priority | 247 | 14 | 6 |
| Wei_MSKU_1 | priority | 247 | 18 | 7 |
| Wang | priority | 249 | 23 | 9 |
| Namini/Mosley | priority | 235 | 25 | 11 |
| Tsugawa | priority | 241 | 30 | 12 |
| Xing | priority | 246 | 37 | 15 |
| Nikolic_POSO | priority | 37 | 7 | 19 |
| Mehta | priority | 156 | 32 | 21 |
| Nothias | priority | 228 | 58 | 25 |
| Rutz | priority | 228 | 58 | 25 |
| Duhrkop | priority | 222 | 57 | 26 |
| Nikolic_KUCA | priority | 55 | 21 | 38 |

### Correct 2D chemical structures: bonus set

| Group | Priority/Bonus | Total Attempts of 2D Structure | Correct number of 2D Structure | Correct % of 2D Structure |
|---|---|---|---|---|
| Elser | bonus | 122 | 0 | 0 |
| Hong_pub | bonus | 247 | 5 | 2 |
| Wang | bonus | 247 | 10 | 4 |
| Hong_pred and pub | bonus | 247 | 15 | 6 |
| Xing | bonus | 246 | 31 | 13 |
| Mehta | bonus | 33 | 7 | 21 |
| Rutz | bonus | 219 | 62 | 28 |
| Nothias | bonus | 219 | 62 | 28 |
| Duhrkop | bonus | 219 | 64 | 29 |

## casmi-contest.org/2022 (index page)

Many advances have been made in compound identification over the past 6 years.

A new CASMI contest ("comparative assessment of small molecule identifications") is overdue.

This year the contest is organised by the Team of Oliver Fiehn (UC Davis).

To render this new CASMI 2022 like an actual metabolomics study, the

team provides raw LC-accurate mass MS/MS data in both +ESI and - ESI mode,

with a list of 500 compounds and their retention times and accurate m/z values.

Compounds are not included in public libraries but comprise both metabolites and exposome chemicals.

Please head over to the UC Davis CASMI 2022 site for all details:

Contact the organisers of CASMI 2022, see https://fiehnlab.ucdavis.edu/casmi

## casmi-contest.org/2026 (index page; news item dated Sept 15th, 2026: "CASMI 2026 has been announced")

This year the contest is organised by the Team of Enveda Biosciences.

To make this new CASMI 2026 even more exciting, there are $50,000 in Kaggle Awards Points & Medals.

Please head over to Enveda CASMI 2026 - Molecule ID From Mass Spectra for all details:

Contact the organisers of CASMI 2026, see https://www.kaggle.com/organizations/enveda
