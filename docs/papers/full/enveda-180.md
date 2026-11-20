<!-- Source: ChemRxiv https://doi.org/10.26434/chemrxiv.15004319/v1 (v1, posted 4 June 2026; v1 is the latest version on 2026-11-19), main PDF plus supplementary PDF enveda180_20260601_supplementary.pdf. Fetched 2026-11-19. Conversion: reading-list tools/convert_papers.py (PDF edition, native text; verify tables/figures against the PDF page images), page images and wrappers stripped, references removed. -->

# Enveda-180: generation of a large open multimodal MS/MS and ion mobility spectral library for drug-like small molecules

## Page 1

4 June 2026
Enveda-180: generation of a large open multimodal
MS/MS and ion mobility spectral library for drug-
like small molecules
Christoph A. Krettler
1, Tobias Kind
1, Erik DeBloois
1, Marie Killian
1, John Prince
1, James Taylor
1, Yojana Gadiya
1, Pelle
Simpson
1, Sarah Haynes
1, Daniel Domingo-Fernández
1, August Allen
1, Viswa Colluru
1, David Healey
1
1. Enveda Therapeutics, Inc.
Abstract
Small-molecule characterization depends heavily on annotated MS/MS spectral libraries for
reference matching and, in the case of open-source libraries, for training machine-learning-based
structure elucidation. A primary bottleneck is the scarcity of such open data: current libraries such
as GNPS, MSnLib, and MassBank, combined, contain spectra for approximately 150,000 unique
compounds, representing a small fraction of known chemical space. These libraries are also sparse
in complementary measurements such as liquid chromatography retention time (RT) and collisional
cross section (CCS) from ion mobility mass spectrometry, the latter of which is seeing growing
adoption in the ﬁeld. To address these gaps, we present Enveda-180, an open spectral library built
from high-throughput, pooled characterization of 184,330 structurally diverse small molecules,
more than doubling the combined structural coverage of MS/MS open libraries, and more than 5x the
combined open CCS values. Compounds were proﬁled at three collision energies in both positive and
negative ion modes. We describe our proﬁling methods in detail, including the use of ion mobility to
resolve multiple species of the same nominal ion structure. Enveda-180 substantially expands the
chemical space covered by open MS/MS libraries and enables multimodal learning by integrating
retention time, CCS, MS/MS, and metadata within a single resource.
Posted on 4 June 2026 — CC-BY 4.0 — This is a preprint and has not been peer reviewed. Data may be preliminary. — https://
doi.org/10.26434/chemrxiv.15004319/v1

## Page 2

Enveda-180: generation of a large open multimodal
MS/MS and ion mobility spectral library for drug-like
small molecules
Christoph A. Krettler1,†, Tobias Kind1,†, Erik DeBloois1,†, Marie Killian1, John
Prince1, James Taylor1, Yojana Gadiya1, Pelle Simpson1, Sarah Haynes1, Daniel
Domingo-Fernández1, August Allen1, Viswa Colluru1, David Healey1,*
1.
Enveda Therapeutics, Inc., 5700 Flatiron Parkway, Boulder, CO, 80301, USA
† These authors contributed equally to this work.
*Corresponding author: David Healey. Enveda Therapeutics, Inc., 5700 Flatiron Pkwy, Boulder, 
CO 80301, United States. Email: david.healey@enveda.com 
Abstract
Small-molecule characterization depends heavily on annotated MS/MS spectral libraries for
reference matching and, in the case of open-source libraries, for training machine-learning-
based structure elucidation. A primary bottleneck is the scarcity of such open data: current
libraries such as GNPS, MSnLib, and MassBank, combined, contain spectra for approximately
150,000 unique compounds, representing a small fraction of known chemical space. These
libraries are also sparse in complementary measurements such as liquid chromatography
retention time (RT) and collisional cross section (CCS) from ion mobility mass spectrometry, the
latter of which is seeing growing adoption in the field. To address these gaps, we present
Enveda-180, an open spectral library built from high-throughput, pooled characterization of
184,330 structurally diverse small molecules, more than doubling the combined structural
coverage of MS/MS open libraries, and more than 5x the combined open CCS values.
Compounds were profiled at three collision energies in both positive and negative ion modes.
We describe our profiling methods in detail, including the use of ion mobility to resolve multiple
species of the same nominal ion structure. Enveda-180 substantially expands the chemical
space covered by open MS/MS libraries and enables multimodal learning by integrating
retention time, CCS, MS/MS, and metadata within a single resource.
1.
Introduction
Tandem mass spectrometry (MS/MS) underpins small-molecule identification across drug
discovery, natural product research, and metabolomics, where both reference-library matching
(Stein, 2012) and machine-learning-based annotation (Dührkop et al., 2019; Dührkop et al.,
2020) depend critically on the size, diversity, and metadata richness of the underlying spectral
resource. Major open libraries, including MassBank (Horai et al., 2010), GNPS (Wang et al.,
1/11

## Page 3

2016), MoNA, and MSnLib (Brungs et al., 2025), collectively cover fewer than 150,000
compounds, a tiny fraction of the more than 100 million structures in PubChem (Kim et al.,
2023). Substantial commercial libraries also exist, including NIST23 (Stein, 2012), METLIN
(Uritboonthai, 2026), Bruker MetaboBASE (Bruker Daltonics), Thermo's mzCloud/mzVault
(Thermo Fisher Scientific), and SCIEX/Wiley tandem-MS libraries (Wiley), but do not allow
large-scale machine learning. At the same time, the growing adoption of ion mobility mass
spectrometry has not been matched by open multimodal resources: extant CCS databases,
CCSBase (Ross et al., 2020), AllCCS2 (Zhang et al., 2023), and METLIN-CCS (Baker et al.,
2023) remain orders of magnitude smaller than MS/MS libraries and rarely combine MS/MS,
CCS, and retention time for the same compounds (see Supplementary Table 1 for a
comparison across resources).
Here we present Enveda-180, an open spectral library generated through high-throughput,
pooled LC-MS/MS profiling of 184,330 structurally diverse small molecules from the Enamine
collection, covering 1,158,293 MS/MS spectra, of which 96% carry CCS values. Enveda-180
captures more than double the combined coverage of existing open MS/MS libraries, is 5x
larger than existing open CCS libraries, and integrates retention time, collision cross-section,
and MS/MS spectra at three collision energies in both polarities within a single resource.
Enveda-180 is also the first large-scale resource to publish multiple CCS values for nominal ion
structures, resolving multiple species that would otherwise be conflated in conventional ion
mobility workflows. 
2.
Methods
2.1.
Dataset
The HLL-200 hit locator library was purchased from Enamine US Inc. (Monmouth Junction, NJ
08852) and consists of 200,000 plated compounds in 10 µL of 10 mM DMSO solution.
Compounds were diluted to their final concentrations with a Beckman Coulter Echo 655
acoustic liquid handler. The HLL-200 library is a subset of the full Enamine screening collection,
comprising over 4.7 million compounds, designed to maximize scaffold coverage for primary-
screening campaigns and covering lead-like and medicinal chemistry compounds. Ultimately,
our multi-stage quality curation workflow, described in the next subsection, yielded a refined
library of 184,330 unique small molecules.
Two structural uniqueness facts motivate the design of the conducted multimodal
acquisition. First, the 184,330 profiled compounds map to 22,269 distinct molecular formulae,
an average of approximately eight isomeric compounds per formula, whereby MS1 mass alone
would, in principle, place each profiled compound in a candidate set of comparable size before
considering any extra-library matches; this is the primary argument for acquiring MS/MS at
multiple collision energies. Second, while all 184,330 records yield unique full InChIKeys, only
183,476 unique first-block connectivity hashes are observed; the residuals correspond to
compound pairs related as stereoisomers, which conventional MS/MS cannot generally resolve
but which ion-mobility-derived CCS measurements can disambiguate. More details about the
2/11

## Page 4

library and an analysis of its structural diversity can be found in Supplementary Text 1 and
Supplementary Figure S1. The released dataset is available at Zenodo
(https://doi.org/10.5281/zenodo.20436851) in several formats (mgf, msp, jsonl, and parquet), at
multiple levels of data processing and cleaning, along with the corresponding metadata and raw
acquisition files (Supplementary Table 2). 
2.2.
Data generation/profiling
LC-MS/MS untargeted data were acquired in both positive and negative ionization modes on
Bruker timsTOF Pro2 and timsTOF HT mass spectrometers (Bruker Daltonics, Bremen,
Germany), an ion mobility quadrupole–time–of–flight instrument (operated with timsControl
v.6.0.0.5). Full-scan spectra were collected over m/z 20–1300 with a quadrupole low-mass
cut-off at m/z 20. The parallel accumulation–serial fragmentation (PASEF) mode was used for
MS/MS precursor selection. The mobility range was set from 0.3 to 1.45 V·s·cm ². A modified
⁻². A modified
Python plugin MS method available from the mass spectrometer vendor, Bruker, was used to
duplicate MS/MS frames across three different collision energies per set of selected precursors
(20, 40, 60 eV). The samples were introduced into the MS system using heated electrospray
ionization (HESI) at 300°C and a capillary voltage of 4500V in both positive and negative
ionization modes. Sample introduction was performed on a Waters ACQUITY H-Class UPLC
system using mobile phases of water and acetonitrile containing 0.1% formic acid on a Waters
Acquity Premier BEH C18 reverse phase column with dimensions of 2.1mm x 50mm with 1.7um
particle size (SKU: 186009455). The gradient progresses linearly from 5% to 95% acetonitrile
over 5.5 minutes, followed by reequilibration to 5% acetonitrile for a total run time of 7 minutes.
The flow rate was 0.5mL per minute with an injection volume of 5uL. To control for carryover,
solvent blanks (methanol) were injected every 12 injections throughout the entire queue. Quality
control mixes containing the Waters LC/MS QC reference standard (SKU: 186006963) were
used in each batch to monitor retention time shifts across hundreds of runs and to externally
validate mass accuracy values. LC-MS runs with failed mass accuracies and uncorrectable
retention time shifts were excluded.
2.3.
Data processing 
We developed an automated, Prefect-orchestrated (https://www.prefect.io/) computational
pipeline for constructing curated tandem mass spectrometry spectral libraries from raw high-
resolution mass spectrometry data acquired on Bruker timsTOF instruments. The workflow
supports multiple acquisition modes, including single-compound and pooled liquid
chromatography tandem mass spectrometry (LC-MS/MS) and single-compound direct infusion.
It processes positive- and negative-mode electrospray ionization data in parallel across five
sequential stages. 
Based on Echo robotic source plate design, we decided on thirteen major LC-MS/MS
measurement campaigns. Each campaign had 384 pools, each containing 40 compounds.
Pools were designed to avoid isobaric mass overlap. This yielded roughly 5,000 pools and, in
total, 10,000 LC-MS/MS files covering positive and negative ionization modes, which were
processed using Prefect-managed distributed computing. First, raw signal tables (MS1
3/11

## Page 5

precursor ions, MS2 fragmentation events, and associated frame-retention-time metadata) are
retrieved from a Databricks lakehouse and merged with compound-pool metadata, which supply
molecular formulae, SMILES representations, and InChIKeys for each analyte (Figure 1a). 
Second, targeted spectral extraction computes expected precursor mass-to-charge ratios
for every adduct–isotope combination drawn from a curated list of fourteen common adducts
(Supplementary Table 3) within a ±5 ppm tolerance window, retrieves matching MS1 and MS2
signals, determines a retention-time envelope from observed precursor intensity, merges
fragmentation events across micro-scans, and centroids the time-of-flight signal into discrete
peaks by intensity-weighted averaging; for each MS2 fragmentation event, the corresponding
MS1 mobilogram is extracted within the event's ion-mobility isolation window and precursor m/z
(±5 ppm), and an intensity-weighted centroid inverse-mobility value is computed per event from
this MS1-linked mobilogram. Distinct ion-mobility species are then detected by merging
overlapping isolation windows across events: events whose windows overlap are grouped
together, and each group yields a single species with an intensity-weighted centroid 1/K and
₀ and
total intensity; the highest-intensity species is reported as the primary precursor inverse mobility,
from which the collision cross-section is derived (Figure 1b). 
Third, extracted spectra are submitted in batches to the SIRIUS (Dührkop et al., 2019)
structure-elucidation service, deployed on Azure compute (Figure 1c). In explain mode, SIRIUS
scores a given molecular formula against the observed fragmentation spectrum and isotope
pattern; in predict mode, it proposes candidate formulae de novo. The service returns
fragmentation-tree scores, isotope-pattern scores, explained-intensity fractions, and candidate
molecular formulae. 
Fourth, annotated spectra undergo multi-criteria quality curation: spectral-quality metrics
(normalized spectral entropy, precursor-to-fragment intensity ratio), precursor-integrity checks
(unfragmented-precursor signal), and chemical-consistency validation (round-trip InChIKey
verification via RDKit (v2026.03.1) (Landrum, 2016)) are evaluated, and only spectra exceeding
all thresholds (SIRIUS score > 3.5, explained intensity > 30%, ≥ 3 peaks, minimum base peak
intensity > 1,000, precursor mass error < 20 ppm) are retained. Finally, curated spectra are
exported as line-delimited JSON, with each record comprising approximately forty fields
spanning compound identification, spectral data, chromatographic context, ion-mobility
characterization, and provenance metadata, and are deposited to Azure Blob Storage for
downstream consumption and warehouse ingestion.
4/11

## Page 6

Figure 1. Enveda-180 library building workflow. a) Workflow overview. LC-MS/MS data for over 180,000 unique compounds is
collected and processed using a Prefect-orchestrated pipeline to calculate retention times, CCS values, and MS2 spectra for each
compound. b) CCS value calculation. Collect mobilograms for each ion-mobility isolation window and precursor m/z (±5 ppm) and
group overlapping isolation windows. The highest-intensity peak is used to calculate the CCS value, and the other peaks provide
secondary CCS values. c) MS2 spectra preparation and cleaning. MS2 spectra and other properties are scored with SIRIUS, and
only spectra that exceed thresholds are included in the dataset. 
2.4.
Analyses
We compared dataset coverage for both MS2 spectra and CCS values using the first InChIKey
block. Our comparison set of open libraries includes GNPS (Wang et al., 2016), MoNA,
MassBank (Horai et al., 2010), MSnLib (Brungs et al., 2025), MassSpecGym (Bushuiev et al.,
2025), and Spectraverse (Gupta et al., 2025).
We implemented the scripts and notebook in Python version 3.10. We leveraged open-
source libraries, including NumPy (Harris et al., 2020), pandas (McKinney, 2010), SciPy
(Virtanen et al., 2020), and RDKit (Landrum, 2016). We employed TMAP (Probst & Reymond,
2020) for chemical space projection, Seaborn (Waskom, 2021) and Matplotlib (Hunter, 2007) for
5/11

## Page 7

visualization, and Biorender for improving figures. Data analysis and visualizations are included
in Jupyter notebooks on GitHub (http://github.com/enveda/enveda-180). 
3.
Results
Figure 2. Compound diversity analysis and RT vs CCS plots. a) TMAP projection, using Morgan fingerprints, of the chemical
space covered by the Enveda-180 dataset and other open MS2 libraries (GNPS, MoNA, MassBank, MS nLib, MassSpecGym, and
Spectraverse). b) The CCS values included in Enveda-180 expand the open knowledge base by a factor of 5. c) The CCS values
and molecular weight scatterplot show two trendlines corresponding to monomers and dimers, similar to those observed in other
CCS databases. d) Comparison of retention times and CCS values for pairs of structural isomers (pairs arbitrarily assigned
designation A or B). e. Examples of structural isomer pairs that can be resolved using retention time, CCS, or a combination of both.
f. An example chromatogram and mobilogram where two distinct precursor species were resolved along the ion mobility axis at the
same nominal m/z and retention time. The corresponding MS2 spectrum for each ion mobility point is overlaid on the plot.
The Enveda-180 release comprises 1,158,293 curated MS/MS spectra acquired for 184,330
unique compounds across 14 adducts and both ionization polarities. This represents a doubling
of structural coverage relative to preexisting open databases.  To probe chemical-space overlap
with existing databases, we conducted a TMAP embedding of Morgan (r2) fingerprints of both
Enveda-180 and existing databases (GNPS, MoNA, MassBank, MSnLib, MassSpecGym, and
Spectraverse), and demonstrate that Enveda-180 significantly expands chemical coverage into
drug-like chemical space only sparsely covered by existing MS/MS libraries (Figure 1a), with
very minimal structural overlap from existing open CCS libraries (Figure 2b).  
Singly-protonated and singly-deprotonated species ([M+H]+ and [M-H]-) jointly account for
approximately 67% of all spectra, with proton-bridged dimers ([2M+H]+, [2M-H]-, Figure 2c) and
6/11

## Page 8

sodiated adducts ([M+Na]+, [2M+Na]+) providing further coverage of the kinds of ions routinely
observed in untargeted LC-MS workflows. Each compound is profiled, on average, by 6.3
spectra (median 6, 95th percentile 12 spectra), and 99.3% of compounds are represented by
two or more spectra. At the level of compound-adduct-polarity triples, 78.3% cover the full {20,
40, 60} eV collision-energy ladder used for acquisition (Supplementary Figure S5), with partial-
ladder regimes accounting for the remainder, whereby uniform CE coverage at the precursor
level is the rule rather than the exception in the released library.
One feature of Enveda-180 relative to existing open MS/MS libraries is the co-registration
of retention time and ion mobility, along with the tandem mass spec library for every compound.
This data is particularly useful for developing models to resolve isobars and isomers in complex
samples. Enveda-180 contains 12,754 molecular formulas that are represented by at least two
distinct isomers. To probe the additional resolving power of CCS and RT on isomers, we
analyzed 1,000 random isomer pairs. Of those, we found just under half (48.3%) generated
peaks that are unresolvable by either retention time (<4s) or ion mobility (2% relative) alone.
With both modalities measured, however, 94.5% are resolvable (Figure 2e).
Two analyte-level properties separate Enveda-180 from existing open libraries. First, ion
mobility consistently resolves multiple distinct precursor species at the same nominal m/z and
retention time, even (Figure 2f). Among the 1,115,892 spectra with at least one valid CCS
measurement (96.3% of the release), 56.0% carry two or more mobility-resolved species, and
31.5% carry three or more, with a median inter-species ΔCCS of 11.8 Å² (6.6% of the primaryCCS of 11.8 Å² (6.6% of the primary
CCS) and a 95th percentile of 82.5 Å² (46.7%). These secondary peaks presumably correspond
to a mixture of several species, including monomer-dimer pairs sharing the same m/z,
protomers, stereoisomers, and conformational families (Supplementary Figure S6).
Second, the CCS values we derive consistently overlap with external sources
(Supplementary Figure S7) and with predictions from established machine-learning models.
On the 229,782 (InChIKey-14, adduct) overlaps with our ML-predicted CCS reference, the
median absolute relative error is 1.93% for [M+H]+ (n = 156,225, MAE = 5.72 Å²), 2.19% for [M-
H]- (n = 64,879, MAE = 6.66 Å²), and 2.89% for [M+Na]+ (n = 8,678, MAE = 12.45 Å²), whereby
approximately half of all protonated species (51.6%) fall within the ±2% accuracy regime
typically reported for stepped-field drift-tube measurements. Residual discrepancies are
concentrated in the sodiated subset, which is consistent with the smaller training-set
representation of sodium adducts in the underlying CCS predictors.
Beyond scale and orthogonal coverage, the multi-stage curation pipeline (Section 2.3)
materially improves spectral quality. The rank-1 SIRIUS fragmentation tree explains a median of
88.6% of the total fragment intensity per spectrum, with 91.4% of spectra exceeding the 70%
explained-intensity threshold typically pursued by manual annotators and 98.1% exceeding the
50% threshold. Normalized spectral entropy shows a median of 0.44, and the joint distribution of
explained intensity against entropy (Supplementary Figure S8) confirms that high-information
spectra (low entropy, high explained intensity) populate the same region of the plane.
7/11

## Page 9

4.
Discussion
Machine-learning-based small-molecule annotation requires large-scale, open-access paired
structure-spectrum data. Enveda-180 contributes substantially to both axes. It more than
doubles open MS/MS structural coverage and is roughly six times the size of existing public
CCS resources. A distinguishing feature is the co-registration of four complementary modalities:
MS/MS at three collision energies in both polarities, CCS, retention time, and MS1 isotope
pattern. No current large, open library provides all four together. We anticipate this will enable
multi-task and multi-view machine learning at a scale no open resource has previously
supported, as well as reduce false discoveries through combining evidence across modalities.
A further distinguishing feature is the resolution and reporting of multiple ion mobility peaks
per nominal ion structure. Among compounds with valid CCS measurements, 56.0% carry two
or more mobility-resolved species at the same nominal m/z and retention time. The dataset
thereby enables, for the first time, scaled systematic studies of the distribution of alternative ion
species with the same mass but different ion mobility, such as protomers, isomers, conformers,
and invites the development of models that condition on or jointly predict the species distribution
rather than a single point estimate.
Several limitations of the data should be acknowledged. Pooled acquisition introduces a
finite risk of chimeric spectra, even when ion mobility is coupled to LC separations. This is
partially mitigated by our quality curation pipeline, though additional spectral entropy filtering is
advisable for the highest-fidelity applications. Retention times are instrument- and gradient-
specific and require normalization for cross-laboratory use. There are several compounds in the
library that were not well retained on the C18 reversed-phase column, eluting very early, but
also show an expected spread in the CCS dimension. 
The measured CCS values are derived from calibrated 1/K reference points, rather than
₀ and
being absolute measurements equivalent to stepped-field DTIMS determinations. Because of
the library's sheer size, we were unable to run technical replicates of the measurements. While
overlapping compounds largely agree with their corresponding METLIN-CCS values
(Supplementary Figure S5), applications requiring high accuracy in CCS values should
routinely use calibration procedures and quality control standards to verify performance and,
whenever possible, compare against externally available experimental data. 
Compositionally, Enveda-180 spans drug-like synthetic medicinal-chemistry scaffolds,
making it particularly useful for drug discovery, pharmacokinetics, exposomics, and
environmental chemistry. Whether it transfers productively to natural-product structure
prediction is, in our view, one of the more interesting open questions the dataset raises: it is
several-fold larger than any open in-domain natural-product corpus, leaving substantial room for
net-positive transfer even under significant domain shift; whether that potential can be realized
awaits careful experimentation.
We release Enveda-180 in full and open-sourced: the processed library, the raw timsTOF
acquisitions, along with the orchestration pipeline under the CC BY 4.0 and MIT licenses,
8/11

## Page 10

respectively, so the community can adopt the dataset directly, re-derive it under alternative
processing criteria, or extend it by profiling additional compound collections. We hope this
dataset will serve as a durable resource for structure prediction, ion mobility modeling, and
multimodal machine learning in small-molecule science.[References removed]

Acknowledgements
We acknowledge Enamine for their support in releasing this data. Figures 1 and 2 were created
using BioRender.com. 
Competing interests
All authors were employees or contractors of Enveda Therapeutics Inc. during the course of this
work and have a real or potential ownership interest in the company. 
Data and code availability
Enveda-180 is available at Zenodo (https://doi.org/10.5281/zenodo.20436851) under the CS BY
4.0 license. The raw .d files are available at MassIVE under (<pending upload>). The code to
reproduce our work is available at GitHub (https://github.com/enveda/enveda-180) under the
MIT license. 
11/11



# Supplementary Information

# 2026-krettler-enveda-180-timstof-msms-ion-mobility-library-supplement

## Page 1

 
Supplementary Information for 
1 
Enveda-180: generation of a large open multimodal MS/MS 
2 
and ion mobility spectral library for drug-like small molecules 
3 
Christoph A. Krettler1,†, Tobias Kind1,†, Erik DeBloois1,†, Marie Killian1, John 
4 
Prince1, James Taylor1, Yojana Gadiya1, Pelle Simpson1, Sarah Haynes1, Daniel 
5 
Domingo-Fernández1, August Allen1, Viswa Colluru1, David Healey1,* 
6 
1. Enveda Therapeutics, Inc., 5700 Flatiron Parkway, Boulder, CO, 80301, USA 
7 
† These authors contributed equally to this work. 
8 
*Corresponding author: David Healey. Enveda Therapeutics, Inc., 5700 Flatiron Pkwy, Boulder, 
9 
CO 80301, United States. Email: david.healey@enveda.com  
10 
Supplementary Text 
11 
Supplementary Text 1. Details of the HLL-200 hit locator library and 
12 
analysis of its structural diversity.  
13 
The HLL-200 hit locator library is a widely used library for high-throughput screening (HTS) 
14 
campaigns across a broad spectrum of therapeutic areas, specifically aimed at identifying high-
15 
quality starting points for drug discovery. This is reflected in the lead-like molecular properties, 
16 
with MW (235-500 Da), clogP (0-4.5), and TPSA (30-150), leaving room for medicinal chemists 
17 
to improve these properties. The library includes heterocyclic-rich small-molecule drug-like 
18 
compounds, including fused polar heteroaromatic scaffolds, basic nitrogen-containing amine 
19 
scaffolds, and more three-dimensional spirocyclic/chiral analogs. While the library was designed 
20 
to maximize scaffold coverage for primary-screening campaigns, we re-purposed this library as 
21 
an MS/MS, RT, and CCS reference library to provide spectra for the kind of synthetic and drug-
22 
like chemistry that many public libraries (GNPS, MoNA, MassBank) do not cover yet, with the 
23 
exception of the recent MSnLib library (Brungs et al., 2025) that includes mostly synthetic drug-
24 
like molecules.  
25 
To characterize the library quantitatively, the vendor SDF was parsed with RDKit v2026.03.1 
26 
(Landrum, 2016), whereby per-compound canonical SMILES, full and connectivity-only 
27 
(InChIKey-14) identifiers, molecular formulae, generic Bemis–Murcko scaffolds (Bemis & Murcko, 
28 
1996), and a panel of physicochemical descriptors were computed and released as 
29 
hll200_compound_descriptors.parquet alongside the spectral artefacts; all numbers 
30 
given below refer to the 184,330-compound subset for which curated MS/MS spectra were 
31 
retained after the multi-criteria curation pipeline described in Data processing. The 
32

## Page 2

 
physicochemical panel (Supplementary Figure S1) confirms the bound lead-like character 
33 
anticipated from the vendor specification, with calculated logP (Wildman & Crippen, 1999) 
34 
centered at 2.3 and topological polar surface area (Ertl et al., 2000) at 67 Å², and median 
35 
hydrogen-bond donor, hydrogen-bond acceptor, rotatable-bond, and ring counts of 1, 4, 4, and 3, 
36 
respectively. Heteroatom content is in line with the heterocyclic-rich chemistry emphasized in the 
37 
library design, with the median compound carrying three nitrogens and two oxygens, and 
38 
approximately one-third of compounds carrying at least one halogen, predominantly fluorine or 
39 
chlorine. 
40 
Structural diversity was further characterized at the scaffold and three-dimensional shape 
41 
levels. Bemis–Murcko scaffold analysis yielded 90,445 unique generic scaffolds across the 
42 
profiled set, of which 64,443 (71.3%) are populated by a single compound; the most common 
43 
scaffold (unsubstituted benzene) accounts for 1.37% of the library, and the ten most common 
44 
scaffolds together for 3.17% (Supplementary Figure S2). Three-dimensional shape, assessed 
45 
by generating a single ETKDG conformer (Riniker & Landrum, 2015) for a deterministic 5,000-
46 
compound subsample and computing normalised principal-moment-of-inertia ratios, has medians 
47 
of NPR1 = 0.17 and NPR2 = 0.93, placing the typical compound near the rod vertex of the 
48 
standard PMI triangle (Supplementary Figure S3); the distribution nevertheless extends 
49 
appreciably toward the sphere vertex, and the median fraction of sp³ carbons across the profiled 
50 
set is 0.44, which together indicate that the library is not exclusively composed of flat-aromatic 
51 
chemistry. Continuous drug-likeness (QED; Bickerton et al., 2012) has a median of 0.85 with an 
52 
inter-quartile range of 0.78 to 0.89 (Supplementary Figure S4), placing the bulk of the library 
53 
within a narrow band near the QED upper bound. Collectively, the combination of broad scaffold 
54 
coverage, substantial formula degeneracy, predominantly elongated three-dimensional geometry 
55 
with appreciable non-aromatic content, and tightly concentrated high drug-likeness makes the 
56 
HLL-200 library a well-matched substrate for the construction of an open MS/MS, RT, and CCS 
57 
reference resource, whereby each acquired spectrum draws from a structurally distinct 
58 
neighborhood of synthetic drug-like chemistry. 
59 
 
60 
 
61 
 
62 
 
63 
 
64 
 
65 
 
66 
 
67

## Page 3

 
Supplementary Figures 
68 
 
69 
70 
Supplementary Figure S1. Distribution of nine physicochemical descriptors across the 184,330 compounds for which curated MS/MS 
71 
spectra were retained. Panels show, from top-left to bottom-right, molecular weight, calculated logP (Crippen method; Wildman & 
72 
Crippen, 1999), topological polar surface area (Ertl et al., 2000), and counts of hydrogen-bond donors, hydrogen-bond acceptors, 
73 
rotatable bonds, rings (SSSR), aromatic rings, and fraction of sp³ carbons. Distributions are unimodal and concentrated within ranges 
74 
consistent with bounded lead-like chemistry; medians are annotated above each panel and are 330 Da, 2.33, 67.6 Å², 1, 4, 4, 3, 2, 
75 
and 0.44, respectively. Descriptors were computed with RDKit v2026.03.1 (Landrum, 2016). 
76 
 
77

## Page 4

 
 
78 
Supplementary Figure S2. Normalised principal-moment-of-inertia (PMI) plot for a deterministic 5,000-compound subsample of the 
79 
profiled set. A single 3D conformer per compound was generated with the ETKDGv3 algorithm (Riniker & Landrum, 2015) and the 
80 
normalised principal-moment ratios NPR1 = I1 / I3 and NPR2 = I2 / I3 were computed; hexagonal bins are coloured by compound 
81 
density. Triangle vertices correspond to ideal rod-like (0, 1), disk-like (0.5, 0.5), and sphere-like (1, 1) geometries. The distribution has 
82 
medians NPR1 = 0.17 and NPR2 = 0.93, placing the typical compound near the rod vertex; appreciable density extends along the 
83 
rod-to-sphere edge of the triangle, whereas the disk vertex is sparsely populated. 
84 
85 
Supplementary Figure S3. Continuous drug-likeness across the 184,330 profiled compounds. QED (Bickerton et al., 2012) integrates 
86 
molecular weight, logP, polar surface area, hydrogen-bond donor and acceptor counts, rotatable-bond count, aromatic-ring count, and 
87 
structural-alert presence into a single 0–1 score, whereby values approaching 1 correspond to molecules whose property profile is 
88 
most similar to that of approved oral drugs. The Enveda-180 distribution is sharply left-skewed and concentrated near the upper 
89 
bound, with a median of 0.85 and an inter-quartile range of 0.78 to 0.89 (dashed vertical line marks the median). Computed via the 
90 
RDKit QED implementation. 
91

## Page 5

 
 
92 
 
93 
Supplementary Figure S4. Generic scaffold coverage across the 184,330 profiled compounds. (a) Cumulative compound coverage 
94 
as a function of the number of distinct generic Bemis–Murcko scaffolds (Bemis & Murcko, 1996) considered, ranked by per-scaffold 
95 
compound count. The curve rises slowly across the first 1,000 scaffolds and only approaches full coverage at the long-tail right edge, 
96 
whereby 90,445 unique scaffolds are required to cover the profiled set, and 64,443 of these (71.3%) are populated by a single 
97 
compound. (b) Two-dimensional rendering of the twenty-five most populated scaffolds, each annotated with the number and 
98 
percentage of compounds it accounts for. The most common scaffold (unsubstituted benzene) accounts for 1.37% of the library, and 
99 
the ten most common scaffolds together account for 3.17%. 
100 
 
101 
 
102 
 
103 
 
104

## Page 6

 
105 
Supplementary Figure S5. Upset plot summarizing, for each of the 351,024 distinct (InChIKey-14, adduct, polarity) triples in the 
106 
released library, which subset of the three nominal collision-energy rungs ({20, 40, 60} eV) is represented by at least one MS/MS 
107 
spectrum. The top panel reports the number of triples in each subset on a logarithmic scale, with the full ladder {20, 40, 60} eV 
108 
highlighted in orange and partial-ladder subsets shown in purple. The lower matrix encodes subset membership, with filled and 
109 
connected dots indicating that the row's CE rung is included in the column's subset, and the left-hand bars give marginal counts of 
110 
triples for which each individual CE rung is represented at least once. Of the 351,024 triples, 274,817 (78.3%) carry the complete 
111 
three-energy ladder, the next most common regime {40, 60} eV accounts for a further 44,531 (12.7%) of triples, and the remaining 
112 
31,676 triples (9.0%) are distributed across the four singleton and partial-pair regimes together with a small residual subset that 
113 
contributed only out-of-ladder CE values. Marginally, 40 eV is the most uniformly covered rung (338,663 triples, 96.5% of the total), 
114 
followed by 60 eV (323,510 triples, 92.2%) and 20 eV (289,299 triples, 82.4%), whereby coverage at every individual rung exceeds 
115 
80% of triples even when partial-ladder regimes are taken into account. 
116 
 
117

## Page 7

 
 
118 
 
119 
 
120 
Supplementary Figure S6. CCS and RT values for every ion species among 10 groups of molecular formulas, with masses 
121 
corresponding to the proteated monomers.  The large cluster shows the overall distributions of CCS and RT for these isobaric groups.  
122 
In addition, the data make clear two distinct subgroups containing 1) ions with same ion mobility and m/z but much lower retention 
123 
times, highlighting the sensitivity of hydrophobicity-based retention time to rearrangements of the same set of atoms. There is also a 
124 
notable group of CCS values around 280, which corresponds roughly to the ion mobility of most dimers of these same molecules.  
125 
Given that the m/z all correspond to the proteated monomers, this could be an indication of transitory homo- and or hetero-dimerization 
126 
during ion mobility based mass spectrometry. 
127

## Page 8

 
 
128 
Supplementary Figure S7. Agreement of experimental collision cross-section values between Enveda-180 and Metlin-CCS. CCS 
129 
values in METLIN-CCS were compared to primary (highest summed intensity) and secondary (all others) peak CCS values reported 
130 
for a given compound-adduct combination in Enveda-180. We plot the agreement between METLIN’s value and the closest value 
131 
from Enveda-CCS for that compound-adduct above, indicating whether the match was to the primary or a secondary peak. The CCS 
132 
values showed strong agreement, with a Pearson correlation coefficient of 0.8863. 
133 
 
134 
 
135 
 
136 
Supplementary Figure S8. Distributions of two complementary per-spectrum quality measures across all 1,158,293 curated MS/MS 
137 
records in the Enveda-180 release, together with their joint distribution. Left: explained-intensity fraction of the rank-1 SIRIUS 
138 
fragmentation tree, defined as the share of total fragment intensity accounted for by peaks that the tree assigns to a chemically valid 
139 
fragment formula, with a median of 0.89 (dashed line). Middle: normalized spectral entropy (Li et al., 2021), whereby low values 
140 
correspond to clean, informative spectra whose intensity is concentrated in a small number of peaks and high values correspond to 
141 
noisy or near-uniform spectra, with a median of 0.44 (dashed line). Right: joint distribution of the two metrics as a hexagonally-binned 
142 
density, in which the color scale reports the number of spectra per hexagonal bin. Across the release, 98.1% of spectra exceed an 
143 
explained-intensity fraction of 0.5 and 91.4% exceed 0.7, which is the threshold commonly targeted by manual annotators, whereby 
144 
the bulk of the distribution occupies the upper-left region of the joint panel and combines high explained intensity with low to moderate 
145 
spectral entropy, consistent with the multi-stage curation pipeline described in Section 2.3 retaining predominantly high-information 
146 
spectra rather than spectra that are merely abundant. 
147 
 
148 
Supplementary Tables
149

## Page 9

 
Supplementary Table 1. Multimodal coverage of publicly accessible and major commercial small-molecule LC-MS reference libraries. 
For each resource, the table indicates whether tandem mass spectrometry spectra, liquid chromatography retention time, ion-mobility-
derived collision cross-section, and experimental MS1 isotope envelopes (extracted from raw precursor signal during targeted spectral 
extraction, as described in Section 2.3) are provided as primary, machine-readable attributes of each library entry, whereby "Yes" 
denotes that the modality is acquired and reported uniformly across the database, "Partial" denotes that the modality is recorded for 
some entries but is not method-standardized and is therefore of limited use for cross-laboratory training of predictive models without 
per-method normalization, and "No" denotes that the modality is not provided. The "Open access" column distinguishes resources for 
which programmatic bulk download is publicly available from commercial libraries, which are listed for completeness but are not 
redistributable. Compound counts refer to unique compounds rather than spectra and reflect approximate figures at the time of writing; 
counts are further restricted to the LC-MS portion of each resource, whereby the gas-chromatography electron-ionization subsets of 
MassBank, MoNA, and the NIST EI mass spectral library are excluded since they fall outside the chromatographic regime adopted by 
Enveda-180. Across this comparison, Enveda-180 is the only resource that integrates all four modalities within a single, internally 
consistent acquisition campaign, thereby enabling multimodal learning architectures that combine orthogonal evidence streams for 
compound identification, false-discovery-rate control, and predictive modelling of compound-specific physicochemical properties 
including retention time and collision cross-section. 
Dataset 
MS/MS 
Retention 
time (RT) 
Collision 
cross 
section 
(CCS) 
MS1 isotope 
envelope 
(experiment
al, 
extracted) 
Open 
access 
Unique 
compoun
ds– LC-
MS only 
(approx.) 
Notes 
MassBank 
(Horai 
et 
al., 
2010) 
Yes 
Partial 
No 
No 
Yes 
~20,000 
RT recorded for some 
entries but not method-
standardised; 
GC-EI-MS 
portion 
excluded 
from 
compound count. 
GNPS 
/ 
MassIVE (Wang 
et al., 2016) 
Yes 
Partial 
No 
No 
Yes 
~40,000 
RT recorded for some 
entries but not method-
standardised. 
MoNA 
Yes 
Partial 
No 
No 
Yes 
~20,000 
Aggregates 
MassBank 
and other sources; GC-EI-
MS portion excluded from 
compound count. 
MSnLib (Brungs 
et al., 2025) 
Yes (MSn) 
No 
No 
No 
Yes 
62,392 
Multi-stage 
MSn 
acquisition. 
(v7) 
https://zenodo.org/records
/16984129 
METLIN-CCS 
(Baker et al., 
2023) 
No 
No 
Yes 
No 
Yes 
(registration 
required) 
~27,000 
Programmatic 
bulk 
download not offered. 
Unified 
CCS 
compendium 
(Picache et al., 
2019) / AllCCS / 
CCSbase 
No 
No 
Yes 
No 
Yes 
~2,000-
12,000 
each 
CCS-only resources; sizes 
vary by database. 
NIST 
(LC-
MS/MS library) 
Yes 
No 
No 
Partial 
No 
(commercial
) 
~30,000 
GC/MS (70 eV EI) library 
is separate and excluded 
here. 
mzCloud 
Yes 
No 
No 
Yes 
No 
(commercial
) 
~38,000 
LC-MS focused.

## Page 10

 
FragHub 
Yes 
- 
- 
- 
Yes 
302,616  
LC-MS 
collection 
from 
public 
DBs: 
MSnlib,GNPS2,,MoNA,M
assBank,Metaboanalyst 
Enveda-180 
(this work) 
Yes (3 CEs 
x 
2 
polarities) 
Yes 
Yes 
Yes 
Yes 
184,330 
Only resource integrating 
MS/MS, RT, CCS, and 
experimental MS1 isotope 
envelopes in a single 
internally 
consistent 
campaign.

## Page 11

 
Supplementary Table 2. Per-spectrum fields shipped with each MS/MS record in the released jsonl, parquet, MGF, and MSP 
1 
artefacts, organized into six functional groups: (i) compound identity (title, inchikey, molecular_formula, smiles); (ii) precursor 
2 
characterization including the experimental MS1 isotopic envelope (precursor_mz, precursor_charge, precursor_intensity, adduct, 
3 
adduct_formula, ion_mode, isotopic_envelope); (iii) fragment-spectrum content (mzs, intensities, num_peaks, collision_energies, 
4 
collision_energies_merged, normalized_spectral_entropy); (iv) chromatographic and ion-mobility context (retention_time, ccs, 
5 
ccs_species); (v) instrument and method context (instrument, instrument_type, sample_inlet, column_type); and (vi) SIRIUS-derived 
6 
rank-1 
annotation 
and 
scoring 
(num_explained_peaks, 
explained_intensity, 
median_mass_error_fragment_peaks_ppm, 
7 
median_absolute_mass_error_fragment_peaks_ppm, mass_error_precursor_ppm, sirius_molecular_formulas). For each field, the 
8 
table lists the column name, the underlying Arrow data type, and a one-line description of its content. Missing CCS and ion-mobility 
9 
values are encoded as null rather than as the upstream -1 sentinel, and centroid fragment m/z and intensity arrays (mzs and intensities) 
10 
are guaranteed to be of equal length and ordered by ascending m/z. The MGF and MSP exports carry the same per-spectrum content 
11 
as the parquet artifact and differ only in serialization, whereby string keys are uppercased, and array fields are flattened into the 
12 
format-specific encoding (see Section 2.3 and the release documentation for byte-level details). 
13 
Column name 
Type 
Description  
precursor_mz 
double 
Precursor m/z 
num_explained_peaks 
int64 
Number of fragment peaks explained (SIRIUS). 
explained_intensity 
double 
Fraction of total fragment intensity explained (SIRIUS). 
median_mass_error_fragment_
peaks_ppm 
double 
Signed median ppm error on explained fragments (SIRIUS). 
median_absolute_mass_error_f
ragment_peaks_ppm 
double 
Absolute version of the above (SIRIUS). 
mass_error_precursor_ppm 
double 
ppm error on the precursor (SIRIUS). 
sirius_molecular_formulas 
list<string> 
Molecular formulas of fragment peaks (SIRIUS). 
title 
string 
Original Enveda MS title; replaced by enveda_NNNNNN on export. 
inchikey 
string 
Full InChIKey (27 chars). 
molecular_formula 
string 
Neutral molecular formula derived from SMILES. 
smiles 
string 
Canonical SMILES of the registered Enamine compound. 
adduct 
string 
Adduct notation, e.g. [M+H]+, [M+Na]+, [M-H]-. 
adduct_formula 
string 
Adduct-ion formula (with the adduct species attached). 
ion_mode 
string 
Positive / Negative. 
precursor_charge 
int64 
Net charge (+1, -1). 
isotopic_envelope 
list<list<double>> 
Per-isotopologue [mz, relInt] arrays (M, M+1, M+2, M+3). 
collision_energies 
list<int64> 
List of CE level(s) merged into this centroided spectrum. 
collision_energies_merged 
bool 
True if multiple CE were merged. 
precursor_intensity 
double 
Apex intensity of the precursor in the MS1 frame. 
ccs_species 
list<double> 
Per-species CCS values. 
ccs 
double 
Collision cross section computed from 1/K0 via Bruker calibration. 
retention_time 
double 
Chromatographic peak apex RT (seconds). 
num_peaks 
int64 
Length of m/z values 
mzs 
list<double> 
Centroid fragment m/z array (noise-floor filtered). 
intensities 
list<int64> 
Fragment intensities (parallel to m/z values). 
instrument_type 
string 
Instrument family (TIMS-TOF MS).

## Page 12

 
sample_inlet 
string 
Inlet description (LC etc.). 
instrument 
string 
Instrument model. 
column_type 
string 
LC column identifier. 
normalized_spectral_entropy 
double 
Normalised spectral entropy (Li et al. 2021). 
 
14 
Supplementary Table 3. Adducts used for targeted spectral extraction in the Enveda-180 pipeline. For each acquired LC-MS/MS file, 
15 
theoretical precursor m/z values were computed for every adduct–isotope combination listed below and matched to observed MS1 
16 
features within a ±5 ppm tolerance. M denotes the monoisotopic neutral mass of the analyte. Mass values for protonation and 
17 
deprotonation account for electron mass; chloride and bromide masses correspond to the most abundant isotopologues (³⁵Cl, ⁷⁹Br). 
18 
FA = formic acid (CH₂O₂); Hac = acetic acid (C₂H₄O₂). All ions are singly charged; the radical cation [M]⁺• is reported in positive mode 
19 
only. 
20 
Ion mode 
Adduct 
Description 
Theoretical m/z 
Positive 
  
  
  
  
  
[M+H]⁺ 
Protonated molecule 
M + 1.00728 
[M+Na]⁺ 
Sodium adduct 
M + 22.98922 
[M+NH₄]⁺ 
Ammonium adduct 
M + 18.03383 
[M+K]⁺ 
Potassium adduct 
M + 38.96316 
[2M+H]⁺ 
Proton-bridged dimer 
2M + 1.00728 
[2M+Na]⁺ 
Sodiated dimer 
2M + 22.98922 
Negative 
  
  
  
  
  
  
  
[M−H]⁻ 
Deprotonated molecule 
M − 1.00728 
[M+Cl]⁻ 
Chloride adduct 
M + 34.96940 
[M+Br]⁻ 
Bromide adduct 
M + 78.91889 
[M−H+FA]⁻ 
Formate adduct 
M + 44.99820 
[M−H+Hac]⁻ 
Acetate adduct 
M + 59.01385 
[2M−H]⁻ 
Deprotonated dimer 
2M − 1.00728 
[2M−H+FA]⁻ 
Formate-bridged dimer 
2M + 44.99820 
[2M−H+Hac]⁻ 
Acetate-bridged dimer 
2M + 59.01385 
  
21

## Page 13

 
[References removed]
