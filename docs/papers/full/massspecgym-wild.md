<!-- Source: https://arxiv.org/abs/2606.19624v2 (v2, 29 Oct 2026; v1 17 Jun 2026); converted on 2026-11-19 from the reading-list edition ~/Documents/repositories/reading-list/markdown/2026-liu-massspecgym-in-the-wild/paper.md (exact-version arXiv HTML v2) by stripping inline HTML and converting the 16 HTML tables to pipe tables; references removed; no venue stated. Rows the authors print in gray (inflated, leaky or excluded from the corrected ranking) are marked "(gray row)"; single gray cells "(gray)". Figure images are not inlined: Fig. 1 (paper counts by audit outcome) and Fig. 2 (decoder leakage: a, per-compound top-1 by max Tanimoto to encoder+decoder training sets; b, memorisation example; c, accuracy vs exclusion threshold) are in the reading-list assets and visual.md; values read from them are in ../massspecgym-wild.md. Footnotes appear inline where the HTML placed them. Math is kept as LaTeX source in backticks where it could not be rendered as plain symbols. -->


# MassSpecGym in the Wild:

Uncovering and Correcting Evaluation Pitfalls in AI-Driven Molecule Discovery

Hongxuan Liu^1,*  Roman Bushuiev^2,3,*  Ivy Lightheart^4,*  Mrunali Manjrekar^1  Anton Bushuiev^2,3

Magdalena Lederbauer^1  Filip Jozefov^2  Yinkai Wang^5  Soha Hassoun^5  Josef Sivic^3

James Taylor^4  Runzhong Wang^1  David Healey^4,†  Tomáš Pluskal^2,†  Connor W. Coley^1,†

^1Massachusetts Institute of Technology  ^2Institute of Organic Chemistry and Biochemistry of the Czech

Academy of Sciences  ^3Czech Institute of Informatics, Robotics and Cybernetics, Czech Technical

University in Prague  ^4Enveda Biosciences  ^5Tufts University

*Correspondence to:* david.healey@enveda.com; tomas.pluskal@uochb.cas.cz; ccoley@mit.edu

^* Equal contribution.  ^† Corresponding authors.

###### Abstract

Reliable benchmarking is critical for developing machine learning models for tandem mass spectrometry (MS/MS)-based molecule discovery. Subtle issues in experimental design and model evaluation procedures can degrade the trustworthiness of such benchmarks and lead to erroneous conclusions. We conduct a thorough review of model evaluation issues in the recent MS/MS machine learning literature, using the standard MassSpecGym benchmark suite as a case study to illustrate the impact of these issues. We find evaluation issues in at least 18 of 26 papers reporting MassSpecGym benchmark results in the first year of its adoption. We isolate three classes of failures: (i) data leakage, (ii) shortcut learning, and (iii) implementation bugs and metric divergence. Through extensive experimentation and code replication, we quantify the impact of these issues and show how they corrupt the evaluation standards MassSpecGym was designed to enforce. We distill our findings into recommendations generalizable to MS/MS challenges, benchmarks, and custom evaluation setups. We also release MassSpecGym v1.5, an implementation of our recommendations in the MassSpecGym benchmarking suite which addresses the failure modes identified in this audit. MassSpecGym v1.5 is publicly available at https://github.com/pluskal-lab/MassSpecGym.

## 1 Introduction

[Figure image; see visual.md]

Figure 1: Distribution of 34 papers utilizing MassSpecGym, grouped by primary audit outcome. Benchmarking issues are pervasive throughout the first year of MassSpecGym adoption. Eight papers (gray bar) used MassSpecGym as a dataset, not as a benchmark.

Machine learning is rapidly advancing the discovery and identification of small molecules given their tandem mass spectra (MS/MS) [1]. Public benchmarks are central to this progress because they enable standardized and reproducible comparison across methods. This is especially important for molecule discovery, as confirming a novel predicted molecular structure is difficult without expensive and low-throughput experiments. [2, 3, 4]. As a result, *in silico* benchmarks serve not merely as convenient proxies, but as the main operational interface through which the field measures progress.

When benchmarks are misused, they silently reward shortcut learning, data leakage, and other causes of overfitting [5, 6, 7]. As benchmark-driven development accelerates, it can be unclear to what extent leaderboard gains reflect genuine progress on the underlying scientific task rather than artifacts of evaluation. The increasing automation of implementation, model reuse, and hyperparameter search further raises the standard required of benchmark design: a benchmark must be sufficiently transparent that optimization against its blind spots does not go undetected [5].

Over the last year, MassSpecGym [8] has quickly emerged as the major benchmarking suite for machine learning in computational metabolomics. MassSpecGym formulates the problem of inferring molecular structures from tandem mass spectra as a set of standardized machine learning tasks, including: (i) the spectrum simulation challenge, in which models predict mass spectra from molecular structures; (ii) the molecule retrieval challenge, in which models identify the most compatible molecule from a candidate set given an observed mass spectrum; and (iii) the *de novo* generation challenge, in which models generate molecular structures directly from a given mass spectrum.

In this paper, we conduct a systematic audit of the MassSpecGym ecosystem. Across 26 papers reporting MassSpecGym results in the first year since its introduction, we identify evaluation issues in at least 18 of them that affect the validity of their conclusions. Our goal is not to critique individual papers, but to characterize recurring failure modes and quantify their impact under corrected evaluation conditions. We organize our findings into three categories:

**1. Data leakage is more complex than a binary predicate.** Data leakage in molecular machine learning admits a gradient of stringency. Splitting on exact structure matches can yield train–test splits where the local chemical space around the test set is densely represented in training. The choice of data splitting criterion encodes a different hypothesis about what generalization in chemical space means [8]. Beyond training data, we identify leakage introduced by shared components that participate in training or inference—such as formula predictors or spectral simulators—as well as data leakage from synthetic data (§4).

**2. Retrieval tasks admit strong shortcuts unrelated to spectral reasoning.** Even with clean train–test splits, discrepancies in molecular candidate sets and composition, such as inconsistent SMILES canonicalization and ranking biases in candidate sets, can enable shortcut learning in retrieval tasks. This can inflate hit rates (recall) to near-perfect levels without the model ever learning meaningful spectrum–molecule relationships, or in some cases without any spectral input at all (§5).

**3. Metric and implementation divergence propagates silently across codebases.** Errors and implementation inconsistencies in shared encoders, inference scripts, and metric implementations are often reused unchecked and adopted as convention—collectively drifting from the fair evaluation standards MassSpecGym was designed to enforce (§6).

For each category, we present controlled experiments quantifying the impact on benchmark conclusions. We distill our findings into recommendations generalizable to mass spectrometry challenges, benchmarks, and custom evaluation setups. We consolidate the best practices into MassSpecGym v1.5^1^1
1
https://github.com/pluskal-lab/MassSpecGym, addressing the failure modes identified in this audit and providing canonical implementations of state-of-the-art models, standardized implementation of evaluation metrics, and an agentic workflow for automated auditing and continuous leaderboard maintenance (Table 3) for new methods.

## 2 Related Work

**Benchmark-driven progress and evaluation pitfalls.**
Benchmark overfitting is a common problem in machine learning, related to Goodhart’s law: optimization improves the measured objective without improving the intended one [9]. This has been demonstrated through a broad literature exploring the misspecification and misuse of ML benchmarks [5, 6, 7, 10, 11]. In particular, common evaluation pitfalls have been characterized in genomics [12], structural biology [13, 14], and small-molecule machine learning [15, 16].

**Benchmarking in MS/MS-based metabolomics.**
A number of benchmark frameworks have been proposed over the years for the evaluation of MS/MS-based machine learning models. The Critical Assessment of Small Molecule Identification (CASMI) competition has run six times since 2012 [17], but its irregular schedule limits continuous method development. Goldman et al. [18] created the MIST-CANOPUS benchmarking set based on GNPS spectra [19], later formalizing it as NPLIB1 [20]. MassSpecGym [8] advanced this direction with comprehensive public data coverage, fixed leakage-free splits, clearly defined tasks, and standardized metrics.

Several works in recent years have performed assessments of the state of MS/MS machine learning. These include efforts to summarize recent developments [21], unify baselines [22], compare datasets and metrics [23], and analyze task formulation [24]. Other works have demonstrated the impact of problematic meta-scores [25], made recommendations for model evaluation best practices [26], and introduced new evaluation frameworks [27, 28].
While these methods focus on individual model development and benchmarking concerns, we take a broader lens: thoroughly evaluating the MassSpecGym ecosystem, classifying error modes, and experimentally demonstrating problems. We identify recurring evaluation problems in papers utilizing MassSpecGym and release a more robust MassSpecGym v1.5 with concrete benchmarking recommendations.

## 3 Study Scope and Audit Protocol

Our audit covers the first year of MassSpecGym adoption, targeting papers that report results on the MassSpecGym benchmark before May 1, 2026. For each paper, we inspect the reported task setting, data provenance, use of external components, metric definitions, and any publicly available implementation details or checkpoints.

This paper combines three complementary forms of evidence. First, we conduct a structured literature and code audit to identify recurring evaluation assumptions and implementation patterns across the ecosystem. Second, we perform controlled reproductions and ablations to quantify the effect of design choices such as data splitting criteria, candidate canonicalization, and metric definitions. Third, we construct targeted stress tests to probe whether published task formulations are susceptible to adversarial or unintentional learning shortcuts. We focus on recurring failure modes that are both scientifically consequential and practically auditable from this first year of benchmark adoption.

## 4 Data Leakage from Pretraining or External Model Components

**Data leakage** occurs when information about test examples enters training and inflates evaluation metrics beyond what true generalization would produce. This is problematic because performance gains are driven by memorization rather than generalizable chemical reasoning. MassSpecGym mitigates data leakage by introducing a Maximum Common Edge Subgraph (MCES) [16] distance-based train–validation–test split that ensures molecules across data partitions are not similar more than an MCES edit distance of 10. Moreover, it introduces two explicit tracks of competition, one where formula is assumed to be known (the formula-based *bonus* challenge) and the second where it is not known (the mass-based challenge).

Data leakage can still occur when models use external pretraining data beyond MassSpecGym. Many recent *de novo* generative models follow an encoder-decoder procedure: an encoder model predicts a molecular fingerprint given an MS/MS spectrum, and a decoder model generates a molecule given the predicted fingerprint. Here, we demonstrate a common pattern of MassSpecGym adoption leading to limited model generalization: using decoders (§4.1) or encoders (§4.2) pretrained on data overlapping with the MassSpecGym test set, or on synthetic data from simulators that violate the test structure exclusion. Additionally, we show how models that use chemical-formula-based encoders leak ground-truth formulas into the mass-based challenges when trained improperly (§4.3).

### 4.1 Limited Generalization in *De Novo* Models Pre-trained to Decode Fingerprints

Many recent *de novo* generation methods adopt a pretrained MIST [18] spectrum-to-fingerprint encoder and focus their innovation on the fingerprint-to-molecule decoder. These decoders are typically trained on large unlabeled molecular datasets with test compounds excluded only by exact 2D InChIKey matches—a much weaker criterion than the MCES ≥ 10 separation that defines generalization in MassSpecGym. We hypothesize that reported gains are thus largely driven by memorization of fingerprint–molecule pairs structurally close to the test set.

[Figure image; see visual.md]

Figure 2: Decoder memorization of near-identical MassSpecGym test compounds. Tanimoto similarities were computed on 2048-bit ECFP4 Morgan fingerprints (radius 2). Further experimental setup details can be found in Appendix A.1. (**a**) *De novo* generation accuracy correlates with similarity to the encoder and decoder training sets. Per-compound top-1 accuracy with 95% bias-corrected and accelerated (BCa) bootstrap confidence intervals (where estimable) is shown across bins of maximum Tanimoto similarity to the union of these sets; n is the per-bin count. This decoder was trained on the 50M dataset in the “exclude exact” setup. (**b**) Example of near-memorization. The ground truth (left) is reproduced perfectly by the model (top right) despite a poor encoder fingerprint prediction (Tanimoto 0.61). This is achieved by slightly modifying the closest pretraining molecule (bottom right; Tanimoto 0.98), which differs from the target at a single fingerprint bit that the encoder predicts correctly. (**c**) Benchmark sensitivity to data splitting criteria. Top-1 and top-10 accuracies for MolForge decoders trained on datasets of 2.5M, 10M, and 50M molecules across six splitting criteria.

**Experiments.**
To test this hypothesis, we train a series of molecular decoders [29] on 2.5M molecules sampled from a curated collection of specialized databases (Appendix A.1), and on datasets of 10M and 50M molecules sampled from a combined pool of approximately 1B molecules from ZINC20 [30] and UniChem [31]. For each dataset, we train on six different filtering variants using progressively stricter dataset splitting criteria based on exact match exclusion and Tanimoto similarity. Each trained decoder is paired with a MIST encoder and evaluated on the formula-based MassSpecGym *de novo* generation benchmark. Full condition definitions, data composition, and numerical results (including fingerprint specifications used in Tanimoto similarity calculations) are in Appendix A.1.

Figure 2 demonstrates that benchmark performance is heavily influenced by having seen close test structure analogs (for example, Tanimoto ≥ 0.7) in the encoder or decoder training sets. In Figure 2a–b, we see that accuracy is substantially higher when close structure analogs to test compounds are seen during training, indicating limited generalization. This is further confirmed in Figure 2c, where the decoders trained on datasets of 2.5M, 10M, and 50M molecules show varying sensitivity to the filtering criterion. The 2.5M model shows additional sensitivity to training on close structure analogs to test compounds, motivating the following recommendation.

**Recommendation.**
When using external pretraining data, we recommend excluding exact test matches (based on the 2D InChIKey) from all train splits. If making claims about generalization, any close test structure analogs (for example, Tanimoto similarity^2^2
2
Using the fingerprint details mentioned in Appendix A.6 ≥ 0.7 or MCES <10) should be excluded as well. We also recommend reporting performance stratified by the same metric between the test set and any structure in the encoder or decoder training sets (as in Figure 2a). To facilitate model development, MassSpecGym v1.0 provided an official pretraining dataset of 4M curated molecules from [32], each at an MCES >2 from every molecule in the MassSpecGym validation or testing set^3^3
3
[https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/blob/main/data/molecules/MassSpecGym_molecules_MCES2_disjoint_with_test_fold_4M.tsv](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/blob/main/data/molecules/MassSpecGym_molecules_MCES2_disjoint_with_test_fold_4M.tsv). Here, we include two datasets of 2.5M and 50M molecules as official MassSpecGym v1.5 pretraining datasets, each filtered to exclude structural analogs (Tanimoto similarity ≥ 0.7) of any MassSpecGym test molecule^4^4
4
https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/tree/main/data/molecules. The official datasets also include the 1B pretraining set used by FRIGID, which excludes exact 2D InChIKey matches to MassSpecGym/NPLIB1 validation and test molecules^5^5
5
https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/blob/main/data/molecules/safe-gpt-v2-train-msg-canopus-val-test-inchikey14-disjoint.txt.

### 4.2 Spectrum-to-Fingerprint Encoders Pretrained on External Data Memorize Test Examples

Spectrum-to-fingerprint models [18, 33] play an important role in many **de novo** generation approaches, and are susceptible to inflated performance due to data leakage or other errors. Spectrum encoders benefit from auxiliary components like formula-annotation tools, which can greatly aid formula-conditioned methods; and spectral simulators [34, 35], which can be used for synthetic data augmentation.
Possible issues in these auxiliary components, especially when reproduced from other sources, require closer scrutiny.
For example, we identify a commonly reproduced implementation error in the MIST encoder and discuss its impact in §6.1.

We focus on the leakage risk of using synthetic spectra generated by forward models such as GLACIER [36] for spectrum-to-fingerprint training. The leakage risk is twofold. First, the forward model may have been trained with a data split that is not aligned with the MassSpecGym split, and thus may have learned spectrum–structure associations for molecules that appear in the MassSpecGym test set. Second, generating synthetic spectra for test molecules can expose the encoder to test-molecule-specific representations during training, effectively allowing it to overfit to the test distribution. Data leakage thus traverses GLACIER’s generative process and spectrum-to-fingerprint encoder training before surfacing in metrics.

Table 1: **Leakage from Synthetic Spectrum Augmentation.** “GLACIER Split” denotes the MassSpecGym partition used to train GLACIER, while “Augmented Data Source” denotes the molecules that GLACIER generates synthetic spectra for. Setting 5 reports MIST performance without synthetic data augmentation. Retrieval uses the formula-based candidate set (i.e., w/ *bonus*). Inflated results are marked in gray.

| # | GLACIER Split | Augmented Data Source | MIST spec2fp Tanimoto ↑ | MIST Retrieval Hit rate@1 ↑ |
|---|---|---|---|---|
| 1 (gray row) | MSG Train + Val. + Test | MSG-4M + MSG Test | 0.475 | 47.01% |
| 2 (gray row) | MSG Train + Val. + Test | MSG-4M | 0.449 | 43.42% |
| 3 (gray row) | MSG Train | MSG-4M + MSG Test | 0.447 | 43.16% |
| 4 | MSG Train | MSG-4M | 0.433 | 40.31% |
| 5 | MIST (no augmentation) |  | 0.262 | 9.57% |

**Experiments.**
We train two GLACIER models: one on the MassSpecGym training set only, and the other on the training, validation, and test sets combined. Each GLACIER model is then used to generate synthetic spectra at five collision energies for all 4 million molecules in the MassSpecGym v1.0 pretraining dataset,

optionally spiked with MassSpecGym test-set structures, yielding four synthetic datasets (Table 1). We train four MIST encoders on the MassSpecGym training set mixed with the respective augmented corpora and evaluate them on the MassSpecGym test set, measuring spectrum-to-fingerprint Tanimoto similarity and formula-based retrieval hit rate@1. Full setup and condition definitions are in Appendix A.2.

Among all settings that use synthetic data augmentation, only Setting 4—where a train-split GLACIER generates augmentation for non-test-set structures with MassSpecGym test-set molecules excluded—is leakage-free. According to Table 1, the other three settings exhibit varying degrees of performance inflation. In particular, Setting 1, where GLACIER is trained on all three data splits and generates test-split augmentation, substantially exceeds both the leakage-free synthetically augmented MIST performance (Setting 4) and the original MassSpecGym-reported MIST performance (Setting 5). Leakage from GLACIER’s inference-time augmentation targets and training-time leakage appear to have comparable effects in this experiment, as Settings 2 and 3 exhibit similar performance inflation relative to the leakage-free Setting 4.

A related issue arises when augmentation molecules are selected using test-set information, even if exact test structures are excluded. The MIST encoder used in the earlier FRIGID evaluation was trained with ICEBERG-generated spectra for PubChem molecules selected to closely resemble the structures of MassSpecGym test molecules. Although exact test structures were excluded by 2D InChIKey, this selection still used test-set structural information [37, Appendix B.2.3]. FRIGID arXiv v2 reported 18.29% top-1 accuracy [38]; the revised evaluation with MIST *4M-aug* reports 9.05% [37].

**Recommendation.** *We encourage developers to leverage simulated data to further scale training* only *using simulators that respect the original training data split of the benchmark. Furthermore, synthetic augmentation should exclude test molecules and should not use test-set structural information to select the augmentation pool. In §6.1, we release the MIST checkpoints used in Settings 4 and 5, which are trained with compliant synthetic data and without synthetic augmentation, respectively. Both checkpoints address the other issues detailed in that section, and we recommend them as the official off-the-shelf MIST checkpoints.
*

### 4.3 Implicit Formula Leakage in the Mass-Based Retrieval Challenge

Beyond trained spectral simulators for data augmentation, formula annotators can also be critical auxiliary components of elucidation pipelines, as formula knowledge greatly constrains the search space. While often treated as solved, formula prediction remains challenging in some cases such as halogenated molecules or molecules with masses above 600 Da. MassSpecGym differentiates along this axis: the formula-based evaluations provide ground-truth formula as input, and the mass-based evaluations withhold this information.
In the retrieval challenge, this additionally imposes a constraint on candidate sets where the mass-based track includes candidates consistent with the observed precursor m/z, while the formula-based track only includes formula-consistent isomers.

Some recent methods assume known chemical formulas yet report evaluations on the mass-based tracks, leaking ground-truth formula information. Moreover, trained formula annotators that do not respect the train–test split can leak ground-truth formula information into mass-based evaluations, mirroring the transitive leakage observed with spectral simulation (§4.2). We evaluate two possible routes of leakage through a simple filtration experiment and by training MIST-CF [39], a formula candidate ranker, under varying amounts of test spectrum leakage.

**Experiments.**
We first show a lower bound on the impact of formula leakage in the mass-based challenge by pruning candidates to those whose chemical formula matches the ground truth and then selecting one at random. This modification alone improves the random baseline’s hit rate@1 from 0.43% to 12.98% (30× higher; Table 2).

To demonstrate how a contaminated auxiliary formula annotator can influence downstream elucidation, we next train MIST-CF on the standard MassSpecGym split, a test-only contaminated split, and a train-and-test contaminated split. The formula accuracies of these models are recorded in Table 8. Given a set of candidate formulas (we use the SIRIUS mass decomposition algorithm [40]), MIST-CF ranks the candidate formulas by their agreement with the observed spectrum. We take the top-1 formula prediction on the MassSpecGym test spectra made by the three models to feed to MIST *4M-aug* (which requires a molecular formula) to perform retrieval.

Here, the predicted formulas are *not* used to filter structure candidates. Full experiment details are in Appendix A.2.3.

Table 2: **Examination of Formula-Prediction Leakage Impact on MIST’s Performance on the MassSpecGym Mass-Based Retrieval Challenge.** The first two rows indicate how ground-truth formula filtration (mirroring the distinct formula-based challenge) can boost random retrieval. The remaining rows highlight retrieval performance of MIST, which relies on chemical formula, when used with upstream MIST-CF-inferred formulas. Inflated results are marked in gray. The values in parentheses indicate 99.9% BCa bootstrap confidence intervals (20,000 resamples).

| Method | Hit rate@1 ↑ | Hit rate@5 ↑ | Hit rate@20 ↑ | MCES@1 ↓ |
|---|---|---|---|---|
| Random | 0.43 (0.29–0.61)% | 2.01 (1.68–2.38)% | 7.99 (7.34–8.74)% | 30.91 (30.50–31.35) |
| Random w/ ground-truth formula (gray row) | 12.98 (12.15–13.83)% | 39.09 (37.94–40.31)% | 71.33 (70.21–72.44)% | 12.46 (12.28–12.65) |
| MIST (MIST-CF top-1 formula) | 32.14 (31.04–33.32)% | 45.32 (44.08–46.51)% | 60.92 (59.69–62.18)% | 15.64 (15.27–16.02) |
| MIST (MIST-CF test-only top-1 formula) (gray row) | 33.55 (32.40–34.72)% | 47.85 (46.65–49.15)% | 62.12 (60.89–63.41)% | 14.75 (14.39–15.12) |
| MIST (MIST-CF train-and-test top-1 formula) (gray row) | 36.49 (35.25–37.67)% | 50.60 (49.39–51.83)% | 65.60 (64.45–66.77)% | 13.66 (13.32–14.01) |
| MIST (ground-truth formula) (gray row) | 52.84 (51.53–54.19)% | 69.86 (68.69–71.01)% | 84.17 (83.26–85.08)% | 7.28 (7.03–7.54) |

Here, direct or implicit leakage of ground-truth formulas can
confer unfair benefits on downstream models that compete in the mass-based track. Using top-1 formula predictions from MIST-CF trained on both the training and test sets increases MIST’s hit rate@1 from 32.14% to 36.49%, a gain of 4.35 percentage points (13.5% relative improvement) over the data-safe setup. As an upper bound, access to ground-truth formulas increases the accuracy of MIST retrieval by 64.4% (from 32.14% to 52.84%) compared to using the data-safe MIST-CF trained here. Though these experiments only highlight evaluations on the retrieval challenge, the same transitive leakage can also affect the *de novo* challenge. As part of MassSpecGym v1.5, we provide the data-safe version of MIST-CF for use with formula-aware architectures to facilitate comparison to formula-free models.

**Recommendation.** *
If ground-truth formulas of *test* spectra are made available at inference, results should be reported under the formula-based track. MassSpecGym v1.5 provides a data-safe MIST-CF formula annotator for formula-based architectures to compete in the mass-based track, and welcomes development of improved formula annotation models and strategies. *

## 5 Shortcut Learning by Exploiting Retrieval Candidate Artifacts

The MassSpecGym retrieval task [8] requires a model to identify the correct ground-truth molecular structure from a candidate set of decoys, given an input MS/MS spectrum. We identify two distinct candidate-set artifacts that allow models to learn shortcuts and bypass spectral reasoning: SMILES canonicalization inconsistency (§5.1) and ranking biases (§5.2).

### 5.1 Shortcut Learning Based on Canonicalization of SMILES Strings

The ground-truth SMILES strings in MassSpecGym originate directly from disparate experimental repositories (e.g., GNPS [19]), which may retain repository-specific formatting conventions. In contrast, the decoy candidates are uniformly collected from PubChem but canonicalized using RDKit [41]. This discrepancy introduces a highly discriminative distributional signature. In effect, a model can succeed by recognizing the one SMILES string formatted differently from the rest, rather than by learning the intended relationship between a mass spectrum and a molecular structure.

Table 3: Updated Retrieval Performance Leaderboard on the MassSpecGym Retrieval Challenge w/ *Bonus* (i.e., Chemical Formula Known). The top section presents literature-reported and updated retrieval results. The subsequent sections isolate these artifact-exploiting methods and report their corrected or spectrum-blind performance. Problematic results are marked in gray.
Models where an internal reimplementation was developed are marked with a †. Further details of the Nearest Neighbor reproduction are provided in Appendix A.3. Code for our reproductions is available at https://github.com/harrylaucngd/msms-models. The *auxiliary data* column marks methods that rely on data beyond the MassSpecGym spectrum–molecule pairs. The values in parentheses indicate 99.9% BCa bootstrap confidence intervals (20,000 resamples).

| Method | Hit rate@1 ↑ | Hit rate@5 ↑ | Hit rate@20 ↑ | MCES@1 ↓ | Auxiliary data |
|---|---|---|---|---|---|
| Performance in the Retrieval Task w/ Bonus (i.e., Formula Known) |  |  |  |  |  |
| Random [8] | 3.06 (2.64–3.52)% | 11.35 (10.60–12.12)% | 27.74 (26.52–28.84)% | 13.87 (13.70–14.03) | ✗ |
| Nearest Neighbor^† [42] | 13.13 (12.30–13.97)% | 26.56 (25.49–27.69)% | 44.30 (43.14–45.59)% | 12.45 (12.28–12.62) | ✗ |
| DeepSets [8] | 4.42 (3.92–4.97)% | 14.46 (13.58–15.36)% | 30.76 (29.67–31.93)% | 15.04 (14.89–15.19) | ✗ |
| Fingerprint FFN [8] | 5.09 (4.57–5.66)% | 14.69 (13.83–15.56)% | 31.97 (30.86–33.10)% | 14.94 (14.79–15.09) | ✗ |
| DeepSets + Fourier features [8] | 6.56 (5.95–7.16)% | 16.46 (15.58–17.35)% | 33.46 (32.39–34.59)% | 14.14 (13.98–14.31) | ✗ |
| MIST vMassSpecGym [8] (no augmentation) | 9.57 (8.88–10.30)% | 22.11 (21.10–23.13)% | 41.12 (39.98–42.34)% | 12.75 (12.59–12.91) | ✗ |
| JESTR [43] | 11.82 (11.03–12.68)% | 33.48 (32.33–34.68)% | 61.46 (60.21–62.63)% | 11.71 (11.54–11.87) | ✗ |
| MVP [44] | 13.96 (13.10–14.82)% | 36.88 (35.71–38.02)% | 68.12 (67.00–69.26)% | 10.36 (10.19–10.53) | ✗ |
| FLARE [45] | 22.66 (21.63–23.74)% | 50.00 (48.78–51.22)% | 75.15 (74.10–76.22)% | 9.00 (8.82–9.18) | ✗ |
| MIST 4M-aug | 40.31 (39.05–41.47)% | 58.87 (57.66–60.06)% | 73.02 (71.95–74.11)% | 7.62 (7.44–7.82) | ✓^a |
| ICEBERG^6^6 6 ICEBERG and GLACIER are evaluated on the full MassSpecGym test split, roughly half of which lack collision energy annotations. We imputed these missing collision energies; details of the annotation pipeline are given in Appendix A.5. [34] (forward model retrieval) | 36.18 (34.96–37.32)% | 60.70 (59.58–61.86)% | 78.83 (77.74–79.78)% | 6.61 (6.43–6.79) | ✗ |
| GLACIER^†^†footnotemark: [36] (forward model retrieval) | 39.47 (38.20–40.65)% | 63.50 (62.35–64.66)% | 80.46 (79.44–81.41)% | 6.53 (6.34–6.72) | ✗ |
| Exploiting Canonicalization Artifacts (Not Valid Under Corrected Candidate Canonicalization) |  |  |  |  |  |
| (1) DreaMS + ChemBERTa Alignment (inflated) (gray row) | 82.41 (81.46–83.33)% | 92.57 (91.91–93.21)% | 97.41 (97.00–97.78)% | 2.86 (2.70–3.03) | ✓ |
| (1) DreaMS + ChemBERTa Alignment (corrected) | 6.70 (6.09–7.35)% | 19.82 (18.89–20.83)% | 40.62 (39.44–41.79)% | 13.13 (12.97–13.28) | ✓ |
| (2) Chemformer Two-Stage Retrieval (inflated) (gray row) | 63.89 (62.71–65.03)% | 70.52 (69.37–71.70)% | 75.86 (74.79–76.89)% | 5.39 (5.20–5.60) | ✓ |
| (2) Chemformer Two-Stage Retrieval (corrected) | 7.60 (6.94–8.31)% | 19.12 (18.18–20.11)% | 39.31 (38.16–40.53)% | 13.23 (13.06–13.39) | ✓ |
| (3) ChemBERTa SMILES Classifier (inflated) (gray row) | 99.66 (99.50–99.79)% | 99.84 (99.72–99.92)% | 99.99 (99.95–100.00)% | 0.05 (0.03–0.07) | ✓ |
| (3) ChemBERTa SMILES Classifier (corrected) | 8.20 (7.53–8.89)% | 18.39 (17.38–19.36)% | 38.14 (36.96–39.36)% | 13.80 (13.64–13.96) | ✓ |
| Exploiting Other Structure Biases (Spectrum-Blind Stress Test) |  |  |  |  |  |
| (4) PubChem Default Ranking (gray row) | 49.98 (48.72–51.20)% | 54.13 (52.93–55.28)% | 61.04 (59.83–62.22)% | 7.43 (7.22–7.64) | ✓^b |
| (5) Ranking by Number of Chiral Atoms (gray row) | 4.88 (4.36–5.44)% | 16.85 (15.92–17.79)% | 37.86 (36.72–39.09)% | 14.4 (14.23–14.56) | ✗ |

^**a** The MIST *4M-aug* model incorporates 4 million molecules released by MassSpecGym v1.0 which are filtered to have an MCES distance greater than 2 from MassSpecGym test molecules, with their synthetic spectra during training (see §4.2).
^**b** PubChem default ranking uses the PubChem PUG-REST API’s default return order (see Appendix A.4).

**Experiments.**
To quantify the magnitude of this shortcut effect, we evaluated several recent architectures and constructed an explicit artifact-exploiting baseline (see Appendix A.4 for complete formulations). Table 3 reports the results. (1) DreaMS + ChemBERTa Alignment: a DreaMS spectral encoder [46] is aligned with a frozen ChemBERTa molecular encoder [47] via a bidirectional InfoNCE loss; because the ground-truth SMILES strings retain non-canonical syntax while all decoys are RDKit-canonicalized, the model can achieve over 82% hit rate@1 by matching formatting cues rather than learning true structure–spectrum correspondence. (2) Chemformer Two-Stage Retrieval: a frozen Chemformer encoder [48] is paired with a trained spectral encoder via dual-path InfoNCE for initial re-ranking (Stage 1), followed by a cross-fusion decoder that autoregressively generates SMILES conditioned on the top-K retrieved candidates and uses them to refine the ranking (Stage 2); the same canonicalization discrepancy biases from Stage 1 also score true molecules higher, an effect that cascades into Stage 2 to achieve over 63% hit rate@1. (3) ChemBERTa SMILES Classifier: a format classifier trained only on SMILES syntax to distinguish query molecules from their retrieval candidates achieves near-perfect hit rate@1.

**Recommendation.** Uniform RDKit canonicalization should be enforced across all candidate and query SMILES before training and evaluation. MassSpecGym v1.5 applies this correction by default.^7^7
7
https://huggingface.co/datasets/roman-bushuiev/MassSpecGym

### 5.2 Shortcut Learning via PubChem Ranking Biases

The chemical space of structures with measured MS/MS spectra is inherently non-uniform and exhibits a distinct distribution from PubChem (or other potential sources of decoys). Ground-truth molecules are typically common metabolites, widely available standards, or easily synthesizable compounds. They tend to appear with higher deposition frequency, and may share structural features that distinguish them from arbitrary entries in candidate pools drawn from compound libraries such as PubChem. A model can exploit these spurious correlations to retrieve the correct candidate while ignoring the MS/MS spectrum entirely.

**Experiments.**
To empirically demonstrate shortcut learning from candidate pools, we evaluate two spectrum-free baselines (Table 3; implementation details are available in Appendix A.4). (4) PubChem Default Ranking: ranking candidates by PubChem PUG-REST API’s default return order, ignoring the spectrum entirely, can exceed 49% hit rate@1. (5) Ranking by Number of Chiral Atoms: a spectrum-blind baseline ranking candidate molecules by the number of chiral centers performs on par with simple learnable fingerprint prediction baselines. More generally, the distribution shift between query and candidate PubChem molecules is apparent from the performance of the corrected baseline (3), which achieves 8.2% hit rate@1 by directly learning the distributional artifacts that distinguish them.

While the canonicalization artifact can be straightforwardly fixed by enforcing uniform RDKit canonicalization across all query and candidate molecules (which we implement in MassSpecGym v1.5), the ranking bias and spurious correlations between queries and candidates (e.g., num. of chiral atoms) represent a more profound challenge for the community: molecules with available experimental spectra for benchmarking are not uniformly distributed across the chemical space of compound libraries such as PubChem. Instead, they disproportionately fall into sub-regions comprising molecules that are more routinely synthesized, characterized, and analyzed. We therefore treat this as an open evaluation-design question: how should retrieval benchmarks disentangle a model’s true spectral reasoning capability from shortcut learning over query and candidate molecules?

In structure-based drug design, the fact that property-matched decoys are harder to distinguish from true binders than random decoys has been discussed for decades [49, 50]. Analogously, in their work concurrent to this article, Gupta and Skinnider [51] showed that using property-matched decoys for the MassSpecGym retrieval benchmark reduces the performance of a spectrum-blind baseline model from competitive to near random.
This motivates future benchmarking design in computational metabolomics to alleviate distribution shifts with property-matched decoy structures.

**Recommendation.** *Authors of new methods should verify that their models do not rely on spurious correlations between query and candidate molecules—for example, by masking all input MS/MS spectra with a constant value and confirming that performance degrades accordingly.*

## 6 Implementation Bugs and Metric Divergence Undermine Reproducibility

Benchmark failures are not limited to data curation and task design. A subtler class of problems emerges at evaluation time in the form of implementation bugs and configuration inconsistencies. These may only be apparent when auditing the code.

As MassSpecGym adoption has grown, its evaluation ecosystem has become increasingly modular: pretrained encoders are reused as frozen feature extractors, inference scripts are copied across codebases, and configuration choices made in one project are inherited, often without examination, by the next. We show that excessive reuse can propagate silent errors. Undocumented default settings in shared components carry over to downstream methods and inflate their reported performance. Separately, we show that implementation-level divergence in metric computation—fingerprint radius or bit length for Tanimoto similarity, stereochemistry handling in InChIKey matching, or threshold and bound settings for MCES distance—is sufficient to reorder leaderboard rankings when metric settings differ across models, even with predictions held fixed.

### 6.1 The MIST Inference Batching Pitfall

MIST [18] has become a widely reused encoder in the MassSpecGym ecosystem, adopted as a feature extractor by several subsequent works [52, 53]. Our audit found two distinct MIST-related failure modes: a conventional padding-mask error in batched settings, and a separate checkpoint-provenance problem in one specific commonly reused MIST model.

#### 6.1.1 Padding Mask Bug in Batched MIST

The original MIST encoder was validated in single-spectrum settings. When inputs are batched, its attention code as initially published in the MIST and DiffMS codebases mistakenly applied the raw boolean mask via attn += attn_mask. Padding tokens therefore receive a finite +1 attention offset rather than being excluded from the softmax, affecting both training and inference with padded batches.

#### 6.1.2 Unreproducible MIST vDiffMS Checkpoint Affecting Downstream Decoder Development

Table 4: Comparison of Correct and Problematic MIST + MolForge Performances on the MassSpecGym *de novo* Generation Challenge w/ *Bonus*. ^*†* indicates that the method was reimplemented. Problematic results are marked in gray.

|  | Top-1 |  |  | Top-10 |  |  | Encoder |
|---|---|---|---|---|---|---|---|
| Models and results on de novo task | Accuracy ↑ | MCES ↓ | Tanimoto ↑ | Accuracy ↑ | MCES ↓ | Tanimoto ↑ | MIST Tanimoto ↑ |
| MIST 4M-aug + MolForge^† | 3.29% | 31.77 | 0.31 | 5.65% | 16.67 | 0.40 | 0.433 |
| MIST vDiffMS + MolForge^† (batch size = 1) (gray row) | 10.73% | 22.15 | 0.37 | 14.48% | 17.88 | 0.41 | 0.457 |
| MIST vDiffMS + MolForge^† (batch size = 24) (gray row) | 31.75% | 12.30 | 0.68 | 40.55% | 9.80 | 0.74 | 0.812 |

The subsequent erroneous MIST vDiffMS checkpoint trained and used for inference as described in Section 6.1.1 produces fingerprint predictions, at least in batched mode, that are consistent with patterns of data leakage or contamination; however, we cannot reproduce this inflation from the documented training recipe.
Moreover, this erroneous MIST checkpoint has been reused in several *de novo* generation pipelines, inflating spectrum-to-fingerprint performance far above what we obtain from a freshly trained, data-safe MIST encoder.
As Table 4 shows, replacing batched inference settings with single-spectrum settings sharply reduces downstream MIST + MolForge performance. Given the irreproducibility of MIST vDiffMS, we introduce and recommend the MIST *4M-aug* checkpoint, trained on the MassSpecGym training set mixed with synthetic spectra generated by GLACIER for the official 4 million unlabeled molecules released with MassSpecGym v1.0. Our aim is to prevent further propagation of unreproducible or otherwise problematic MIST checkpoints and provide a more unified and trustworthy basis for measuring the decoder-side capabilities of *de novo* methods. Full training details for MIST *4M-aug* are provided in Appendix A.2.2. Table 5 provides the full updated performance leaderboard for the *de novo* *bonus* task.

**Recommendation.** Practice careful review when adopting existing model components or other code, especially for use in development settings they were not designed for. Unintended bugs can occur during training, end-to-end fine-tuning, and/or inference.
MassSpecGym v1.5 includes the corrected MIST implementation.^8^8
8
https://github.com/coleygroup/MIST We recommend MIST 4M-aug as the official off-the-shelf MIST checkpoint for future benchmarking.

### 6.2 Metric Implementation Divergence Hindering Reproducibility

A second reproducibility failure stems from metric implementations that vary across codebases. We identify four metrics—InChIKey hit rate, MCES distance, Tanimoto fingerprint similarity, and close/meaningful match rates—requiring implementation choices that are neither standardized across works nor consistently documented (complete formal definitions are given in Appendix A.6).

Table 5: Updated Leaderboard on the MassSpecGym *de novo* Generation Bonus Challenge. This table covers methods first reporting MassSpecGym results before May 1, 2026, and includes revised evaluations. The best-performing model for each metric is **bold** and the second best is underlined. † indicates our implementations of baseline approaches without public code. Gray rows are excluded from the corrected ranking: MIST + MolForge uses the unreproducible MIST vDiffMS checkpoint (§6.1), while FRIGID arXiv v2 uses test-informed synthetic augmentation (§4.2). MCES calculations for MSNovelist, Neuraldecipher, and DiffMS were recomputed from the original DiffMS paper in [54] to correctly use a myopic threshold of 15 instead of 100. For MS-BART, we report accuracy based on 2D InChIKey matching from Appendix C of [55], rather than the full InChIKey matching accuracy reported in the main text. FRIGID uses 10 rounds of ICEBERG-guided inference-time refinement. The *auxiliary data* column marks methods that rely on data beyond the MassSpecGym spectrum–molecule pairs. Code for our reproductions is available at https://github.com/harrylaucngd/msms-models.

|  | Top-1 |  |  | Top-10 |  |  |  |
|---|---|---|---|---|---|---|---|
| Model | Accuracy ↑ | MCES ↓ | Tanimoto ↑ | Accuracy ↑ | MCES ↓ | Tanimoto ↑ | Auxiliary data |
| SMILES Transformer [8] | 0.00% | 79.39 | 0.03 | 0.00% | 52.13 | 0.10 | ✗ |
| SELFIES Transformer [8] | 0.00% | 38.88 | 0.08 | 0.00% | 26.87 | 0.13 | ✗ |
| Random generation [8] | 0.00% | 21.11 | 0.08 | 0.00% | 18.26 | 0.11 | ✗ |
| MIST + MSNovelist [33, 52] | 0.00% | 39.84 | 0.06 | 0.00% | 18.83 | 0.15 | ✓^a |
| Spec2Mol [56, 52] | 0.00% | 36.78 | 0.12 | 0.00% | 36.02 | 0.16 | ✗ |
| MIST + Neuraldecipher [57, 52] | 0.00% | 22.93 | 0.14 | 0.00% | 21.76 | 0.16 | ✓^a |
| MADGEN [58] | 1.31% | 27.47 | 0.20 | 1.54% | 16.84 | 0.26 | ✓^b |
| MS-BART [55] | 1.26% | 16.47 | 0.23 | 1.28% | 15.12 | 0.28 | ✓^c |
| DiffMS [52] | 2.30% | 13.96 | 0.28 | 4.25% | 11.68 | 0.39 | ✓^a |
| FOAM (DiffMS + PubChem) [54] | 1.50% | 12.21 | 0.35 | 10.28% | 6.06 | 0.53 | ✓^a^,^d |
| MSAnchor [59] | 2.68% | 16.57 | 0.32 | 4.67% | 14.12 | 0.41 | ✓^e |
| MIST + MolForge [53]^† (corrected) | 3.29% | 31.77 | 0.31 | 5.65% | 16.67 | 0.40 | ✓^a^,^f |
| MIST + MolForge^† (inflated, batch size = 24) (gray row) | 31.75% | 12.30 | 0.68 | 40.55% | 9.80 | 0.74 | ✓^a^,^f |
| FRIGID-base [37] (MIST 4M-aug) | 8.21% | 13.16 | 0.38 | 9.82% | 11.65 | 0.43 | ✓^f^,^g |
| FRIGID [37] (MIST 4M-aug) | 9.05% | 12.60 | 0.39 | 12.23% | 11.41 | 0.43 | ✓^f^,^g |
| FRIGID [38] (arXiv v2) (gray row) | 18.29% | 13.49 | 0.43 | 22.00% | 11.65 | 0.47 | ✓^f^,^g |

^**a** The MIST + MSNovelist, MIST + Neuraldecipher, DiffMS, and MIST + MolForge decoders were pretrained on 2.8 million curated molecules^9^9
9
[https://github.com/coleygroup/DiffMS/blob/master/data_processing/00_download_fp2mol_data.sh](https://github.com/coleygroup/DiffMS/blob/master/data_processing/00_download_fp2mol_data.sh), 2D InChIKey-disjoint with MassSpecGym test and validation molecules (see [52]). ^**b** MADGEN ranks Murcko scaffolds over the 256 formula-matched candidate structures provided by the MassSpecGym retrieval challenge (see [58]). ^**c** MS-BART was pretrained on the 4 million unlabeled molecules released with MassSpecGym v1.0, at an MCES distance >2 from MassSpecGym test molecules (see [55]). ^**d** At inference, FOAM seeds its optimization with DiffMS-based suggestions and formula-matched PubChem structures, with the latter set 2D InChIKey-disjoint with MassSpecGym test molecules (see [54]). ^**e** The first-stage Transformer in MSAnchor was pretrained on spectra from SDBS [60] and the multimodal spectroscopic dataset of Alberts et al. [35], excluding molecules with MCES distance <11 from any test molecule (see [59]). ^**f** The gray MIST + MolForge and FRIGID rows use the earlier MIST checkpoints discussed in §6.1 and §4.2, respectively. The corrected MIST + MolForge and FRIGID results use MIST *4M-aug*, trained on MassSpecGym training spectra and GLACIER-generated spectra for the official 4 million unlabeled molecules released with MassSpecGym v1.0. These corrected results are evaluated on all 17,556 test spectra (Appendix A.1). ^**g** The FRIGID decoder was pretrained from the 1-billion-molecule corpus of [61], with additional filtering to exclude structures sharing a 2D InChIKey with any MassSpecGym/NPLIB1 test or validation molecule^5 (see [37]).

**InChIKey**: as spectral information often cannot disambiguate stereochemistry, deduplication and accuracy evaluation should only use the 14-character, 2D connectivity layer; using the full 27-character key treats stereoisomers as distinct molecules and undercounts true overlaps. For example, full InChIKey matching lowers FRIGID’s top-1/top-10 accuracy from 9.05%/12.23% to 4.97%/6.80% (Table 11). **MCES**: the distance `|E(G_{1})|+|E(G_{2})|-2|\text{MCES}(G_{1},G_{2})|` is NP-hard and computed via heuristic solvers whose timeout and approximation parameters vary across implementations. **Tanimoto similarity**: computed on molecular fingerprints, the choice of fingerprint algorithm and parameters like radius and bit length can significantly change Tanimoto similarities.

**Recommendation.** *Pinned, standardized metric implementations should be used: 14-character connectivity-layer matching for InChIKey; 2048-bit ECFP4 without chirality for Tanimoto similarity; myopic-mces 1.0.0 with threshold=15 and always_stronger_bound=True for MCES.
We further recommend reporting mean test-set metrics with 99.9% BCa confidence intervals computed from 20,000 bootstrap resamples.
MassSpecGym v1.5 provides reference implementations for all metrics; metric code copied from third-party repositories should be independently verified against the benchmark specification.*

## 7 Discussion and Release of MassSpecGym v1.5

The evaluation failures documented in the preceding sections have been highlighted in the context of MassSpecGym, but are broadly relevant to computational mass spectrometry. In several cases, these effects produce unexpectedly strong performance, underscoring the need for skepticism toward results that appear too good to be true.
The failure modes we have identified have motivated specific recommendations that will promote more defensible evaluations for this rapidly growing field.

**MassSpecGym v1.5 as a benchmark revision.**
The revised benchmark accompanying this paper is MassSpecGym v1.5, which operationalizes the recommendations and findings discussed above. **At the data level**, we perform uniform RDKit canonicalization across all candidate SMILES, eliminating the formatting shortcut. In addition to the dataset of 4M molecules from MassSpecGym v1.0, we also release new 2.5M and 50M decoder pretraining sets that exclude close structure analogs (for example, Tanimoto similarity ≥ 0.7) to any test compound, providing a safer and more interpretable foundation for generative model training. **At the model level**, we release a zoo of models including officially retrained data-safe versions of MIST [18], MIST-CF [39], ICEBERG [34], GLACIER [36] and DreaMS [46] to provide leakage-free components for formula prediction, spectral simulation, and MS/MS embeddings computation. We also clarify previously ambiguous evaluation procedures and correct identified errors, updating the leaderboards for both the retrieval and *de novo* *bonus* tasks (Tables 3 and 5). These updates standardize evaluation criteria, correct inflated retrieval results from problematic implementations, and address encoder-induced performance inflation in the *de novo* task. The resulting changes in absolute *de novo* scores do not substantially alter the relative ranking of the evaluated methods. **At the evaluation level**, we package the pinned metric implementations, corrected inference settings, reference results used throughout this audit, and an LLM-augmented agentic workflow for code review outlined in Appendix A.8, so that future work can be compared under the same benchmark assumptions. Together, these updates reduce ambiguity in how MassSpecGym results are produced, interpreted, and reproduced.

**Limitations and broader implications.**
The three-category audit framework we apply—data leakage analysis, task validity stress-testing, and reproducibility verification—is likely to transfer to related benchmark ecosystems. At the same time, our analysis has important limitations. First, the audit covers only the first year of MassSpecGym adoption to date (34 papers), and evaluation practice may change as the community matures and more model implementations are made publicly available. Second, our experiments (particularly the pretraining data leakage spectrum in §4) illustrate trends in performance under example design choices, but the quantitative results and implications (e.g., recommended similarity thresholds) may shift as more models and corpora are analyzed. Third, although MassSpecGym v1.5 corrects several major sources of ambiguity, it does not resolve every evaluative challenge exposed by this audit—most notably, the ranking bias in candidate sets (§5) remains an open design problem inherent to the retrospective nature of this, or any, benchmark.

[References removed]

## Appendix A Technical Appendices and Supplementary Material

### A.1 Experimental Details and Full Results of MolForge Decoder Pretraining

#### A.1.1 Data Contamination Condition Definitions

All structural comparisons in this section use ECFP4 Morgan fingerprints (radius 2, 2048 bits) and the MassSpecGym test set as the reference. We curate three decoder pretraining corpora at different scales---2.5M, 10M, and 50M molecules---with six variations of similarity-based exclusion criteria each^10^10
10
https://huggingface.co/datasets/harrylau/ms-gpt-18, discussed in detail below. The 2.5M splits are drawn from the composite dataset of **DSSTox** [62], **HMDB** [63], **COCONUT** [64], and **MOSES** [65] commonly used in prior work [53, 52, 58, 55]. The 10M and 50M corpora are randomly sampled from a combined pool of approximately 1B molecules from **ZINC20** [30] and **UniChem** [31]. For each size, we curate six dataset variants according to the following criteria:

•

**exclude_exact:** For each target size, we randomly draw molecules from the corresponding source corpus until obtaining 2.5M, 10M, or 50M molecules whose connectivity-layer InChIKey (first 14 characters, i.e., the 2D structure hash) does not match any MassSpecGym test-set molecule. Because the first InChIKey block ignores stereochemical layers, this criterion also excludes all stereoisomers of test molecules.

•

**exclude_tani080, exclude_tani070, and exclude_tani060:** Starting from the same source order, we replace all molecules whose maximum fingerprint Tanimoto similarity to the test set is greater than or equal to the specified threshold with additional molecules from the same source corpus that satisfy the threshold. We choose Tanimoto similarity for this experiment because MCES distance is expensive and slow to compute at scale. We expect that either metric should be sufficient for this experiment. For all pretraining molecules x and test molecules `\mathcal{T}_{\mathrm{test}}`, the retained set satisfies `\max_{y\in\mathcal{T}_{\mathrm{test}}}\mathrm{Tan}(\mathrm{ECFP4}(x),\mathrm{ECFP4}(y))<\theta`, with `\theta\in\{0.80,0.70,0.60\}`.

•

**include_half:** We construct a partially contaminated condition by starting from exclude_exact and replacing an equal number of randomly selected non-test molecules with 50% of the unique MassSpecGym test-set molecules. This isolates the effect of direct test-structure exposure while preserving the total number of decoder pretraining molecules.

•

**include_all:** We construct a fully contaminated condition analogously, replacing non-test molecules in exclude_exact with all unique MassSpecGym test-set molecules. This provides an upper-bound direct-leakage condition under otherwise identical corpus size and training settings.

Table 6: **Dataset Construction Audit for the Six Leakage Control Variants at Each Decoder Pretraining Scale.** Entries are the number of molecules removed relative to the size-matched exclude_exact construction for Tanimoto-filtered variants, or the number of MassSpecGym test-set molecules inserted into the include variants. Note that the 2.5M dataset is drawn from a different source corpus from the 10M and 50M datasets, and has a much higher concentration of close structure analogs to MassSpecGym test structures. This may affect the interpretation of Figure 2c and Table 7, giving more weight to the 2.5M model.

| Target size | exclude_exact | exclude_tani080 | exclude_tani070 | exclude_tani060 | include_half | include_all |
|---|---|---|---|---|---|---|
| 2.5M | 0 removed | 2,174 additionally removed | 5,939 additionally removed | 22,504 additionally removed | 1,585 inserted | 3,170 inserted |
| 10M | 0 removed | 559 additionally removed | 1,633 additionally removed | 6,495 additionally removed | 1,585 inserted | 3,170 inserted |
| 50M | 0 removed | 2,666 additionally removed | 7,946 additionally removed | 32,070 additionally removed | 1,585 inserted | 3,170 inserted |

#### A.1.2 Molecular Decoder Training and Inference Configuration

We train a separate SMILES decoder [29] for each dataset variant and evaluate its checkpoints at the three corpus sizes. Decoder training is varied while the spectrum encoder and evaluation protocol are held fixed. The decoder uses 12 Transformer layers with hidden size 768, 12 attention heads, dropout 0.1, and a maximum sequence length of 256, with character-level SMILES tokenization. It is conditioned on 4096-bit Morgan fingerprints and molecular formulas through a two-layer fingerprint encoder and cross-attention inserted after every two decoder layers. Models are trained with AdamW (`\beta_{1}=0.9`, `\beta_{2}=0.95`), token-level negative log-likelihood loss, an effective batch size of 1,024, weight decay 0.01, gradient clipping at norm 1.0, and bfloat16 automatic mixed precision. The learning rate warms up over 2,000 optimizer steps to `3\times 10^{-4}` and then follows a cosine decay schedule.

For the 2.5M, 10M, and 50M corpus sizes, respectively, we train all dataset variants for 15, 8, and 3 epochs. These schedules were chosen to ensure that models at each scale reach convergence under the fixed training budget. For each trained model, we select the checkpoint with the best validation performance and use that checkpoint for test evaluation. Training is run in distributed mode on a node with 172 CPU cores, 2048 GB of memory, and 8 NVIDIA RTX PRO 6000 Blackwell Server Edition GPUs; wall-clock training time ranges from approximately 1.5 to 6 hours per model, depending on the corpus size and filtering condition.

Inference is implemented in https://github.com/harrylaucngd/msms-models. Each trained decoder is paired with the same MIST *4M-aug* checkpoint to predict molecular fingerprints from peak-formula–annotated spectra. No end-to-end joint fine-tuning is performed, as it was observed to degrade performance. For each spectrum, we construct 20 binary fingerprint queries by applying equally spaced thresholds within a density-calibrated interval to the MIST probabilities. The interval is calibrated on the MassSpecGym training set: its endpoints yield mean predicted on-bit counts equal to 1.5 and 0.95 times the mean reference on-bit count, respectively. We sample five SMILES sequences per query, giving 100 candidates per spectrum, with temperature 1.0, top-k=50, and top-p=0.95. Valid candidates are canonicalized, grouped by 2D InChIKey, filtered by the known molecular formula, and ranked by generation frequency; ties are broken by fingerprint Tanimoto similarity to the query fingerprints. We evaluate all 17,556 input spectra in the MassSpecGym *de novo* test split and report spectrum-level averages. By contrast, earlier evaluations using MIST vDiffMS and the FRIGID evaluation in arXiv v2 [38] excluded 474 spectra whose ground-truth molecules contain atom types outside the MIST-supported set C,O,P,N,S,Cl,F,H, reducing evaluation to 17,082 spectra. The corrected MIST + MolForge and FRIGID entries in Table 5 are evaluated on all 17,556 test spectra. MCES is not computed in these experiments; reported metrics are top-1 accuracy (Acc@1) and top-10 accuracy (Acc@10), based on 2D InChIKey matching after tautomer canonicalization and removal of stereochemistry. Inference is also run in distributed mode on the same 172-core, 2048-GB, 8-GPU node; full 8-GPU inference over the benchmark takes approximately 1.5 hours per model.

For Figure 2a, we group the 17,556 test spectra into 2,997 compounds by InChIKey-14, average top-1 hits within each compound, and then average compounds within each similarity bin. Similarity is the maximum over the union of the encoder’s MSG-4M augmentation molecules and MassSpecGym training molecules, and the decoder’s 2.5M, 10M, and 50M training corpora. We use the molecular representations used during training and compute 95% BCa intervals with 20,000 compound-level bootstrap resamples (seed 42); intervals are omitted for bins with zero empirical variance.

#### A.1.3 Full Per-Condition Metric Table

Table 7 reports exact-match generation accuracy of the selected validation-best decoder checkpoint for every corpus size and leakage variant. Each cell gives Acc@1/Acc@10, rows are ordered by decoder pretraining scale, and columns are ordered from direct test-set inclusion to progressively stricter exclusion. The 2.5M decoder shows the worst-case performance gradient with respect to splitting criterion, motivating our recommendation that training datasets exclude, for example, structures with Tanimoto similarity ≥ 0.7 to any test-set compound when reporting results about generalization.

Table 7: Exact-Match Accuracy on the MassSpecGym *de novo* Challenge for Molecular Decoders Trained on All Corpus Sizes and Dataset Variants. Each decoder is paired with MIST *4M-aug*. Each entry reports Acc@1/Acc@10 for the checkpoint with the best validation performance.

| Target size | include_all | include_half | exclude_exact | exclude_tani080 | exclude_tani070 | exclude_tani060 |
|---|---|---|---|---|---|---|
| 2.5M | 8.26/9.76% | 7.16/8.51% | 7.95/9.20% | 7.60/9.02% | 6.41/7.49% | 6.04/7.89% |
| 10M | 8.93/10.30% | 9.06/10.51% | 9.15/10.78% | 8.75/10.01% | 8.60/10.05% | 8.19/9.68% |
| 50M | 9.56/11.24% | 9.57/11.33% | 9.50/11.39% | 9.28/10.75% | 8.99/10.84% | 8.87/10.38% |

### A.2 Experimental Details for Shared Components and Synthetic Data Leakage Study

#### A.2.1 GLACIER Training and Data Augmentation Configuration

GLACIER [36] is a spectral simulator that generates synthetic MS/MS spectra from molecular structures. A spectral simulator is also representative of a broader class of reused shared components in recent MS/MS work, including recent test-time tuning pipelines pretrained on simulated spectra that include ICEBERG generations [66]. Our implementation is based on the https://github.com/coleygroup/ms-pred codebase. We train two GLACIER variants under controlled conditions:

•

**Leakage-free GLACIER:** Trained only on MassSpecGym training-set spectrum–structure pairs, with all test and validation molecules excluded. This model represents the data-safe simulator that respects the benchmark split.

•

**Adversarial GLACIER:** Trained on all 231,104 MassSpecGym spectrum–structure pairs from the training, validation, and test sets combined, solely to construct an adversarial leakage scenario. This model is not intended as a deployable simulator; it represents a forward model that has directly learned spectrum–structure associations from the evaluation sets.

GLACIER jointly trains fragmentation and intensity prediction using a five-layer Graphormer with hidden size 256, a four-layer fragment decoder, and a three-layer intensity encoder and decoder. We use dropout 0.1, collision-energy, adduct, formula, element-group, and instrument embeddings, up to 200 fragmentation breakpoints and six broken bonds, and a 20 ppm tolerance. Training uses AdamW with an effective batch size of 32, learning rate `4\times 10^{-4}`, no weight decay, 2,000 warmup steps, and learning-rate decay by 0.9 every 5,000 steps thereafter. The objective combines cosine intensity loss with fragment supervision, using a base fragment-loss weight of 0.1; the MAGMa supervision weight is held fixed for 2,500 steps and then decayed by 0.9 every 2,500 steps. Models are trained for up to 200 epochs, with a minimum of 20 epochs and early-stopping patience of five epochs. For the adversarial model, the monitored validation fold overlaps with training and serves only as a stopping diagnostic. No contrastive fine-tuning is performed. Training and synthetic data generation are performed on one NVIDIA RTX PRO 6000 Blackwell Server Edition GPU. GLACIER is a relatively lightweight forward model in this setting; training each GLACIER model takes approximately 2 hours.

To examine leakage from simulator training and augmentation targets, we construct four synthetic augmentation corpora by crossing the two GLACIER variants with two molecule pools. The base pool is the official set of 4 million unlabeled molecules released with MassSpecGym v1.0, which excludes molecules within MCES distance 2 of the test set. After excluding two structures whose formula counts exceed the MIST representation’s supported range, this pool contains 3,922,525 molecules. For each molecule, five collision energies are sampled without replacement from 0 to 100 eV in increments of 5 eV and combined with two instrument types (Orbitrap and QTOF) and two adducts (`[\mathrm{M}+\mathrm{H}]^{+}` and `[\mathrm{M}+\mathrm{Na}]^{+}`), yielding 20 spectra per molecule and 78,450,500 synthetic spectrum–molecule pairs. The test-spiked pool adds 2,998 MassSpecGym test structures under the same 20 conditions, adding 59,960 pairs for a total of 78,510,460.

The four corpora correspond to Table 1 as follows: (1) adversarial GLACIER on the test-spiked pool; (2) adversarial GLACIER on the base pool; (3) leakage-free GLACIER on the test-spiked pool; and (4) leakage-free GLACIER on the base pool. Comparing Settings 3 and 4 measures the effect of adding test structures to the augmentation pool while holding the simulator fixed; comparing Settings 2 and 4 measures the effect of changing the simulator training corpus while holding the augmentation targets fixed. The adversarial training corpus also includes validation spectra and spectra with imputed collision energies, so this comparison includes these changes in simulator training coverage.

#### A.2.2 MIST Training Configuration with GLACIER Augmentation Data

We train four MIST encoders, each on the MassSpecGym training set combined with one of the four GLACIER augmentation corpora described above. Every model uses the same 194,119 experimental spectrum–molecule pairs, mixed with synthetic spectra throughout training. Each effective optimization batch contains 8,192 synthetic and 300 experimental pairs. We train for 478,850 optimizer steps, corresponding to 50 passes through the base synthetic corpus, and use the same training budget and mixing ratio for all four settings. The encoder in Setting 4 of Table 1 is MIST *4M-aug*.

In each case, the encoder predicts 4096-bit Morgan (ECFP4) fingerprints from peak-formula–annotated spectra, using positional–cosine formula embeddings, pairwise peak featurization, and up to 10 peaks. The model has four peak-attention layers with 16 heads, four fingerprint refinement layers, hidden size 1024, and spectra dropout 0.1. The loss combines cosine fingerprint loss, soft Tanimoto loss with weight 0.1, and iterative fingerprint supervision with weight 0.4; the MAGMa auxiliary loss of the original MIST is removed. Optimization uses Adam with peak learning rate `2\times 10^{-4}`, 9,577 warmup steps followed by cosine decay, weight decay `10^{-6}`, gradient clipping at norm 5.0, bfloat16 mixed precision, and an exponential moving average of model weights with decay approximately 0.9975. On-the-fly augmentation is applied to half of the spectra, with peak-drop probability 0.1 and multiplicative intensity jitter with log-scale standard deviation 0.2. We evaluate every 9,577 steps and select the EMA checkpoint with the highest validation spectrum-to-fingerprint Tanimoto similarity. A scalar binarization threshold is calibrated on the validation set by matching the total predicted on-bit count to the total reference on-bit count, then fixed for test evaluation. After training, each model is benchmarked on the MassSpecGym test set using spectrum-to-fingerprint Tanimoto similarity and formula-constrained retrieval hit rate. All training and benchmarking are performed on a single NVIDIA RTX PRO 6000 Blackwell Server Edition GPU, with training taking roughly 12 hours per model.

The complete training implementation is available in https://github.com/coleygroup/MIST. Building on the original https://github.com/samgoldman97/mist implementation, this updated repository provides a modern training framework with native distributed data parallel (DDP) support and integrated workflows for synthetic spectrum generation and augmented training. We recommend this repository for future MIST training.

#### A.2.3 MIST-CF Formula Annotation Components

MIST-CF [39] is a machine learning model that predicts which molecular formula best explains an MS/MS spectrum from a set of candidate formulas. Because it can provide automated inference of formulas, it can serve as a formula annotator to pair with formula-aware architectures for evaluation in the mass-based MassSpecGym challenge tracks. As it may be reused as a fixed auxiliary model, its training provenance matters for the same reason as that of spectral simulators: a public checkpoint trained on overlapping data can transmit information into downstream evaluation even when the downstream split itself is clean.

Table 8: **Performance of MIST-CF Trained and Evaluated on the MassSpecGym Benchmark.** Versions of MIST-CF with leakage of test spectra are colored in  gray.

| MIST-CF training setup | Accuracy ↑ |  |
|---|---|---|
|  | Top-1 | Top-5 |
| Train samples | 50.5% | 73.2% |
| Both train and test samples (gray row) | 59.0% | 80.5% |
| Test samples (gray row) | 66.5% | 84% |

We therefore retrain MIST-CF on the MassSpecGym dataset, as well as two contaminated splits, and report the top-1 and top-5 formula annotation accuracies in Table 8. MIST-CF is a formula Transformer that ranks candidate chemical formulas for an observed precursor mass using an energy-based approach: for each spectrum, a set of candidate formulas is enumerated via the SIRIUS decomposition algorithm, subformula assignments are precomputed for each candidate peak, and the model is trained to score the correct formula above a set of sampled decoys. The architecture uses 2 Transformer layers with hidden size 128, sinusoidal formula embeddings, dropout of 0.1, and embeds adduct type, instrument type, and neutral-loss fragment formulas as additional covariates; up to 20 subpeaks and 32 decoy formulas are used per training example. Models are trained with Adam (learning rate `4.5\times 10^{-4}`, no weight decay) and a negative log-likelihood loss over the candidate set. The learning rate schedule applies a 100-step linear warmup followed by exponential decay at rate 0.88 every 5,000 steps. Training runs for up to 200 epochs with early stopping (patience 5) on validation loss, and the best-validation checkpoint is selected for inference. Training uses a single NVIDIA H100 GPU with 16 CPU workers and up to 200 GB of memory; all models (batch size 4) trained to convergence in approximately 7 hours over a maximum of 10 epochs. As earlier stated, we generate formula candidates from SIRIUS’s mass decomposition algorithm, which takes the precursor m/z and determines all plausible formulas. We use the SIRIUS default element tolerances, which include a maximum tolerance of 1 for each halogen element (F, Cl, Br, I). Since this protocol can result in potentially thousands of formula candidates for a single mass, we adopt the fast-filter model also developed by MIST-CF to filter candidates to a maximum of 256 candidates that MIST-CF itself needs to consider. This filter model is trained on all formulas present in the original MassSpecGym pretraining set, with all MassSpecGym test and validation formulas excluded. We release both the data-safe MIST-CF and the complementary fast-filter model in MassSpecGym v1.5. The codebase also now supports evaluation of formula-aware models paired with formula annotators on the mass-based challenge.

Table 9: **Additional Results of MIST Retrieval with Top-5 MIST-CF Formula Predictions.** Retrieval performance of MIST on the MassSpecGym mass-based retrieval challenge, using top-5 formula predictions from three MIST-CF variants (standard, test-only, and train-and-test), aggregated via average or element-wise max across the five formula-conditioned fingerprint predictions. Inflated results are marked in gray. The values in parentheses indicate 99.9% BCa bootstrap confidence intervals (20,000 resamples).

| Method | Hit rate@1 ↑ | Hit rate@5 ↑ | Hit rate@20 ↑ | MCES@1 ↓ |
|---|---|---|---|---|
| MIST (MIST-CF top-5 formula, element-wise max.) | 32.36 (31.23–33.48)% | 47.73 (46.49–48.98)% | 63.08 (61.93–64.28)% | 15.24 (14.87–15.60) |
| MIST (MIST-CF test-only top-5 formula, average) (gray row) | 34.44 (33.26–35.66)% | 49.71 (48.48–50.96)% | 65.24 (64.04–66.41)% | 14.26 (13.91–14.61) |
| MIST (MIST-CF test-only top-5 formula, element-wise max.) (gray row) | 35.42 (34.25–36.65)% | 49.85 (48.59–51.11)% | 64.64 (63.47–65.84)% | 14.02 (13.66–14.37) |
| MIST (MIST-CF train-and-test top-5 formula, average) (gray row) | 34.61 (33.43–35.76)% | 50.15 (48.92–51.39)% | 65.16 (63.95–66.35)% | 14.17 (13.82–14.51) |
| MIST (MIST-CF train-and-test top-5 formula, element-wise max.) (gray row) | 34.55 (33.33–35.78)% | 49.67 (48.48–50.88)% | 64.52 (63.39–65.67)% | 14.28 (13.94–14.62) |

We pair these models’ predictions with MIST *4M-aug*, a spectrum-to-fingerprint model, by either using the top-1 formula prediction or aggregating the fingerprints generated from the top-5 formula predictions by averaging or taking an element-wise maximum. We then perform retrieval (as measured by lowest Tanimoto distance to the fingerprint) on the mass-based candidates. Prefiltration of the mass-based candidates to only candidates that match the formula predictions is not applied here. The main results are reported in Table 2; additional results based on MIST-CF’s top-5 formula predictions are provided for comparison in Table 9.

### A.3 Nearest Neighbor Implementation and Reproduction

**Evaluating nearest-neighbor baselines.**
Khoo and Barzilay [67] recently argued that nearest-neighbor search outperforms machine learning methods on mass spectrometry. However, their headline result rests on an evaluation where the nearest-neighbor baseline was scored on an easier subset of the test set than MIST,^11^11
11

            A detailed analysis of the evaluation in Khoo and Barzilay [67], along with code for reproduction, is available at [https://github.com/coleygroup/Audit_ML_MS_Analysis](https://github.com/coleygroup/Audit_ML_MS_Analysis). Note that on Sep 30, 2026, the commit history in the official repository was overwritten with updated methods and results that no longer match the published paper’s table. For reproducibility, a snapshot of the original repository is preserved at [https://github.com/coleygroup/Audit_ML_MS_analysis/tree/original_repo_bkup](https://github.com/coleygroup/Audit_ML_MS_analysis/tree/original_repo_bkup). and where a method based on DreaMS [46] outperforms vanilla nearest neighbor despite the titular claim. Nevertheless, we recognize nearest neighbor as a useful reference baseline and include it in the official MassSpecGym setting. Results in Table 3 show that while nearest neighbor is competitive with some earlier baselines, recent machine learning methods significantly outperform it. Notably, MIST *4M-aug* outperforms nearest neighbor by a large margin, running counter to the claim in Khoo and Barzilay [67]: “These findings contradict the hypothesis that low performance arises primarily from insufficient training coverage. Simply adding more data to existing models is unlikely to solve the problem.”

**Earlier baseline and split definitions.**
The baseline described by Khoo [68] returns the fingerprint of the training spectrum with the highest spectral similarity, without specifying a molecular-formula restriction. The supplementary methods of Khoo and Barzilay [67] explicitly restrict this search to training spectra with the query formula. However, in the accompanying implementation, queries with no same-formula training spectrum are skipped rather than counted as misses, restricting the evaluation to an easier subset of test queries.^12^12
12

            See [02_compute_nn.py at commit da67d9d](https://github.com/coleygroup/Audit_ML_MS_analysis/blob/da67d9d0a2a01a11ea65b43bf12b2388f0b045f8/benchmarked_models/nearest_neighbour/02_compute_nn.py), where test entries without a matching training formula are omitted from evaluation.

Separately, the custom MassSpecGym scaffold and random splits in Khoo and Barzilay [67] differ from the official benchmark splits and exhibit substantial data leakage. In the released dataset files, 95.3% of random-split test spectra have the same molecule present in training, and the leakage rate is 14.3% for the scaffold split, as confirmed by a follow-up study from the same author [42]. Consequently, in addition to partial test-set coverage, Khoo and Barzilay [67] primarily evaluated training-set memorization rather than the out-of-distribution generalization targeted by most machine learning models (and targeted by the official MassSpecGym split). Moreover, the source of identical-molecule leakage in the scaffold split remains unclear: a standard scaffold split should assign identical compounds to the same partition, and no open implementation is available to understand the split creation.

**Test-set coverage under formula filtering.**
Table 10 shows the resulting coverage. On the custom MassSpecGym scaffold split, the original code evaluates 6,571 of 16,042 test spectra (40.96%) and omits 9,471. A score averaged over this subset cannot be compared directly with scores over the full test set. On the official MassSpecGym split, only 2,956 of 17,556 test spectra (16.84%) have a same-formula training spectrum; applying the same restriction without a fallback would omit 83.16% of the test set, making it inapplicable in a fair MassSpecGym setting.

Table 10: **Same-Formula Training Coverage of MassSpecGym Test Spectra.** Counts for the released scaffold and random splits are obtained from the released files; the final row uses the official benchmark split. Coverage is the fraction of test spectra with at least one same-formula training spectrum.

| Split | Test spectra | With a formula match | Coverage |
|---|---|---|---|
| Released scaffold | 16,042 | 6,571 | 40.96% |
| Released random | 16,250 | 15,777 | 97.09% |
| Official MassSpecGym | 17,556 | 2,956 | 16.84% |

**Updated nearest-neighbor baseline with fallback search.**
Khoo [42] subsequently adds a fallback search over the full training library when no same-formula match exists, and introduces a subformula method that combines fingerprints from multiple neighbors. While every test spectrum now receives a prediction, Khoo [42] still reports results on the custom splits with the train-test overlap described above. The subformula method uses the known precursor formula to annotate peaks, averages neighboring fingerprints, and introduces learnable parameters that are tuned on the validation set. We reproduce the subformula_only variant,^13^13
13

            Implementation of the new nearest neighbor: [ML_MS_analysis at commit 6817e9b](https://github.com/serenaklm/ML_MS_analysis/tree/6817e9bd994f6915d09b3bb540a9e95e52fb27b4/benchmarked_models/nearest_neighbour). evaluating it across all queries in the official MassSpecGym v1.5 retrieval setting. Under this leakage-free split, the updated nearest-neighbor baseline remains substantially outperformed by machine learning methods, including MIST *4M-aug*, ICEBERG, and GLACIER.

**Features, neighbor selection, and fingerprint prediction.**
For each spectrum, we retain the most intense peaks (at most 100) and assign fragment subformulas of the precursor ion within a mass tolerance of max(20 ppm,0.01 Da). Fragment-formula and neutral-loss-formula tokens are weighted by square-root intensity, taking the maximum weight for repeated tokens, and `L_{2}`-normalized. Query tokens absent from the training vocabulary are discarded before normalization. Training spectra are ranked by token-vector cosine similarity plus α times the heteroatom-weighted Bray–Curtis similarity of molecular-formula element counts, with weight w for heteroatoms and 1 for carbon and hydrogen. We average the radius-2, 4096-bit Morgan fingerprints (without chirality) of the top-k training spectra using softmax weights with temperature T. The required hyperparameter tuning is performed on all 19,429 official validation spectra by mean fingerprint Jaccard similarity after thresholding at 0.5, using the same grid as the updated implementation: w∈1,2,4,8,16, α∈0,0.25,0.5,1,2,4, T∈0.01,0.02,0.05,0.1,0.2,0.5, and k∈1,3,5,10,20,50. This gives w=2, α=2, T=0.1, and k=50.

**Retrieval evaluation.**
For retrieval, we retain the continuous weighted-average fingerprint and rank the official formula-based candidates by Tanimoto similarity, preserving the supplied candidate order for ties. All 17,556 test spectra are evaluated, including those without a same-formula training spectrum. Hit rates at 1, 5, and 20 are 13.13%, 26.56%, and 44.30%, respectively, with MCES@1 of 12.45, as reported in Table 3. We compute 99.9% BCa confidence intervals from 20,000 bootstrap resamples of test spectra. Our reproduction is available in https://github.com/harrylaucngd/msms-models.

### A.4 Detailed Formulations of Artifact-Exploiting Stress-Test Baselines

We provide complete technical formulations for the five artifact-exploiting or spectrum-blind baselines evaluated in Section 5, based on deep audits of the corresponding codebases.

**Method 1: DreaMS + ChemBERTa Alignment.**
This architecture bridges the spectral and molecular modalities via a lightweight trainable adapter between two pretrained encoders. The spectral encoder is DreaMS [46], a 7-layer Graphormer-style Transformer with 8 attention heads that encodes MS/MS peaks as (m/z, intensity) pairs with Fourier positional features, producing a pooled embedding `\mathbf{z}_{s}\in\mathbb{R}^{1024}`. The molecular encoder is ChemBERTa-2 [47] (Derify/ChemBERTa_augmented_pubchem_13m), a RoBERTa-style masked language model pretrained on 13M SMILES strings, whose CLS-token output `\mathbf{z}_{m}\in\mathbb{R}^{768}` provides a SMILES-surface representation.

The adapter `f_{\phi}`, a multi-block MLP with N=8 residual blocks (hidden dim 2048), projects the DreaMS embedding into ChemBERTa’s latent space: `\hat{\mathbf{z}}_{m}=f_{\phi}(\mathbf{z}_{s})`. Training jointly optimizes a bidirectional InfoNCE objective with a learnable temperature τ:

|  | `\mathcal{L}_{\mathrm{InfoNCE}}=-\frac{1}{2B}\sum_{i=1}^{B}\left[\log\frac{e^{\hat{\mathbf{z}}_{m,i}\cdot\mathbf{z}_{m,i}/\tau}}{\sum_{j}e^{\hat{\mathbf{z}}_{m,i}\cdot\mathbf{z}_{m,j}/\tau}}+\log\frac{e^{\mathbf{z}_{m,i}\cdot\hat{\mathbf{z}}_{m,i}/\tau}}{\sum_{j}e^{\mathbf{z}_{m,i}\cdot\hat{\mathbf{z}}_{m,j}/\tau}}\right],` |  | (1) |
|---|---|---|---|

where the sum is over all B items in a batch, and the positive pair (i,i) is the spectrum–ground-truth-SMILES pair. A Supervised Contrastive (SupCon) loss with isomer-aware negatives is optionally added to handle structural ambiguity. Only the adapter `f_{\phi}` and the last two DreaMS Transformer layers are trained; ChemBERTa remains completely frozen. At retrieval, candidate molecules are embedded by ChemBERTa and ranked by cosine similarity to the adapter output `\hat{\mathbf{z}}_{m}`.

Critical failure mechanism: because ChemBERTa’s training is sensitive to SMILES token-level syntax, and the ground-truth SMILES consistently originates from non-RDKit sources (retaining PubChem-style conventions), the adapter learns to produce `\hat{\mathbf{z}}_{m}` that matches the **syntactic formatting** of the positive pair, rather than encoding mass spectral information.

**Method 2: Chemformer Two-Stage Retrieval.**
This two-stage pipeline builds upon a frozen Chemformer BART encoder and a jointly trained spectral encoder.

*Stage 1 (Pre-Retrieval):* The molecular encoder is a frozen Chemformer encoder (BART architecture: d=512, 6 layers, 8 heads, vocabulary size 523 SMILES tokens), producing a CLS embedding `\mathbf{e}_{m}=f_{\mathrm{mol}}(\mathbf{x}_{\mathrm{SMILES}})\in\mathbb{R}^{512}`. The spectral encoder is an FC(2→ 512) projection followed by a 6-layer Transformer encoder with mean pooling: `\mathbf{e}_{s}=f_{\mathrm{spec}}(\mathbf{x}_{\mathrm{peaks}})\in\mathbb{R}^{512}`. Both are `L_{2}`-normalized before computing similarities. Training optimizes a dual-path InfoNCE loss at τ=0.1:

|  | `\mathcal{L}_{\mathrm{mol2ms}}=\mathrm{CE}\big([\mathbf{e}_{m,i}\cdot\mathbf{e}_{s,i},\;\mathbf{e}_{m,i}\cdot\mathbf{e}_{s,i}^{-}]/\tau,\;0\big),\quad\mathcal{L}_{\mathrm{ms2mol}}=\mathrm{CE}(\mathbf{E}_{s}\mathbf{E}_{m}^{T}/\tau,\;\mathbf{I}),` |  | (2) |
|---|---|---|---|

where `\mathbf{e}_{s,i}^{-}` is an augmented negative spectrum for molecule i, and `\mathcal{L}_{\mathrm{ms2mol}}` is a full-batch CLIP-style contrastive loss. The total loss is `\mathcal{L}=0.5(\mathcal{L}_{\mathrm{mol2ms}}+\mathcal{L}_{\mathrm{ms2mol}})`.

*Stage 2 (Generative Retrieval):* After Stage 1, the top-K=40 candidate molecules are precomputed per spectrum. A cross-fusion module performs cross-attention where the spectral encoder sequence (queries) attends to the concatenated full-sequence hidden states of the K candidates (keys/values), producing a context-enriched spectral representation. A Chemformer decoder (6-layer BART, initialized from pretrained weights) then autoregressively generates a SMILES string conditioned on this cross-fused context via teacher-forcing cross-entropy loss. At inference, beam search (beam size 5) generates a refined candidate, which is then used to re-rank the initial top-K pool by cosine similarity between the generated molecule embedding and each candidate embedding.

Failure propagation across stages: Stage 1 inflates the pre-retrieved candidate pool by exploiting the canonicalization artifact in the InfoNCE training signal. The Stage 2 decoder, conditioned on these biased top-K candidates, further consolidates the shortcut, since the cross-fusion module learns to match the formatting signature of the positive candidate that consistently appears near the top of the Stage 1 ranking.

**Method 3: ChemBERTa SMILES Classifier.**
A spectrum-blind binary classifier built on top of a pretrained SMILES Transformer [47] (DeepChem/ChemBERTa-77M-MLM, loaded via the Hugging Face transformers library with a randomly initialized 2-class classification head) that maps a single SMILES string to the probability that it is a ground-truth query molecule rather than a decoy candidate (i.e., a randomly sampled SMILES from the corresponding candidate list, as per MassSpecGym_retrieval_candidates_formula.json). The model is fine-tuned for two epochs with a binary cross-entropy objective on balanced positive/negative pairs. At test time, the classifier scores each candidate independently and ranks the candidate set in descending order of predicted probability. No spectral input and no per-query ground-truth information are used at inference time.

**Method 4: PubChem Default Ranking.**
This method exploits the popularity bias described in Section 5. For a given query, candidates are ranked in the default order returned by the PubChem PUG-REST API. No spectral information is used. Ground-truth test molecules, being predominantly well-characterized natural products and common metabolites, systematically rank higher in this default order, achieving >49% hit rate@1. This baseline aims to expose a critical limitation that any benchmark whose ground-truth molecules are non-uniformly sampled from chemical space will be susceptible to this ranking shortcut.

**Method 5: Ranking by Number of Chiral Atoms.**
A spectrum-blind ranker that exploits a systematic offset between ground-truth molecules and their candidates in the count of annotated stereocenters. For each candidate molecule c, the ranker computes

|  | `n(c)=\sum_{a\in c}\mathbb{1}\bigl\{\texttt{a.GetChiralTag()}\neq\texttt{Chem.ChiralType.CHI\_UNSPECIFIED}\bigr\},` |  | (3) |
|---|---|---|---|

the number of atoms a in c carrying an explicit stereochemistry annotation in the SMILES (i.e., @ or @@), evaluated via RDKit’s Chem.MolFromSmiles followed by GetAtoms and GetChiralTag. Candidates are then ranked by n(c). The ranking direction is decided based on the training set: descending if ground-truth molecules carry on average more annotated stereocenters than their candidates, ascending otherwise. The ranker uses no spectral input and no per-query ground-truth information at test time.

### A.5 Pipeline of Annotating Missing Collision Energies in the MassSpecGym Test Set

Because collision energy annotations are incomplete in MassSpecGym, but forward models such as ICEBERG and GLACIER require collision energy labels, we use a staged workflow for each model to evaluate it on the full benchmark. We first construct a subset containing spectra with observed collision energies and train the corresponding simulator on its training split: the fragmentation and intensity models for ICEBERG, and the joint fragmentation–intensity model for GLACIER. These models are then used to impute missing collision energies in the original full labels. For each spectrum lacking a collision energy, the corresponding simulator generates predictions over a grid of normalized collision energies from 0% to 150% NCE in steps of 5%, converted to eV using the precursor m/z. The collision energy whose predicted spectrum has the highest spectral entropy similarity to the experimental spectrum, excluding the precursor region, is selected as a pseudo-label. The imputed labels are written back into a derived dataset, with retrieval candidate tables updated to use the same collision-energy values. Finally, each simulator is retrained on the completed training split and evaluated on the full test split. The ICEBERG pipeline includes fragmentation training, intensity training, and contrastive intensity fine-tuning; GLACIER uses joint fragmentation–intensity training without contrastive fine-tuning. This two-pass design preserves calibration from experimentally annotated spectra while allowing both models to be evaluated on the full MassSpecGym test set. These ICEBERG and GLACIER results in Table 3 should not be confused with the “simulation_challenge” setting, where only a subset of training and testing data is involved.

### A.6 Formal Metric Definitions for Reproducible Evaluation

We provide precise, implementation-pinned definitions for each evaluation metric referenced in Section 6.

**InChIKey Hit Rate.**
An InChIKey is a 27-character identifier whose first 14 characters encode molecular connectivity. Since MS/MS fragmentation is largely insensitive to stereocenters, two structures sharing the same connectivity layer should be considered equivalent. Formally, a prediction `\hat{m}` is a hit for ground truth `m^{*}` if `\text{InChIKey}_{14}(\hat{m})=\text{InChIKey}_{14}(m^{*})`, where `\text{InChIKey}_{14}(\cdot)` denotes the first 14 characters of the InChIKey. Using the full 27-character InChIKey incorrectly rejects stereoisomers as non-hits and—in data splitting—fails to exclude structurally similar training molecules that differ only in stereochemistry.

**MCES Distance.**
Given two molecular graphs `G_{1}=(V_{1},E_{1})` and `G_{2}=(V_{2},E_{2})`, the Maximum Common Edge Subgraph (MCES) is the largest subgraph (by edge count) isomorphic to a subgraph of both. The MCES distance is:

|  | `d_{\text{MCES}}(G_{1},G_{2})=\|E_{1}\|+\|E_{2}\|-2\,\|\text{MCES}(G_{1},G_{2})\|.` |  | (4) |
|---|---|---|---|

Since computing MCES exactly is NP-hard, we use [myopic-mces](https://github.com/AlBi-HHU/myopic-mces) 1.0.0 with PuLP 2.9.0 and the PULP_CBC_CMD solver. We set threshold=15 and always_stronger_bound=True, with a solver time limit of 5 seconds. Stereochemistry is ignored during graph comparison.

**Tanimoto Fingerprint Similarity.**
Let A and B be binary fingerprint vectors of a predicted and ground-truth molecule. Tanimoto similarity is:

|  | `T(A,B)=\frac{\sum_{i}A_{i}B_{i}}{\sum_{i}A_{i}+\sum_{i}B_{i}-\sum_{i}A_{i}B_{i}}.` |  | (5) |
|---|---|---|---|

Fingerprints must be ECFP4 Morgan fingerprints computed with radius r=2 and n=2048 bits (via rdkit.Chem.AllChem.GetMorganFingerprintAsBitVect or rdkit.Chem.rdFingerprintGenerator.FPType.MorganFP).

**Close and Meaningful Match Rates.**
The Close Match and Meaningful Match metrics are complementary structural similarity metrics introduced outside the original MassSpecGym benchmark in [69]. A *Close Match* requires T(A,B)≥ 0.675, and a *Meaningful Match* requires T(A,B)≥ 0.40, where T is Tanimoto similarity computed with the default **RDKit** fingerprint instead of ECFP4 (i.e., via rdkit.Chem.rdFingerprintGenerator.FPType.RDKitFP). Any deviation from the RDKit fingerprint should be explicitly reported.

**Confidence Intervals.**
Per-example metric values (e.g., per-molecule InChIKey hits or per-prediction Tanimoto similarities) are aggregated by their mean across the test set. To quantify uncertainty around this mean, BCa bootstrap confidence intervals are computed: the test-set values are resampled with replacement 20,000 times, the mean is recomputed on each resample, and bias-corrected and accelerated percentile levels are used to obtain the lower and upper bounds of the 99.9% confidence interval. We use scipy.stats.bootstrap with confidence_level=0.999, n_resamples=20000, method=’BCa’, and a fixed random seed for reproducibility.

### A.7 Metric-Implementation Sensitivity Tables

Table 11 shows the influence of evaluation metric parameters on FRIGID performance. High deviation in the results highlights the importance of keeping metric implementations consistent with the original reference implementations (e.g., the ones implemented in the MassSpecGym codebase).

Table 11: Comparison of Metric Variants on Identical FRIGID Predictions for the MassSpecGym *de novo* Generation Challenge w/ *Bonus*. Predictions are from FRIGID with MIST *4M-aug* after 10 refinement rounds on all 17,556 test spectra; parentheses show 99.9% BCa confidence intervals (20,000 spectrum-level resamples, seed 42). “r” denotes the Morgan fingerprint radius, “thld” denotes the MCES threshold parameter below which exact computation is attempted, and “bound” denotes the always_stronger_bound parameter in the MCES implementation. Black rows show the reference implementation; gray rows show alternative implementations.

| Metric | Variant | Top-1 | Top-10 |
|---|---|---|---|
| Accuracy | InChIKey-14 | 9.05 (8.35–9.74)% | 12.23 (11.42–13.04)% |
| Accuracy (gray row) | Full InChIKey | 4.97 (4.45–5.54)% | 6.80 (6.15–7.47)% |
| Tanimoto (gray row) | Morgan r=2, 1024 bits | 0.3969 (0.3906–0.4033) | 0.4435 (0.4371–0.4501) |
| Tanimoto | Morgan r=2, 2048 bits | 0.3873 (0.3808–0.3938) | 0.4328 (0.4262–0.4394) |
| Tanimoto (gray row) | Morgan r=2, 4096 bits | 0.3827 (0.3763–0.3893) | 0.4276 (0.4210–0.4344) |
| Tanimoto (gray row) | Morgan r=3, 1024 bits | 0.3399 (0.3336–0.3463) | 0.3871 (0.3805–0.3938) |
| Tanimoto (gray row) | Morgan r=3, 2048 bits | 0.3257 (0.3193–0.3322) | 0.3712 (0.3645–0.3780) |
| Tanimoto (gray row) | Morgan r=3, 4096 bits | 0.3189 (0.3124–0.3255) | 0.3635 (0.3566–0.3705) |
| MCES (gray row) | thld=100, bound=False | 37.99 (37.03–38.89) | 28.90 (28.05–29.72) |
| MCES (gray row) | thld=15, bound=False | 12.56 (12.40–12.72) | 11.32 (11.17–11.47) |
| MCES | thld=15, bound=True | 12.60 (12.45–12.76) | 11.41 (11.26–11.56) |

### A.8 Agentic Infrastructure for Automated Leaderboard Submission and Code Review

To operationalize the recommendations of this audit and reduce the burden of manual review, MassSpecGym v1.5 introduces a structured submission workflow for new leaderboard entries. Authors submit a pull request to the main repository containing the relevant results, code, and a model card that specifies method metadata including paper and code URLs, pretraining data and filtering criteria, oracle component versions, and evaluation setup. On every pull request, a GitHub Actions workflow automatically runs a review script, which performs an analysis and heuristic checks covering all failure modes identified in this paper and generates a narrative review of the method. Hard failures must be resolved unless maintainers document an override; warnings require explicit maintainer sign-off. A second workflow runs on every merge to main and validates the full set of results for schema consistency and confidence interval coverage. A maintainer review guide documents residual judgment calls beyond a static analysis, which includes reading the paper methods section for implicit formula use, verifying pretraining data safety against the InChIKey exclusion list, and spot-checking reproducibility. The system prompt and skill to guide the code review are shown below. Examples of identifying issues in a submission are shown in Figures 3 and 4. This resource is intended to support both the maintainers and users of MassSpecGym with updating the leaderboard and contributors with additional guardrails and feedback in the development of new models.

[Figure image; see visual.md]

[Figure image; see visual.md]

Figure 3: Example 1 of an LLM-enabled workflow for reviewing submissions to the MassSpecGym leaderboard. When a contributor submits a pull request for their model to be featured in the leaderboard, an automated GitHub Action workflow is triggered that parses through the provided model card and source code to review according to the guidelines outlined in the provided skill (*vide supra*) based on this publication. The output of the workflow is a set of errors, warnings and recommendations for a human maintainer. Once approved, the source code files are deleted, the model card is kept and the leaderboard updated.

[Figure image; see visual.md]

Figure 4: Example 2 of an LLM-enabled workflow for reviewing submissions to the MassSpecGym leaderboard. Similarly to Figure 3, the output of the workflow is a set of errors, warnings and recommendations for a human maintainer. The workflow correctly identifies data leakage due to stereoisomers and the MIST inference bug.
