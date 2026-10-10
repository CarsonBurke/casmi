# Transferable Mass Spectrum Prediction via Reference-Guided Test-time Specialization

Source: https://arxiv.org/html/2609.35649v1 (fetched 2026-10-09; converted from HTML, references and boilerplate dropped; math kept as source TeX or linearized MathML)

###### Abstract

Tandem mass spectrum prediction supports compound identification across metabolomics, natural-product discovery, and environmental analysis. However, pretrained predictors often degrade under shifts in chemical space and acquisition conditions, while retraining domain-specific models from scratch is costly. We introduce SPARC, a retrieval-guided test-time specialization framework that adapts a pretrained predictor using a spectral reference library without accessing test-query spectra. For each target query, SPARC retrieves chemically related reference spectra to recalibrate fragment intensities within the learned fragmentation space. During Transfer, SPARC combines reference-guided spectral adaptation with reliability-aware consistency, using reconstruction behavior on retrieved spectra to selectively preserve trustworthy predictions during continual specialization. Across MassSpecGym, NPLIB1 and application-specific GNPS libraries, SPARC improves spectral prediction under multiple transfer settings. These results establish retrieval-guided test-time specialization as a practical strategy for extending pretrained MS/MS predictors to specific chemical and acquisition domains, with continual test-time training providing further refinement during deployment.

## 1 Introduction

Tandem mass spectrometry is central to molecular annotation, natural-product discovery [(Wang et al., 2016; Dührkop et al., 2019)] and environmental analysis [(Schymanski et al., 2014)]. By estimating fragment-ion masses and intensities from molecular structures, molecule-to-spectrum predictors extend spectral reference coverage beyond available experimental measurements [(Murphy et al., 2023; Young et al., 2024a; Goldman et al., 2024; Nowatzky et al., 2025)]. Their performance, however, depends on the chemical and acquisition distributions represented during training [(Bremer et al., 2022; Young et al., 2024a)]. Large spectral libraries expose a model to broader chemical space and fragmentation behavior than a single study can provide [(Murphy et al., 2023; Gupta et al., 2026)]. Real-world deployment rarely queries this space uniformly. Each application emphasizes a particular molecular distribution together with its own adducts, ionization modes, instruments, collision energies, and metadata. These factors can change spectral similarity and prediction performance [(Bremer et al., 2022; Hoang et al., 2024; Liu et al., 2025)]. Consequently, broad training coverage does not ensure accurate predictions for the chemical space and acquisition condition of a particular study.

This mismatch produces a practical generalization problem. Changes in acquisition conditions alter the mapping from molecular structure to fragment intensities [(Bremer et al., 2022)]. Study-defined molecular distributions can also concentrate predictions in regions that were sparse during source training [(Bushuiev et al., 2024)]. Adduct-dependent fragmentation provides a concrete example. Compounds retained under one precursor ion may lack paired spectra under another condition. The same molecule can also fragment differently across adducts [(Schmid et al., 2021)], creating coverage and chemical-composition gaps. When measured spectra are unavailable for the target molecules, chemically related reference spectra provide an alternative source of domain-specific information. Prior work on spectral representation learning and analogue search has shown that MS/MS neighborhoods can recover chemically related molecules [(Huber et al., 2021a; de Jonge et al., 2023)]. This motivates test-time specialization that adapts the predictor to the queried domain.

> Figure 1: Overview of SPARC. **Top:** A predictor pretrained on a broad source collection is specialized to a target research domain. **Bottom:** Target molecules retrieve acquisition-compatible and chemically similar support spectra. The fragment generator remains frozen, while support reconstruction errors calibrate bin-wise reliability of an exponential moving average teacher. The student intensity model optimizes similarity-weighted support reconstruction and reliability-weighted teacher–student consistency, with stochastic restoration and rollback constraining adaptation drift.

Test-time training specializes a pretrained model during inference. In classification, TENT usesprediction entropy as a confidence signal, while CoTTA combines teacher averaging with stochastic restoration to limit error accumulation and forgetting [(Wang et al., 2020; Wang et al., 2022)]. Transferring these ideas to MS/MS prediction, however, requires complementing confidence-based adaptation with an external spectral signal indicating how predictions change.

Spectral entropy summarizes the dispersion of normalized peak intensities [(Li et al., 2021)], but it does not encode whether peaks occur at the correct locations. Entropy can therefore decrease by suppressing weak peaks without improving the predicted fragmentation pattern. Moreover, target molecular structures identify the chemical region being queried but do not specify how the predicted spectrum should change. Chemically related measured reference spectra provide the missing external signal, while teacher predictions regularize the update and preserve reliable source-model structure.

We introduce SPARC (**S**pectral **P**rediction via **A**daptation with **R**etrieval-calibrated **C**onsistency), a retrieval-guided test-time training framework that combines support-guided specialization with drift-aware continual adaptation for pretrained MS/MS predictors (Fig. 1). For each target, SPARC retrieves chemically related labeled spectra using acquisition-aware prioritization and uses their measured intensities to supervise adaptation. In addition, SPARC uses reconstruction errors on retrieved support spectra to weight teacher–student consistency, relaxing teacher constraints in bins with larger support errors. An exponential moving average teacher, stochastic restoration and rollback mechanism constrain continual updates together.

We evaluate SPARC on MassSpecGym and NPLIB1 [(Dührkop et al., 2021; Bushuiev et al., 2024)], covering specialization to an adduct-defined subset and transfer between spectral libraries. We additionally curate five application-specific GNPS collections using a shared processing pipeline to represent focused scientific domains [(Wang et al., 2016)]. These evaluations show robust improvements in the main benchmark transfer settings and higher entropy similarity across all application libraries. Peak-level analyses further characterize how adaptation improves predictions within the preserved candidate space, revealing increases in precision and F1-score at the peak and intensity level.

## 2 Related Work

#### MS/MS Spectrum Prediction.

Computational mass spectrometry encompasses both spectrum interpretation and molecule-to-spectrum prediction. SIRIUS combines isotope patterns and fragmentation trees for molecular formula and structure annotation [(Dührkop et al., 2019)]. Earlier deep learning approaches focused on direct spectrum regression, including NEIMS for fingerprint-based EI prediction [(Wei et al., 2019)], 3DMolMS for 3D structure-based MS/MS prediction [(Hong et al., 2023)], and GrAFF-MS for graph-based high-resolution spectrum prediction [(Murphy et al., 2023)]. More recently, explicit fragmentation models have further connected predicted peaks to molecular substructures. Iceberg combines autoregressive fragmentation-graph generation with fragment intensity prediction [(Goldman et al., 2024)], whereas FIORA estimates fragment-ion probabilities from single-bond cleavages and their local molecular neighborhoods [(Nowatzky et al., 2025)]. MassFormer uses graph transformers to model molecular structure, whereas FraGNNet introduces a structured probabilistic model for high-resolution spectrum prediction [(Young et al., 2024a; Young et al., 2024b)].

#### Test-Time Training.

Test-time training updates a trained model using information available during inference. TENT minimizes prediction entropy by updating normalization parameters [(Wang et al., 2020)], while CoTTA supports non-stationary streams through an exponential-moving-average teacher, augmentation pseudo-labels, and stochastic restoration [(Wang et al., 2022)]. Beyond computer vision, TAIP adapts interatomic potentials to out-of-distribution molecular configurations using global- and local-structure self-supervision [(Cui et al., 2025)]. Test-time learning has also been explored in mass spectrometry for peptide-spectrum prediction [(Ye et al., 2024)] and *de novo* small-molecule generation from observed spectra [(Mismetti et al., 2026)].

#### Mass Spectral Libraries and Benchmarks.

Public repositories such as GNPS, MassBank, and MetaboLights aggregate spectra across laboratories, scientific domains, and acquisition conditions, providing broad coverage but substantial heterogeneity [(Wang et al., 2016; Horai et al., 2010; Yurekten et al., 2024)]. To support systematic machine learning evaluation, several curated benchmarks have since been developed. NPLIB1 provides a natural-product-oriented collection, MassSpecGym standardizes prediction and retrieval benchmarks, and MS^*n*Lib and SpectraVerse broaden coverage across compounds, adducts, and ionization modes [(Dührkop et al., 2021; Bushuiev et al., 2024; Brungs et al., 2025; Gupta et al., 2026)]. In addition, application-specific collections such as oxylipin libraries and GNPS community subsets reflect concrete scientific settings [(Elloumi et al., 2024)], from which we curate five application-grounded target domains for SPARC.

## 3 Method

We consider MS/MS spectrum prediction from a known molecular structure and its acquisition conditions. Let $\mathbf{x}=(\mathcal{G},\mathbf{c})$ , where $\mathcal{G}$ is the molecular graph and $\mathbf{c}$ contains the available metadata, including precursor adduct, instrument type, and collision energy. The output is a non-negative intensity vector $\mathbf{y}\in\mathbb{R}_{\geq 0}^{B}$ over $B$ fixed $m/z$ resolution bins.

A predictor $F_{\omega}$ estimates the intensity vector as $\hat{\mathbf{y}}=F_{\omega}(\mathbf{x})$ . At deployment, the target molecules and acquisition conditions may differ from those represented during source training. Given a pretrained predictor $F_{\omega_{0}}$ , a target query $x_{t}$ , and a labeled reference library $S=\{(x_{i}^{s},y_{i}^{s})\}_{i=1}^{M}$ , our goal is to specialize the predictor using the query input and reference spectra without using the measured query spectrum in the adaptation objective.

We consider two deployment settings, both with access to a labeled reference library. In the **target-with-validation** setting, labeled target-domain validation spectra guide update acceptance and checkpoint selection. In the **target-only** setting, no target validation labels are used, and updates are accepted by an entropy-based guard. Measured test-query spectra are reserved for evaluation only.

### 3.1 Fragment-Space Preserving Adaptation

SPARC instantiates $F_{\omega}$ with Iceberg, which separates discrete fragment generation from continuous intensity prediction [(Goldman et al., 2024)]. Writing $\omega=(\psi,\theta)$ for the parameters of these two stages respectively, we have

$\mathcal{H}_{\mathbf{x}}=G_{\psi}(\mathbf{x}),\qquad\hat{\mathbf{y}}=f_{\theta}(\mathbf{x},\mathcal{H}_{\mathbf{x}}).$ (1)

Here, $G_{\psi}$ autoregressively constructs a directed acyclic graph fragmentation $\mathcal{H}_{\mathbf{x}}$ of candidate fragments, and $f_{\theta}$ predicts their contributions to the spectrum. The source checkpoint provides the initial parameters $(\psi_{0},\theta_{0})$ . Iceberg-Generate supplies a ranked set of candidate fragments to Iceberg-Score, allowing us to reuse the pretrained generator as a fixed fragmentation prior. Accordingly, SPARC fixes $G_{\psi_{0}}$ and adapts only $\theta$ . Conditioned on molecular and fragment representations and acquisition metadata, the intensity model uses chemically related reference spectra to learn target spectral patterns, emphasizing characteristic fragments and suppressing less relevant candidates. Adaptation therefore changes intensity allocation within the existing candidate space.

The adaptation pipeline uses retrieved spectra in two complementary ways. Their measured intensities directly supervise the student, while the reconstruction errors of an EMA teacher determine the bin-wise weights for consistency on the queries. Student and teacher states persist across successive queries, with stochastic restoration and rollback governing continual updates.

### 3.2 Condition-Aware Chemical Retrieval

SPARC constructs the chemical-local support neighborhood for each query, so the supervision follows the chemical region being processed. For a molecule $\mathbf{x}$ , let $\phi(\mathbf{x})$ be the $\ell_{2}$ -normalized concatenation of its Morgan and hashed AtomPair bit fingerprints [(Rogers and Hahn, 2010; Carhart et al., 1985)]. Each reference spectrum is scored by its fingerprint cosine similarity to the target molecule.

$r_{t,i}=\frac{\phi(x_{t})^{\top}\phi(x_{i}^{s})}{\|\phi(x_{t})\|_{2}\|\phi(x_{i}^{s})\|_{2}}$ (2)

Acquisition compatibility takes precedence over chemical ranking. With the default adduct-based retrieval, references matching the query adduct form the candidate pool. Within this pool, references also matching the query instrument are ranked first, followed by the remaining adduct-compatible references. Each group is sorted by $r_{t,i}$ , and the first $K$ entries form $S_{t}$ . The implementation falls back to global retrieval only when the adduct-compatible pool is empty. Collision energy and precursor $m/z$ remain model inputs but are not hard retrieval filters.

Retrieved spectra contribute according to their chemical relevance. Writing $K_{t}=|\mathcal{S}_{t}|$ and reindexing locally reindexing the entries of $\mathcal{S}_{t}$ , we define

$a_{t,i}=\frac{\exp(r_{t,i}/\tau)}{\sum_{j=1}^{K_{t}}\exp(r_{t,j}/\tau)},\qquad\tau>0,$ (3)

and minimize the similarity-weighted support reconstruction loss

$\mathcal{L}_{\mathrm{sup}}(\theta;\mathcal{S}_{t})=\frac{1}{B}\sum_{i=1}^{K_{t}}a_{t,i}\left\|f_{\theta}(\mathbf{x}_{i}^{s})-\mathbf{y}_{i}^{s}\right\|_{2}^{2}.$ (4)

This term anchors adaptation in measured spectra rather than relying exclusively on the model’s own predictions.

### 3.3 Support-Calibrated Teacher Consistency

The teacher supplies a target prediction, but its reliability need not be uniform across the spectrum [(Tarvainen and Valpola, 2017)]. We initialize the student $\theta$ and teacher $\bar{\theta}$ from $\theta_{0}$ . Before each update, we evaluate the teacher on the retrieved labeled spectra and estimate an error profile across $m/z$ bins:

$\displaystyle e_{t,b}=\frac{1}{K_{t}}\sum_{i=1}^{K_{t}}[f_{\bar{\theta}}(\mathbf{x}_{i}^{s})_{b}-y_{i,b}^{s}]^{2},\qquad c_{t,b}=\exp(-\gamma e_{t,b}),\gamma\geq 0.$

Support errors are averaged uniformly over the retrieved set, whereas retrieval-similarity weights modulate the supervised reconstruction loss. Chemical locality enters the error estimate through support selection. The resulting $c_{t,b}$ is computed without gradients and controls the strength of teacher consistency on the shared $m/z$ grid: larger support reconstruction errors yield weaker constraints. We use these weights as a support-derived regularization signal, rather than as calibrated probabilities of correctness for individual query fragments.

We regularize the student toward the unperturbed teacher prediction, reducing pressure in bins that the teacher reconstructs poorly:

$\mathcal{L}_{\mathrm{con}}=\frac{1}{B}\sum_{b=1}^{B}c_{t,b}\left[f_{\theta}(x_{t})_{b}-\operatorname{sg}\!\left(f_{\bar{\theta}}(x_{t})_{b}\right)\right]^{2}$ (6)

where $\operatorname{sg}$ denotes stop-gradient. The core adaptation objective is

$\mathcal{L}_{\mathrm{adapt}}=\mathcal{L}_{\mathrm{con}}+\lambda_{\mathrm{sup}}\mathcal{L}_{\mathrm{sup}}$ (7)

where $\lambda_{sup}$ controls the weight of direct support supervision. The measured support spectra drive student updates, while teacher consistency limits changes on the current query according to reliability. These weights determine how student model is constrained by the teacher at each bin.

### 3.4 Continual Updates and Drift Control

#### Mechanisms for stabilizing continual updates.

SPARC uses two CoTTA-inspired mechanisms to stabilize continual updates, an EMA teacher and stochastic restoration [(Wang et al., 2022)]. For each query and its retrieved support set, the student takes gradient steps on Eq. (7), and the accepted state is carried to the next query. At inner step $u$ , the optimizer first produces a trial student state $\theta_{u}^{+}$ ; the teacher then tracks this state according to

$\bar{\theta}_{u+1}=\alpha\bar{\theta}_{u}+(1-\alpha)\theta_{u}^{+}.$ (8)

The EMA decay coefficient $\alpha$ is fixed in our implementation. After the teacher update, each trainable student weight or bias entry is independently restored to its source value with probability $\rho$ :

$\displaystyle m_{u,j}\sim\operatorname{Bernoulli}(\rho),\qquad\qquad\theta_{u+1,j}=m_{u,j}\theta_{0,j}+(1-m_{u,j})\theta_{u,j}^{+}.$

Thus, the teacher averages the optimized student before restoration, whereas restoration anchors the student to the pretrained parameters. This ordering smooths the teacher trajectory while limiting cumulative drift in the model that is updated online.

#### Supervised and unsupervised rollback.

Besides stabilizer, SPARC controls the remaining drift with a rollback rule whose evidence depends on whether labeled validation spectra are available. Before each trial update, we snapshot the whole model and optimizer states.

When validation spectra are available, a trial update is accepted only if its post-update validation CosSim remains at least $\eta$ times the pre-update value. This comparison uses validation spectra for the rollback decision, while the adaptation loss remains unchanged.

When validation spectra are unavailable, the same rollback operation uses a label-free entropy guard instead. For a predicted intensity vector $\mathbf{z}$ , define normalized spectral entropy as

$\displaystyle p_{b}(\mathbf{z})$ $\displaystyle=\frac{\max(z_{b},0)}{\sum_{j=1}^{B}\max(z_{j},0)+\epsilon},$ $\displaystyle h(\mathbf{z})$ $\displaystyle=-\frac{1}{\log B}\sum_{b=1}^{B}p_{b}(\mathbf{z})\log[p_{b}(\mathbf{z})+\epsilon].$

Let $\bar{y}^{-}_{u}$ and $\bar{y}^{+}_{u}$ denote the unperturbed teacher predictions for the current query before and after the trial update, respectively. We define

$H^{-}_{u}=h(\bar{y}^{-}_{u}),\qquad H^{+}_{u}=h(\bar{y}^{+}_{u}).$ (11)

We reject the update when $H^{+}_{u}-H^{-}_{u}>\delta$ . This label-free guard rejects updates that abruptly broaden the predicted intensity distribution, providing a lightweight stability criterion.

## 4 Experiments

#### Datasets and benchmarks

Following prior work, we first evaluate SPARC on MassSpecGym (MSG) [(Bushuiev et al., 2024)] and NPLIB1 [(Dührkop et al., 2021)]. We consider adduct-focused specialization from the full MSG dataset to MSG-MNa subset and cross-library transfer from MSG to NPLIB1. MSG $\rightarrow$ MSG-MNa is an adduct-defined subset specialization, as the full-MSG source checkpoint includes M+Na examples. We further use five experimental libraries on GNPS: Drugs of Abuse, 3-Hydroxy Acyl Amides, ECG Acyl Amides C4–C24, Alkylamines–Bile Acids, and SelleckChem FDA. These collections span forensic toxicology, acyl-amide and lipid chemistry, bile-acid conjugates, and approved pharmaceuticals. For all five GNPS target libraries, the MSG training split serves as the labeled reference support library, while target spectra are reserved only for evaluation. To prevent information leakage, Murcko scaffolds were computed for molecules, and support molecules sharing a scaffold with any validation or test molecule were excluded before retrieval [(Bemis and Murcko, 1996)]. Complete preprocessing setting are provided in Supplementary.

#### Evaluation

We evaluate spectral fidelity using cosine similarity (CosSim), Jensen–Shannon entropy similarity (EntSim), and mean squared error (MSE), with entropy as an auxiliary diagnostic. Before scoring, we retain the 100 highest-intensity predicted bins. Comparisons use the successful intersection within methods, and coverage is reported in Supplementary. We additionally evaluate peak-presence and ion-current quality using precision, recall, and F1 after exact-bin matching, with peak- and intensity-level metrics computed from matched prediction and ground-truth.

#### Implementation details and baselines

SPARC retrieves 64 support spectra for each query. During adaptation, SPARC optimizes its objective with Adam using a learning rate of $1\times 10^{-4}$ . Each molecular representation concatenates 2,048 radius-2 Morgan fingerprint bits with 3,072 hashed atom-pair bits. We set the support-loss coefficient to $\lambda_{\mathrm{sup}}=1$ and use $\tau=0.1$ , $\gamma=10$ , $\alpha=0.99$ , $\rho=0.02$ , and $\delta=0.1$ for the remaining adaptation and regularization terms. Finally, SPARC use student model for prediction. We implement all models on NVIDIA A800 (80GB) GPUs.

We compare against NEIMS, GrAFF-MS, FIORA and pretrained Iceberg models as predictor baselines, and TENT and CoTTA on Iceberg as source-free adaptation baselines. Architectural details are reported in Supplementary.

#### Adaptation protocols.

For the MSG and NPLIB1 benchmarks, labeled target-training spectra provide support supervision. SPARC(val) specializes the source checkpoint using target-validation spectra for rollback and checkpoint selection, and is then evaluated without test-time updates. SPARC–TTT starts from the same selected checkpoint and continues adapting on test-query structures and acquisition metadata using entropy-based rollback. The GNPS experiments instead omit validation specialization and use MSG-training spectra as the reference library, with entropy-based rollback throughout online adaptation. Measured test-query spectra are never used in adaptation losses, rollback decisions, or checkpoint selection.

## 5 Results

### 5.1 Prediction heterogeneity and spectral domain shifts.

#### Cross-adduct shift changes both chemistry and fragmentation.

In MassSpecGym, only 19.0% of molecules with M+H spectra also have M+Na spectra. These molecules are enriched for N-free, polyol/carbohydrate-like, and O-rich structures, but depleted for basic amines, aromatic nitrogen, and sulfone/sulfonamides, consistent with known adduct preferences [(Kruve et al., 2013)]. Even among matched molecules, over 50% share no peaks and few neutral losses, reflecting strong adduct-dependent fragmentation [(Liu et al., 2025; de Jonge et al., 2026)]. M+Na spectra also show lower entropy. Detailed analysis are provided in Supplementary.

#### Locality motivates retrieval.

We next ask whether the prediction error is uniform. We visualize this by projecting DreaMS embeddings and molecule fingerprints of dataset samples into a two-dimensional UMAP and coloring each sample by its prediction performance [(Bushuiev et al., 2026)]. Regions of high and low accuracy occur within every split and in both molecule and spectra views (Fig. 2). This qualitative pattern is supported in Supplementary. Because errors cluster locally, fine-tuning on the whole support set can improve performance across the entire local neighborhood, turning test-time training into genuine domain specialization [(Huber et al., 2021b)].

> Figure 2: **Prediction performance is locally structured in spectral and molecule spaces.**

### 5.2 SPARC Specializes across and within Domains

We first evaluate SPARC under explicit domain shifts. On MSG $\rightarrow$ MSG-MNa, SPARC raises EntSim and CosSim from 0.180/0.280 for the pretrained MSG checkpoint to 0.274/0.370 after validation-stage specialization, with SPARC–TTT further reaching a CosSim of 0.376 (Table 1). The adapted model also exceeds the Iceberg model trained directly on M+Na, which obtains 0.262/0.348. SPARC therefore recovers a substantial part of the adduct-specific prediction gap through reference-guided specialization of the pretrained model.

> Table 1: Test performance for MSG $\rightarrow$ MSG-MNa and MSG $\rightarrow$ NPLIB1 transfer.

| Method | Entropy | MSE | EntSim | CosSim |
|---|---|---|---|---|
| *MSG → MSG-MNa (MSG initialized)* | | | | |
| NEIMS | 4.150 | 14.461 | 0.072 | 0.072 |
| GrAFF-MS | 4.134 | 15.822 | 0.075 | 0.071 |
| FIORA | 3.015 | 1.020 | 0.063 | 0.071 |
| Iceberg–MSG | 3.461 | 1.242 | 0.180 | 0.280 |
| Iceberg–MNa | 2.485 | 1.006 | 0.262 | 0.348 |
| SPARC(val) | 2.715 | 0.895 | 0.274 | 0.370 |
| SPARC-TTT | 2.923 | **0.882** | **0.284** | **0.376** |
| Iceberg(tent) | 2.077 | 1.183 | 0.229 | 0.290 |
| Iceberg(cotta) | 3.419 | 1.189 | 0.191 | 0.288 |
| *MSG → NPLIB1 (MSG initialized)* | | | | |
| NEIMS | 3.568 | 20.246 | 0.392 | 0.363 |
| GrAFF-MS | 3.396 | 21.170 | 0.330 | 0.280 |
| FIORA | 1.900 | 1.317 | 0.369 | 0.412 |
| Iceberg-MSG | 3.586 | 1.269 | 0.470 | 0.517 |
| Iceberg-NPLIB1 | 3.516 | 1.217 | 0.521 | 0.586 |
| SPARC(val) | 3.112 | 1.063 | 0.559 | 0.630 |
| SPARC–TTT | 3.128 | **1.041** | **0.575** | **0.650** |
| Iceberg(tent) | 3.052 | 1.252 | 0.490 | 0.517 |
| Iceberg(cotta) | 3.560 | 1.245 | 0.472 | 0.518 |

Starting from the MSG checkpoint, specialization using NPLIB1 training spectra as support and validation-guided rollback and checkpoint selection improves EntSim and CosSim from 0.470/0.517 to 0.559/0.630 (Table 1). Across both transfer settings, validation-guided specialization provides the main performance gain, with test-stream continuation yielding additional refinement as target queries arrive. Thus, the benefit is not confined to the adduct subset but persists when transferring to a distinct library. A separate controlled comparison matches source initialization, target-training support access, validation protocol, and held-out test evaluation to isolate the benefit beyond retrieval-only fine-tuning. On NPLIB1, similarity-weighted retrieved-support fine-tuning achieves 0.5873 CosSim, compared with 0.5545 for global fine-tuning, supporting the value of chemically conditioned training beyond access to labeled target-domain spectra alone.

> Table 2: Test performance for MSG M+H and NPLIB1.

| Method | Entropy | MSE | EntSim | CosSim |
|---|---|---|---|---|
| *MSG M+H (MSG initialized)* | | | | |
| NEIMS | 3.982 | 16.180 | 0.184 | 0.162 |
| GrAFF-MS | 3.756 | 16.713 | 0.169 | 0.137 |
| FIORA | 1.742 | 0.917 | 0.434 | 0.460 |
| Iceberg–MSG | 3.477 | **0.853** | 0.462 | 0.529 |
| SPARC(val) | 2.866 | 0.907 | 0.494 | 0.532 |
| SPARC–TTT | 2.794 | 0.880 | **0.505** | **0.547** |
| *NPLIB1 (NPLIB1 initialized)* | | | | |
| NEIMS | 3.349 | 20.652 | 0.324 | 0.280 |
| GrAFF-MS | 3.521 | 19.689 | 0.384 | 0.362 |
| FIORA | 1.596 | 1.237 | 0.419 | 0.484 |
| Iceberg-NPLIB1 | 3.516 | 1.217 | 0.521 | 0.586 |
| SPARC(val) | 2.925 | 1.107 | 0.559 | 0.616 |
| SPARC–TTT | 2.944 | **1.092** | **0.565** | **0.628** |

SPARC can also refine predictors that are already matched. We apply the same adaptation procedure within MSG M+H and within NPLIB1, where the backbone was trained on the target domain itself (Table 2). On the dominant MSG M+H subset, SPARC increases EntSim and CosSim from 0.462/0.529 to 0.505/0.547, and increases EntSim and CosSim from 0.521/0.586 to 0.565/0.628 on NPLIB1. These within-domain gains show that retrieved reference spectra provide a useful local refinement signal even after the predictor has already learned the target-domain distribution, making SPARC a test-time specialization stage rather than only a mechanism for correcting domain shifts.

### 5.3 SPARC Improves Spectral Purity by Suppressing Spurious Peaks

We next examine how SPARC redistributes intensity within the frozen fragmentation space. For peak-quality evaluation on M+H and M+Na, we follow the Iceberg evaluation setting: retain the 100 highest-intensity predicted bins, remove peaks below 1% of the predicted base-peak intensity, and match the remaining bins to the experimental spectrum. Both SPARC and SPARC–TTT improve intensity-weighted precision and F1 (Table 3), concentrating more predicted intensity on experimentally supported peaks. We further rank the saved M+Na top-100 predictions by intensity and assess agreement with experimental peak support and intensities using average precision (AP), NDCG, and Spearman correlation on matched bins. Improvements across these measures indicate better prioritization of supported peaks and more faithful relative intensity ordering.

Besides, we compare Iceberg and the validation-selected SPARC checkpoint over the complete candidate space, progressively adding peaks in descending predicted-intensity order until matched experimental peaks account for 25%, 50%, 75%, or 100% of the experimental ion current recoverable within the frozen candidate space. We compare purity at each coverage level and find that purity increases at full recoverable coverage, showing that less unsupported predicted intensity accompanies comparable experimental signal recovery.

> Table 3: Peak quality, candidate ranking, and spectral purity of Iceberg and SPARC.

| Method | MSG M+H Peak Prec. | Recall | F1 | MSG M+H Inten Prec. | Recall | F1 | MSG M+Na Peak Prec. | Recall | F1 | MSG M+Na Inten Prec. | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Iceberg | 0.203 | 0.550 | 0.297 | 0.465 | 0.756 | 0.576 | 0.039 | 0.159 | 0.062 | 0.153 | 0.314 | 0.206 |
| SPARC | 0.264 | 0.449 | 0.333 | 0.581 | 0.691 | 0.632 | 0.061 | 0.097 | 0.075 | 0.361 | 0.297 | 0.326 |
| SPARC–TTT | 0.271 | 0.438 | 0.335 | 0.593 | 0.687 | 0.637 | 0.045 | 0.112 | 0.074 | 0.340 | 0.312 | 0.327 |

| Method | MSG M+Na Ranking AP | N@10 | N@50 | Spear | MSG M+Na Purity P@25 | P@50 | P@75 | P@100 | MSG M+H Purity P@25 | P@50 | P@75 | P@100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Iceberg | 0.402 | 0.508 | 0.567 | 0.268 | 0.459 | 0.444 | 0.414 | 0.383 | 0.804 | 0.765 | 0.722 | 0.664 |
| SPARC | 0.474 | 0.612 | 0.648 | 0.409 | 0.561 | 0.573 | 0.569 | 0.567 | 0.809 | 0.771 | 0.740 | 0.699 |
| SPARC–TTT | 0.485 | 0.624 | 0.664 | 0.410 | – | – | – | – | – | – | – | – |

(Tables 1-3 re-typed from the arXiv HTML; the automatic conversion had merged side-by-side sub-tables and dropped Table 3.)

Fig. 3 illustrates this effect: the source prediction assigns substantial intensity to low- $m/z$ peaks, whereas the adapted predictions suppress many of these peaks and concentrate relative intensity on the dominant peak. Together, these results show that useful target-domain corrections can be made within the existing candidate space by changing which fragments receive substantial intensity.

> Figure 3: **Representative example of prediction from SPARC.** Each displayed spectrum is normalized, and peaks with intensities below 1% are removed.

### 5.4 SPARC Transfers to Application-Specific Target Domains

We next evaluate target-only specialization on five application-specific GNPS libraries using MSG-training spectra as references, without a validation-specialization stage. Retrieval follows the acquisition-aware policy in Sec. 3.2, and online updates use entropy-based rollback.

Measured target-library spectra are reserved for evaluation. SPARC achieves the best EntSim among the compared predictors on every library and the best scores across all three reported metrics on GNPS-A/B and SC-FDA. These results demonstrate specialization to application-defined query streams using an external reference library.

> Table 4: Performance on Drugs of Abuse, 3HAA, ECG, GNPS-A/B, and SC-FDA. All models are initially trained on the MSG dataset.

| | DoA | | | 3HAA | | | ECG | | | GNPS-A/B | | | SC-FDA | | |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Method | MSE | EntSim | Cos | MSE | EntSim | Cos | MSE | EntSim | Cos | MSE | EntSim | Cos | MSE | EntSim | Cos |
| NEIMS | 19.90 | 0.198 | 0.127 | 12.84 | 0.386 | 0.382 | 34.33 | 0.184 | 0.145 | 18.05 | 0.409 | 0.242 | 14.75 | 0.148 | 0.110 |
| GrAFF-MS | 19.98 | 0.149 | 0.084 | 15.23 | 0.238 | 0.173 | 34.49 | 0.145 | 0.117 | 19.84 | 0.324 | 0.179 | 15.57 | 0.157 | 0.107 |
| FIORA | 1.078 | 0.427 | 0.458 | 0.935 | 0.395 | 0.397 | 2.836 | 0.140 | 0.117 | 1.009 | 0.393 | 0.488 | 0.893 | 0.362 | 0.405 |
| Iceberg | **1.057** | 0.415 | 0.483 | 0.904 | 0.490 | 0.509 | **2.621** | 0.178 | 0.223 | 0.960 | 0.504 | 0.511 | 0.925 | 0.322 | 0.379 |
| SPARC | 1.058 | **0.482** | **0.509** | **0.901** | **0.508** | **0.514** | 2.654 | **0.205** | 0.246 | **0.919** | **0.534** | **0.569** | **0.839** | **0.389** | **0.435** |
| w/o rollback | 1.068 | 0.451 | 0.488 | 0.940 | 0.493 | 0.497 | 2.631 | 0.202 | **0.252** | 1.109 | 0.516 | 0.536 | 0.920 | 0.367 | 0.391 |

### 5.5 Component Ablation

Table 5 compares component ablations under adaptation on the MSG $\rightarrow$ MSG-MNa transfer. All tested ablations reduce CosSim relative to the full method. Removing similarity-based support retrieval produces the largest decrease, whereas removing stochastic restoration has the smallest effect. These comparisons identify similarity-based support use as the most influential component among the tested ablations.

> Table 5: **Ablation Study of SPARC Components.**

| Method | MSE | EntSim | CosSim |
|---|---|---|---|
| -similarity-based support retrieval | 0.9859 | 0.2595 | 0.3441 |
| -support-calibrated bin confidence | 0.8889 | 0.2637 | 0.3514 |
| -stochastic restoration | 0.8840 | 0.2720 | 0.3692 |
| -per-query rollback | 0.8977 | 0.2656 | 0.3631 |
| SPARC | **0.8804** | **0.2742** | **0.3755** |

These results support the roles of chemically relevant references, direct support supervision, and stochastic restoration in continual adaptation. Removing similarity-based support produces the clearest degradation, indicating that adaptation depends largely on local chemical relevance. Removing stochastic restoration leads to the smallest decrease in CosSim, suggesting that this mechanism is not uniformly necessary and that allowing the adapted model to move farther from the source parameters may be beneficial for mass spectrum prediction.

## 6 Limitations

SPARC has two limitations. First, it is bounded by the fragmentation space inherited from the pretrained predictor. Freezing the fragment generator stabilizes adaptation but restricts SPARC to reweighting candidate fragments and it can’t recover an omitted diagnostic fragment. Jointly expanding the candidate space without destabilizing online adaptation can be an important direction for domains with unseen fragmentation pathways.

Second, SPARC assumes that chemically similar, acquisition-compatible support spectra provide transferable supervision. Poor support coverage or a fingerprint-caused mismatch can bias both the supervised update and the support-derived reliability estimate. Continual updates further introduce dependence on target-stream order, while entropy-based rollback limits abrupt drift without guaranteeing correct peak locations. Query-specific uncertainty estimates and order-robust safeguards aligned more directly with spectral fidelity could mitigate these limitations.

## 7 Conclusion

We introduced SPARC, a retrieval-guided test-time specialization framework for pretrained MS/MS predictors. SPARC preserves the fragmentation space and adapts fragment intensities using chemically related reference spectra, with support reconstruction errors weighting teacher consistency. Validation-assisted specialization improves benchmark spectral similarity, with further gains from online continuation. Without validation specialization, entropy-guarded adaptation using MSG references improves EntSim across all GNPS application libraries. Peak-level analyses associate these gains with higher spectral purity and intensity redistribution within the existing candidate space. Together, these results support reference-guided specialization as an extension of pretrained predictors when compatible labeled reference spectra are available.
