# SPARC: Transferable Mass Spectrum Prediction via Reference-Guided Test-time Specialization

| | |
|---|---|
| Authors, venue, year | Yunhua Zhong, Runting Li, Yifan Li, Pan Liu, Zhiwen Yang, Zikun Wang, Yixuan Tang, Jun Xia (HKUST Guangzhou et al.). arXiv 2609.35649v1 (2026) |
| Links | arXiv https://arxiv.org/abs/2609.35649 ; HTML https://arxiv.org/html/2609.35649v1 ; no code link in the paper |
| Full text | [full/sparc.md](full/sparc.md) |
| Task | forward prediction (molecule → MS/MS) with retrieval-guided test-time adaptation of a pretrained predictor |
| Input → output | molecular graph + adduct, instrument, collision energy (+ a labeled reference library) → binned intensity vector; ICEBERG backbone whose intensity model is adapted per query |

## Claim in one paragraph

A pretrained forward model degrades when the target domain (adduct, library, application area) differs from
its training data. SPARC keeps ICEBERG's fragment generator frozen and, for each target molecule, retrieves
64 chemically similar, acquisition-compatible reference spectra from a labeled library. It then takes
gradient steps on the intensity model only: a supervised reconstruction loss on the retrieved spectra plus a
consistency loss toward an EMA teacher, down-weighted in m/z bins where the teacher reconstructs the retrieved
spectra badly. The adapted state carries over to the next query (CoTTA-style continual adaptation with
stochastic restoration and rollback). The measured query spectrum is never used. Headline: MSG → MSG-MNa
(the [M+Na]+ subset) CosSim rises from 0.280 (ICEBERG-MSG) to 0.370 (SPARC(val)) and 0.376 (SPARC-TTT),
above an ICEBERG trained directly on M+Na (0.348); MSG → NPLIB1 from 0.517 to 0.630/0.650 (Table 1).
Within-domain refinement also helps (MSG M+H 0.529 → 0.547; NPLIB1 0.586 → 0.628; Table 2). The paper
reports spectral similarity only. It has no retrieval or identification experiment.

## Method

- Backbone (Sec. 3.1): ICEBERG. The generator G_psi builds a fragmentation DAG and is frozen at its source
  weights. Only the intensity model f_theta is adapted, so adaptation can only re-weight existing candidate
  fragments and cannot add a missing one (Sec. 6).
- Retrieval (Sec. 3.2, Sec. 4): phi(x) is an L2-normalized concatenation of 2,048-bit radius-2 Morgan and
  3,072-bit hashed atom-pair fingerprints. Cosine similarity r ranks references. The policy is acquisition
  first: only references with the query's adduct are eligible, same-instrument references rank ahead of the
  rest, and each group is sorted by r. The top K = 64 form the support set S_t. Retrieval falls back to the
  global library only when the adduct pool is empty. CE and precursor m/z are model inputs, not filters.
- Losses (Eqs. 3-7):
  - a_i = softmax(r_i / tau) with tau = 0.1.
  - L_sup = (1/B) sum_i a_i ||f_theta(x_i) - y_i||^2, a squared error over B fixed m/z bins.
  - Teacher per-bin error on the support set: e_b = mean_i (f_teacher(x_i)_b - y_i,b)^2, giving the weight
    c_b = exp(-gamma e_b) with gamma = 10.
  - L_con = (1/B) sum_b c_b (f_theta(x_t)_b - sg(f_teacher(x_t)_b))^2.
  - L_adapt = L_con + lambda_sup L_sup with lambda_sup = 1.
- Continual stabilizers (Sec. 3.4): the EMA teacher uses alpha = 0.99. Stochastic restoration resets each
  weight to its source value with probability rho = 0.02. A per-update rollback either requires validation
  CosSim to stay at least eta times its pre-update value (eta not reported) or, label-free, rejects updates
  that raise the normalized entropy of the teacher's query prediction by more than delta = 0.1.
- Optimizer: Adam at lr 1e-4 on NVIDIA A800 GPUs (Sec. 4). The number of inner steps per query, the bin
  width, and wall-clock cost are not reported.
- Protocols (Sec. 4):
  - SPARC(val) uses the target domain's labeled training spectra as support and target validation spectra
    for rollback and checkpoint selection. It is then frozen for test.
  - SPARC-TTT continues adapting on the test-query structures with entropy rollback.
  - The GNPS experiments are target-only: MSG training spectra are the support library and no validation
    stage is used.

## Data

- Benchmarks: MassSpecGym (MSG, all adducts, plus subsets M+H and MNa = [M+Na]+) and NPLIB1 (Sec. 4). The
  MSG split used (MCES or other) and the NPLIB1 split are not stated in the main text, which points to a
  Supplementary that is not part of the arXiv HTML.
- Five GNPS application libraries: Drugs of Abuse (DoA), 3-Hydroxy Acyl Amides (3HAA), ECG Acyl Amides
  C4-C24 (ECG), Alkylamines-Bile Acids (GNPS-A/B), and SelleckChem FDA (SC-FDA). Their sizes are not given in
  the main text.
- Leakage control (Sec. 4): support molecules that share a Murcko scaffold with any validation or test
  molecule are excluded before retrieval. This is strict. It removes exactly the close analogs that would
  help most.
- Domain-shift statistics (Sec. 5.1): only 19.0% of MSG molecules with M+H spectra also have M+Na spectra.
  Among matched molecules, more than 50% share no peaks between the two adducts.
- Forbidden sources: the paper reports no NIST, NPAtlas, NPASS or HMDB use. All data is MSG, NPLIB1 and
  GNPS.

## Results

Metrics are computed after keeping the top 100 predicted bins, on the intersection of successful predictions
across methods (Sec. 4). No candidate ranking or retrieval is evaluated anywhere. Every number below is
spectrum-level similarity to the measured spectrum.

Table 1 (transfer; source checkpoint trained on full MSG):

| Method | Entropy | MSE | EntSim | CosSim |
|---|---|---|---|---|
| *MSG → MSG-MNa* | | | | |
| FIORA | 3.015 | 1.020 | 0.063 | 0.071 |
| Iceberg–MSG | 3.461 | 1.242 | 0.180 | 0.280 |
| Iceberg–MNa (trained on M+Na) | 2.485 | 1.006 | 0.262 | 0.348 |
| SPARC(val) | 2.715 | 0.895 | 0.274 | 0.370 |
| SPARC-TTT | 2.923 | 0.882 | 0.284 | 0.376 |
| Iceberg(tent) | 2.077 | 1.183 | 0.229 | 0.290 |
| Iceberg(cotta) | 3.419 | 1.189 | 0.191 | 0.288 |
| *MSG → NPLIB1* | | | | |
| FIORA | 1.900 | 1.317 | 0.369 | 0.412 |
| Iceberg-MSG | 3.586 | 1.269 | 0.470 | 0.517 |
| Iceberg-NPLIB1 | 3.516 | 1.217 | 0.521 | 0.586 |
| SPARC(val) | 3.112 | 1.063 | 0.559 | 0.630 |
| SPARC–TTT | 3.128 | 1.041 | 0.575 | 0.650 |
| Iceberg(tent) | 3.052 | 1.252 | 0.490 | 0.517 |
| Iceberg(cotta) | 3.560 | 1.245 | 0.472 | 0.518 |

NEIMS and GrAFF-MS are also in Table 1. They have CosSim 0.072/0.071 on MNa and 0.363/0.280 on NPLIB1, with
MSE around 14-21, an order of magnitude above every other row. That points to a normalization mismatch, not
merely worse models.

Table 2 (within-domain refinement; backbone trained on the same domain):

| Method | Entropy | MSE | EntSim | CosSim |
|---|---|---|---|---|
| *MSG M+H (MSG initialized)* | | | | |
| FIORA | 1.742 | 0.917 | 0.434 | 0.460 |
| Iceberg–MSG | 3.477 | 0.853 | 0.462 | 0.529 |
| SPARC(val) | 2.866 | 0.907 | 0.494 | 0.532 |
| SPARC–TTT | 2.794 | 0.880 | 0.505 | 0.547 |
| *NPLIB1 (NPLIB1 initialized)* | | | | |
| FIORA | 1.596 | 1.237 | 0.419 | 0.484 |
| Iceberg-NPLIB1 | 3.516 | 1.217 | 0.521 | 0.586 |
| SPARC(val) | 2.925 | 1.107 | 0.559 | 0.616 |
| SPARC–TTT | 2.944 | 1.092 | 0.565 | 0.628 |

- Locality control (Sec. 5.2, text only): on NPLIB1, similarity-weighted retrieved-support fine-tuning reaches
  0.5873 CosSim versus 0.5545 for global fine-tuning on the same target-training data. Chemical locality
  therefore adds value beyond simply having target data.
- Peak quality (Table 3; top 100 bins, peaks below 1% of base removed, exact-bin match). On MSG M+H, peak
  precision goes 0.203 → 0.264 (SPARC) and recall 0.550 → 0.449. Intensity-weighted precision goes
  0.465 → 0.581, recall 0.756 → 0.691, and F1 0.576 → 0.632. On M+Na, intensity-weighted F1 goes
  0.206 → 0.326. M+Na ranking of predicted bins: AP 0.402 → 0.474 (TTT 0.485), Spearman 0.268 → 0.409.
  Gains therefore come from suppressing unsupported, mainly low-m/z peaks (Fig. 3) at some cost in recall.
- GNPS target-only (Table 4; CosSim, ICEBERG → SPARC): DoA 0.483 → 0.509; 3HAA 0.509 → 0.514;
  ECG 0.223 → 0.246; GNPS-A/B 0.511 → 0.569; SC-FDA 0.379 → 0.435. MSE is worse than ICEBERG on DoA
  (1.058 vs 1.057) and ECG (2.654 vs 2.621).
- Ablation (Table 5; MSG → MNa, CosSim): full 0.3755. Without similarity-based retrieval 0.3441, without
  support-calibrated bin confidence 0.3514, without per-query rollback 0.3631, without stochastic restoration
  0.3692.

## Limitations and caveats

- No identification metric. Higher cosine against the truth's spectrum says nothing about whether the truth's
  predicted spectrum now beats decoys' predicted spectra. Adaptation is per query molecule, and in a
  retrieval setting each candidate would get its own neighbors and its own adaptation, which the paper never
  tests.
- On MSG and NPLIB1, SPARC(val) uses labeled target-domain training and validation spectra. That is ordinary
  domain fine-tuning with a locality prior, not label-free test-time adaptation. Only the GNPS experiments
  are target-only, and their gains are small on 3HAA (+0.005 cos) and mixed on MSE.
- Continual adaptation depends on stream order (authors concede, Sec. 6). The single-run numbers have no CIs
  or seeds.
- Bin width, split definitions, per-query cost, and coverage of the "successful intersection" are deferred to
  a Supplementary that is not available.
- The frozen generator caps the method: it can only redistribute intensity over fragments ICEBERG already
  proposes (Sec. 6).

## Relevance to CASMI

- Architectural fit. SPARC's split of a frozen fragment support with adapted intensities maps directly onto
  forward-v2. Our support is enumerated, not generated, so it is already "frozen", and only the ion and
  intensity heads would be adapted. Their peak analysis, where gains come from removing spurious intensity,
  echoes our loss decomposition: 38% of the loss is shared-peak density, and the discriminating evidence is
  intensity on shared peaks, not reach. In principle, local intensity recalibration targets the right
  quantity.
- Domain shift. The paper's main lever is adapting to an under-represented acquisition or chemistry domain
  using nearby labeled spectra. Our natural-product timsTOF/Enveda test domain is that situation. The
  NPLIB1 transfer (+0.11 CosSim, Table 1) is the closest analog, but it used labeled target-domain spectra,
  which we lack for the test instrument.
- What their evidence does not cover. Our own ablations show that better likelihood did not give better
  ranking (dropout 0.1), and likelihood and ranking gradients were nearly opposed on a shared head (cosine
  -0.95 to -0.995). SPARC optimizes reconstruction only, so its cosine gains are weak evidence for MRR@25.
- Concern 1 (extrapolation). Same-formula near-isomers share most nearest neighbors with the truth.
  Adaptation on that shared support would shift truth and rivals alike, which limits how much it can
  separate them.
- Concern 2 (extrapolation). If each candidate is adapted on its own neighbors, database-like candidates get
  denser neighborhoods and better-calibrated predictions than generated near-isomers. That could deepen the
  database-vs-generated gap (forward top-1 np 0.470 database-only vs 0.195 generated-only).
- Recommendation (testable, cheap first):
  - Do per-challenge rather than per-candidate adaptation. For each validation query, take the union of the
    stage-2 shortlist's top 25.
  - Retrieve K = 64 permitted training spectra with the same adduct, preferring the closest instrument or
    domain, by Morgan+AtomPair cosine to that union. Exclude the candidates' own InChIKey first blocks, and
    exclude scaffold-sharing spectra as SPARC does.
  - Take a few Adam steps (lr 1e-4) on the ion head only with our weighted density likelihood plus a
    teacher-consistency term, then rescore the shortlist with one shared adapted model.
  - Compare MRR@25 against fwd-v2 and against a control that fine-tunes on 64 random same-domain spectra.
    The control isolates locality, mirroring their 0.5873 vs 0.5545 check.
  - Report database-only and generated-only top-1 separately.
  - Cost: encoder outputs can be cached, so head-only steps should fit the T4 budget, but this needs
    measuring.
  - If per-challenge adaptation does not lift generated-only top-1, drop it. Offline domain fine-tuning of
    the ion head on permitted timsTOF/natural-product spectra is the simpler version of the same idea.
