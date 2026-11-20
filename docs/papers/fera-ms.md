# FERA-MS: formula- and collision-energy-aware tandem mass spectrum prediction for molecular identification

| | |
|---|---|
| Authors, venue, year | Runquan Lai, Weihua Li (Yunnan University); ChemRxiv preprint v1, 24 Aug 2026, formatted as a Bioinformatics submission; not peer reviewed |
| Links | https://chemrxiv.org/doi/full/10.26434/chemrxiv.15007794/v1 ; code https://github.com/lrq-one/FERA-MS (BSD-3; no checkpoints, no data) |
| Full text | [full/fera-ms.md](full/fera-ms.md) (main text only; the supplement, Texts S1-S13 and Tables S1-S26, was not posted and was not obtained) |
| Task | forward prediction (MS/MS simulation), evaluated by fixed-pool candidate ranking |
| Input → output | molecular graph + absolute collision energy (ACE) + precursor context ([M+H]+ only) → sparse spectrum on a 0.01 Da grid |

## Claim in one paragraph

FERA-MS is a FraGNNet-style fragment-DAG forward model. The authors' code reuses FraGNNet's runtime. To it they add
three things: hydrogen-transfer and neutral-loss "ion channels" per fragment, collision energy injected at several
places in the DAG scorer instead of once, and a post-hoc chain of LightGBM reranker, residual MLP allocator and local
m/z smearing. The data are 19,659 NIST20 QTOF [M+H]+ spectra of 2,274 molecules. Spectra at different energies are
kept separate rather than merged. FERA-MS beats retrained NEIMS, MassFormer, FraGNNet-D3 and ICEBERG baselines on
0.01 Da binned cosine. Random split: micro CBIN 0.656 vs 0.540 for NEIMS. Scaffold split: 0.622 vs 0.486 (Table 1).
For identification, the truth is ranked against its 49 most Morgan-similar PubChem structures of the same mass
(±10 ppm). Top-1 is 28.9% / 28.5% (random / scaffold) vs 19.4% / 20.0% for FraGNNet-D3 (Table 3). The whole study
is NIST20, which is forbidden for us.

## Method

**Fragment support (Sec. 2.3, Fig. 1A).** The support is enumerated offline, once per molecule. Recursive bond
removal builds a depth-3 fragment DAG. Nodes are connected components and edges are cleavage events with
"cut-chemistry" features. This is the FraGNNet-D3 construction; the repository's fragment code is FraGNNet's
`compute_frags` Cython. Each structural node v expands into exact-mass ion candidates c = (v, h, l):

    mu_c = M(f_v) + h * m_H - Delta_l

- f_v is the fragment formula. h is a signed hydrogen shift; the code constant MAX_H_TRANSFER = 4, also bounded by
  the fragment's H count. The paper says only "bounded".
- Delta_l is an optional neutral-loss channel. Fig. 1 lists H2O, CO, CO2 and NH3. The code's fallback templates also
  contain H2, CH2, CH4 and C2H4.
- Neutral-loss channels are attached only to depth-3 frontier nodes. They work as a cheap "depth 4" without
  extending the DAG.
- Candidates with the same source and the same mass are merged, keeping their provenance.

**Coverage, Fig. 2A, random test.**

| Support | Observed peaks covered | Observed intensity covered |
|---|---|---|
| D1 | 4.6% | 13.0% |
| D2 | 23.8% | 33.4% |
| D3 | 37.5% | 46.7% |
| D3 + H | 85.5% | 91.8% |
| D3 + H + NL | 92.7% | 96.3% |

The scaffold split ends at 92.1% / 96.3%. A same-count control with circularly shifted masses covers only 7.1% /
6.6%. Hydrogen shifts carry most of the coverage gain. On this QTOF NIST subset, about half the intensity is at
H-shifted masses rather than at the bare cut-fragment mass.

**Neural scorer (Sec. 2.4, Fig. 1B).**
- **Encoders.** A molecular GINE (256 hidden, 4 layers in the base config) encodes the precursor. Fragment atom
  masks pool its atom embeddings to initialise the DAG nodes. A second GINE (256 hidden, 4 layers) runs over the DAG
  with the cut-chemistry edge features.
- **Output.** A joint distribution over (fragment x formula x H channel) "CE-aware joint logits".
- **Out-of-support head.** An OOS head reserves probability mass for observed ions outside the enumerated support
  (FraGNNet's mechanism; `predict_oos: true` and `oos_loss: true` in the refinement configs).
- **Collision energy.** ACE enters through "bounded residual controllers" at four places: fragment-state gate,
  cleavage-transition gate, path/depth prior, and formula/H response. There is also a "CE-guided DAG flow" stage,
  kept only if it improves validation. A spectrum-level interaction module refines the top-scoring candidates.
  Exact equations are in the unposted Supplementary Text S3.

**Rendering (Eq. 2).** Each candidate c is spread over five m/z entries:

    m_ck = mu_c + delta_k,   delta_k in {-0.002, -0.001, 0, 0.001, 0.002} Da
    r_ck = pi_c(e) * alpha_k * sigmoid(g_ck)^s_g,   s_g = 0.5

- pi_c(e) is the ACE-conditioned candidate probability.
- alpha_k is a normalised Gaussian prior with sigma = 0.0012 Da.
- g_ck is a learned "rendered-entry gate" logit.
- Entries are renormalised per spectrum and accumulated on the 0.01 Da grid. This is a learned, soft mass-error
  model that keeps exact-mass peaks from falling across a 0.01 Da bin edge.

**Hybrid reranking and allocation (Sec. 2.5, Eq. 3).** These run after the neural backbone is frozen:

    u_ic = log p_backbone_ic + eta_GBM * H_GBM(x_ic) + 0.4 * A_Psi(x_ic)
    p_final_ic = exp(u_ic / T) / sum_c' exp(u_ic' / T),   T = 1

- H_GBM is a LightGBM regressor. It predicts a bounded residual from a 76-dimensional descriptor (Table S5, not
  available). The descriptor holds backbone score and rank, candidate mass context, local candidate density,
  CE/precursor context, local structure, and latent backbone features.
- A_Psi is a candidate-wise residual MLP, the "spectrum allocator".
- Both terms act per candidate. The only competition between candidates is the shared softmax over all candidates of
  one spectrum.

**Training (Sec. 2.6, code).** The stages are sequential:
1. Backbone: 40 epochs, then a 10-epoch continuation.
2. Control fitting: 5 epochs.
3. Formula/H and CE refinement.
4. Rendering and gate.
5. LightGBM fit on train.
6. Allocator.

Validation selects the checkpoint at every stage.

The primary objective in the configs is FraGNNet's sparse mass-tolerance cross-entropy (`loss_type: cross_entropy`,
`sparse_cross_entropy_vec`). For each observed peak j with normalised intensity y_j (raw intensity, not sqrt):

    L_in = - sum_j y_j * log sum_{c: |m_j - mu_c| <= tol} p_c * N(m_j; mu_c, tol^2)
    L_oos = - (sum of y_j over peaks with no candidate within tol) * log p_OOS

The refinement configs set tol = 0.006 Da absolute. The paper adds "spectrum-derived formula and rendered-entry
targets", defined in Supplementary Text S4, which is not available.

The code also contains `candidate_presence_rank_loss`. It is a softplus pairwise loss that pushes predicted ions
matching an observed peak above the highest-scoring predicted ions matching no peak, weighted by intensity^0.5. It
is switched off (`use_candidate_presence_rank_loss: false`) in the locked configs.

Nothing in the training is discriminative against other structures. All losses are within a single spectrum.

**Six questions.**
- (a) Fragment support: enumerated (depth-3 bond-cut DAG plus H-shift and neutral-loss channels), with an OOS
  bucket for the rest.
- (b) Intensity: a normalised categorical over ion candidates, trained by peak-likelihood cross-entropy with
  Gaussian mass tolerance and an OOS term. A LightGBM and MLP residual over log-probabilities is added after
  training.
- (c) Collision energy: each ACE spectrum is a separate target (no merging), with multi-level ACE conditioning.
  Ranking uses one spectrum per query, so a molecule's spectra at several energies are never combined as evidence.
  Molecule-macro numbers only average over queries.
- (d) Instrument: none. The data are one acquisition class (QTOF/CID, [M+H]+), so the model is single-instrument.
- (e) Training against candidate structures: none.
- (f) No MassSpecGym results. NIST20 only, and FERA-MS is not compared with ICEBERG 2.0 or GLACIER. ICEBERG (v1) is
  in Table 1 but not in Table 3. No comparable-protocol claim is possible.

## Data

- **Source.** NIST20 HR-MS/MS: QTOF/CID, positive mode, [M+H]+, with recorded ACE. This gives 19,659 spectra from
  2,274 molecules, ACE 1-60 eV (median 20). **NIST is forbidden for us; no part of this model or its weights is
  usable.**
- **Splits.** Each is 60/20/20 by molecule.
  - Molecule-disjoint "random": 11,774 / 3,954 / 3,931 spectra, from 1,362 / 456 / 456 molecules.
  - Bemis-Murcko scaffold-disjoint: 11,741 / 3,958 / 3,960 spectra, from 1,374 / 450 / 450 molecules. Acyclic
    molecules are singleton groups.
- Test sets were locked before development, and the paper reports three seeds (42-44).
- The dataset is small: about 1.4k training molecules. That is much smaller than the NIST20 sets used by
  FraGNNet or ICEBERG, which have about 20-30k molecules.

## Results

**Spectrum prediction (Table 1).** Mean ± sd over 3 seeds, raw intensity, 0.01 Da bins. CBIN is binned cosine and
JSS is Jensen-Shannon similarity. Baselines were retrained by the authors with "model-specific ACE adaptations"
(Supplementary Text S8, not available).

| Split | Model | Micro CBIN | Macro CBIN | Micro JSS | Macro JSS |
|---|---|---|---|---|---|
| Random | FERA-MS | 0.656 ± 0.006 | 0.701 ± 0.004 | 0.622 ± 0.005 | 0.651 ± 0.003 |
| Random | NEIMS | 0.540 ± 0.002 | 0.609 ± 0.004 | 0.528 ± 0.002 | 0.587 ± 0.001 |
| Random | MassFormer | 0.489 ± 0.005 | 0.570 ± 0.006 | 0.477 ± 0.004 | 0.545 ± 0.004 |
| Random | FraGNNet-D3 | 0.398 ± 0.007 | 0.445 ± 0.008 | 0.380 ± 0.002 | 0.409 ± 0.003 |
| Random | ICEBERG | 0.355 ± 0.002 | 0.426 ± 0.001 | 0.358 ± 0.002 | 0.420 ± 0.001 |
| Scaffold | FERA-MS | 0.622 ± 0.005 | 0.665 ± 0.003 | 0.602 ± 0.003 | 0.625 ± 0.003 |
| Scaffold | NEIMS | 0.486 ± 0.014 | 0.547 ± 0.011 | 0.475 ± 0.007 | 0.522 ± 0.003 |
| Scaffold | MassFormer | 0.429 ± 0.005 | 0.502 ± 0.002 | 0.417 ± 0.003 | 0.475 ± 0.002 |
| Scaffold | FraGNNet-D3 | 0.376 ± 0.007 | 0.435 ± 0.005 | 0.361 ± 0.004 | 0.396 ± 0.002 |
| Scaffold | ICEBERG | 0.321 ± 0.006 | 0.386 ± 0.007 | 0.323 ± 0.006 | 0.374 ± 0.008 |

- **Continuous-mass Hungarian cosine (CHUN, Table S12, quoted in text).** FERA-MS scores 0.620 / 0.571
  (random / scaffold); FraGNNet-D3 scores 0.287 / 0.256.
- **Bin width (Table 2, random, micro CBIN, raw intensity).**

  | Bin | 0.01 Da | 0.05 Da | 0.10 Da |
  |---|---|---|---|
  | Micro CBIN | 0.656 | 0.747 | 0.749 |
  | With sqrt intensity | 0.651 | 0.753 | 0.758 |

- **ACE strata (Fig. 2C, random, micro CBIN).**

  | Model | ≤20 eV | 20-40 eV | >40 eV |
  |---|---|---|---|
  | FERA-MS | 0.694 | 0.619 | 0.530 |
  | NEIMS | 0.564 | 0.521 | 0.424 |
  | MassFormer | 0.515 | 0.470 | 0.340 |
  | FraGNNet-D3 | 0.461 | 0.332 | 0.250 |
  | ICEBERG | 0.402 | 0.313 | 0.187 |

- **ACE perturbation (Fig. 2B, random, CBIN / JSS / CHUN).**

  | ACE input | CBIN | JSS | CHUN |
  |---|---|---|---|
  | True ACE | 0.656 | 0.622 | 0.620 |
  | Training-median ACE | 0.504 | 0.499 | 0.475 |
  | Shuffled ACE | 0.448 | 0.454 | 0.424 |

- **Ablations (Fig. 2D, random, each retrained, micro CBIN / JSS).**

  | Variant | CBIN | JSS |
  |---|---|---|
  | Full | 0.656 | 0.622 |
  | Global-only CE | 0.616 | 0.566 |
  | No local m/z expansion | 0.589 | 0.551 |
  | No rendered-entry gate | 0.613 | 0.578 |
  | No LightGBM reranker | 0.647 | 0.614 |
  | No allocator | 0.651 | 0.620 |

  The rendering pieces are worth about 0.04-0.07. The reranker and allocator are worth about 0.01.

**Identification (Table 3).**
- **Pools.** Locked PubChem pools of 50: the truth plus the 49 most Morgan (r = 2) Tanimoto-similar valid
  structures. Pool members have neutral exact mass within ±10 ppm of the truth. That is the same mass, not
  necessarily the same formula, though at 10 ppm it is mostly the same formula.
- **Pool filtering.** Pools are deduplicated by the first InChIKey block. They keep only neutral, single-component
  structures with at most 128 heavy atoms and allowed elements (from `test/retrieval/candidate_pool.py`).
- **Score.** CBIN-SQRT, cosine at 0.01 Da on sqrt intensities, with one query spectrum per ranking.
- **Queries.** 3,917 / 3,949 spectra from 454 / 448 molecules.

| Split | Aggregation | Metric | FERA-MS | FraGNNet-D3 | NEIMS | MassFormer |
|---|---|---|---|---|---|---|
| Random | Spectrum-micro | Top-1 (%) | 28.89 ± 1.59 | 19.39 ± 0.76 | 16.43 ± 1.09 | 14.31 ± 0.62 |
| | | Top-5 (%) | 60.34 ± 0.51 | 45.87 ± 0.53 | 37.99 ± 0.87 | 34.48 ± 0.36 |
| | | Top-10 (%) | 75.29 ± 1.12 | 63.16 ± 1.00 | 51.85 ± 0.47 | 49.66 ± 1.51 |
| | | MRR | 0.4371 ± 0.0106 | 0.3321 ± 0.0052 | 0.2808 ± 0.0099 | 0.2571 ± 0.0050 |
| Random | Molecule-macro | Top-1 (%) | 40.91 ± 1.22 | 27.92 ± 1.53 | 19.99 ± 1.02 | 15.83 ± 0.69 |
| | | Top-5 (%) | 69.56 ± 0.04 | 55.73 ± 0.80 | 45.55 ± 1.41 | 41.26 ± 0.35 |
| | | Top-10 (%) | 81.21 ± 0.65 | 70.52 ± 0.74 | 59.71 ± 0.79 | 56.99 ± 1.51 |
| | | MRR | 0.5428 ± 0.0064 | 0.4178 ± 0.0105 | 0.3292 ± 0.0106 | 0.2906 ± 0.0061 |
| Scaffold | Spectrum-micro | Top-1 (%) | 28.51 ± 0.09 | 19.96 ± 1.08 | 12.46 ± 0.87 | 11.93 ± 0.29 |
| | | Top-5 (%) | 57.99 ± 0.61 | 45.13 ± 0.19 | 32.73 ± 1.74 | 30.54 ± 1.13 |
| | | Top-10 (%) | 73.61 ± 0.46 | 60.44 ± 0.59 | 48.05 ± 1.73 | 46.60 ± 0.39 |
| | | MRR | 0.4273 ± 0.0010 | 0.3301 ± 0.0091 | 0.2408 ± 0.0108 | 0.2295 ± 0.0053 |
| Scaffold | Molecule-macro | Top-1 (%) | 39.01 ± 0.85 | 28.52 ± 1.67 | 15.84 ± 1.22 | 13.51 ± 1.30 |
| | | Top-5 (%) | 66.04 ± 0.36 | 55.24 ± 0.79 | 39.24 ± 1.14 | 35.66 ± 2.38 |
| | | Top-10 (%) | 78.24 ± 0.65 | 67.92 ± 0.69 | 54.70 ± 1.67 | 52.17 ± 1.51 |
| | | MRR | 0.5198 ± 0.0062 | 0.4174 ± 0.0142 | 0.2838 ± 0.0114 | 0.2564 ± 0.0156 |

- **Against FraGNNet-D3, per query (Fig. 5).** FERA-MS improves the truth's rank for 61.1% / 60.8% of queries, ties
  12.1% / 12.6%, and worsens 26.9% / 26.6%.
- **Against FraGNNet-D3, per molecule.** Molecule-level MRR is higher for 73.8% / 68.1% of molecules.
- **Inversion between tables.** FraGNNet-D3 ranks below NEIMS and MassFormer on spectrum cosine (Table 1) but above
  them on ranking (Table 3). The same divergence between fidelity and ranking appears in FlexMS and GLACIER.

**Inference cost.** Single-GPU efficiency and component sizes are in Tables S25-S26, which were not obtained. The
pipeline has three sequential stages (GNN, then LightGBM on CPU, then MLP), plus offline DAG construction per
molecule.

## Limitations and caveats

- **NIST20 only, about 1.4k training molecules, one instrument class.** That is an order of magnitude less data than
  usual. Absolute numbers are not comparable to any published NIST or MassSpecGym table.
- **The baselines look weak.** They were retrained by the authors on this small set with ad-hoc ACE adaptations.
  - FraGNNet-D3 and ICEBERG fall below NEIMS on cosine, which reverses those models' own papers on NIST20.
  - ICEBERG's CE gate was patched out (`patches/iceberg_remove_experimental_ce_gate.patch`).
  - ICEBERG is dropped from the ranking table.
  - The size of the FERA-MS margin may partly reflect baseline tuning on a small dataset. My inference: binned
    models do comparatively well on 1.4k molecules, and fragment models with learned generation (ICEBERG) suffer.
- **No ICEBERG 2.0, GLACIER, SCARF/MARASON or MassSpecGym comparison.** The "beats SOTA" framing is relative to v1
  baselines only.
- **Pools are mass-matched rather than formula-matched,** and of fixed size 50. Top-1 of 28.9% over 50
  Tanimoto-nearest candidates is not comparable to MassSpecGym's 256-candidate formula bonus challenge.
- **Single-spectrum queries.** The paper never combines a molecule's multiple-CE spectra into one score. Macro
  aggregation averages reciprocal ranks, which is not evidence fusion.
- **The pipeline is heavily engineered and validation-selected at every stage,** about 6 stages with many
  switches. The core equations for the CE controllers, the allocator and the formula/rendered targets are in an
  unposted supplement.
- **Exact replay is impossible without author-held artefacts,** per the README: the random split is restored from
  an archived assignment, and the retrieval pools are not distributed.
- **"Spectrum-level competition" is only the shared softmax.** The reranker and allocator score each candidate
  independently.

## Relevance to CASMI

- **Direct design overlap with our F.** Our F is enumerated ≤3-bond-cut fragments with per-formula ion items
  (H shift -3..3, 0-2 water losses, carrier), trained by maximum likelihood on positives. FERA-MS is the same
  family. Its coverage curve (Fig. 2A) is a published measurement of what we assumed:
  - H-shift channels lift explained intensity from 47% to 92% on QTOF [M+H]+.
  - A small neutral-loss set (H2O, CO, CO2, NH3) at the depth-3 frontier adds 4.5 points more.
  - We include water only. Adding CO, CO2 and NH3 frontier channels is cheap and measurable against our own
    coverage store. Their absolute numbers come from NIST QTOF and may differ on Enveda timsTOF (extrapolation).
- **Learned mass smearing.** Local m/z expansion plus the gate is the largest single ablation (-0.067 CBIN). For us
  the analogue is how the likelihood kernel treats mass error. If F's tolerance is a fixed Gaussian, a learned
  per-candidate offset/width could matter at timsTOF mass accuracy. This is a hypothesis; their gain is on a
  0.01 Da binned metric, which rewards hitting the right bin more than likelihood does.
- **CE inside the fragment scorer, not only global.** Global-only CE costs 0.04 CBIN, and median ACE costs 0.15.
  I did not check how CE enters our F; if it is only a global embedding, this ablation is the evidence that
  per-cleavage conditioning matters. More important for us: neither FERA-MS nor our scorer
  combines multiple CE spectra per query. FERA-MS ranks on one ACE spectrum at a time, even though each molecule has
  many. That matches our "first CE only" truncation. A sum of per-CE log-likelihoods is the obvious extension, and
  this paper gives no evidence on its value.
- **No discriminative training, and the fidelity-to-ranking link is loose.** The FraGNNet-D3 inversion between
  Table 1 and Table 3 again shows that spectrum cosine is a poor proxy for ranking.
  - The paper's ranking pools (Tanimoto-nearest same-mass PubChem) resemble our serving rivals more than
    MassSpecGym's do. Still, it never trains on them.
  - Its dormant `candidate_presence_rank_loss` penalises predicted ions with no observed peak, within one spectrum.
    It is a cheap variant of the "unexplained predicted mass" penalty our positives-only likelihood lacks. It is
    switched off and reported nowhere, so there is no evidence either way.
- **What we could do better.**
  - Train F (or a head on F) against the actual same-formula rivals with a listwise loss across candidates, which
    FERA-MS does not do.
  - Fuse all CE spectra.
  - Use the OOS bucket as an explicit score term rather than a nuisance.
- **The LightGBM residual reranker on candidate ion features is the wrong locus for us.** It corrects ion
  probabilities within one structure's spectrum. A cross-structure reranker over our scorers' outputs already exists
  in the served pipeline.
- **Prediction for our setting (extrapolation).** A FERA-MS-style model trained on public data would sit at roughly
  FraGNNet-D3 plus a constant on fidelity. It would gain mainly from H-shift coverage and mass rendering, which our
  F already partly has. It would not close the near-isomer gap our F loses to (.54 at mid/far Tanimoto), because
  nothing in it targets rival separation.
