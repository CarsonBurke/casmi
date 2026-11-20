# GLACIER: Rethinking Mass Spectrum Prediction as an Object Detection Problem

| | |
|---|---|
| Authors, venue, year | Wang, Wang, Coley (Coley group, MIT); arXiv preprint 2606.29161v2, 2026 (the HTML carries a NeurIPS paper checklist; acceptance is not stated) |
| Links | arXiv https://arxiv.org/abs/2606.29161 (v2 HTML: https://arxiv.org/html/2606.29161v2); code https://github.com/coleygroup/ms-pred |
| Full text | [full/glacier.md](full/glacier.md) |
| Task | forward prediction (MS/MS simulation), evaluated by candidate retrieval |
| Input → output | molecular graph + adduct + collision energy → set of (fragment mass with H shift, intensity) pairs, binned for loss and evaluation |

## Claim in one paragraph

GLACIER treats MS/MS prediction like DETR object detection on a molecular graph. A Graphormer encodes
the molecule. A set of learned queries then predicts up to k = 3 "breakpoint" atoms each. Fragments
are the connected components left after deleting those atoms. Each fragment gets an intensity for 13
hydrogen-shift states, all in one GPU pass with no CPU fragment enumeration. A two-stage model such as
ICEBERG instead generates fragments first and scores them second. The paper reports MassSpecGym top-1
of 69.69% / 69.95% without/with contrastive finetuning (CF) in the mass challenge. The formula challenge
gives 48.49% / 49.88%. ICEBERG 2.0 gets 63.95% and 44.35% (Table 1). On NIST'20 GLACIER gets 0.390 /
0.525 top-1 on the random split and 0.384 / 0.460 on the scaffold split. ICEBERG 2.0 gets 0.335 and
0.316 (Table 2). Inference is 7.95x faster than ICEBERG 2.0: 1.3 vs 10.8 ms per spectrum (Table 3).

## Method

**Backbone (Sec. 3.1, App. A).** Graphormer over the heavy-atom graph. Node features include atom
type, degree, formal charge, hybridization, aromaticity, H count, ring membership and size, fused
ring, chirality, an optional element-group embedding and the Gasteiger charge (Table 9). Edge features
cover bond type, conjugation, ring, fused ring and stereo (Table 10). The adduct (one-hot) and
collision energy (positional encoding) are projected into node embeddings and edge attention biases.
The model outputs node embeddings N (n_atom x D) and a graph token G. Layer counts, D and n_query are
not given in the text.

**Fragment subgraph detector (Sec. 3.2).**
- **Queries.** n_query learned query tokens T (orthogonal init) pass through a transformer decoder
  that cross-attends to [G || N], giving T_bar. The affinity is S_ij = T_bar_i . N_j over heavy atoms.
- **What a breakpoint is.** It is an atom, not a bond. For a fragment mask m, the target is
  b_gt = (A m) ⊙ (1 − m) (Eq. 2): the atoms adjacent to the fragment but outside it. Supervision comes
  from MAGMa fragments converted to boundary-atom patterns by Eq. 2. The cardinality is capped at k = 3
  ("set to k=3 in our experiments").
- **Cardinality-constrained projections.** For each query, LinSATNet gives soft top-k' projections
  C_i,k' = LinSATNet(S_i, k', tau) for k' = 0..k. Each row sums to k' and lies in [0,1]. Row 0
  (all zeros) means the whole molecule. A separate softmax head, Gamma = Softmax(MLP(T_bar)), picks the
  cardinality in 0..k (Eq. 3).
- **Matching loss (Eqs. 4-5).** DETR-style Hungarian matching assigns queries to ground-truth patterns.
  The pair cost is CE(C_i,k_gt / sum C_i,k_gt, b_gt / k_gt) + CE(Gamma_i, onehot(k_gt)). Auxiliary
  losses are added at every decoder layer, with weights decaying by 0.9 toward shallower layers.
- **Inference (Eq. 6, App. B).** k_hat = argmax Gamma_i, then a hard top-k_hat (LinSATNet with
  tau = 0) gives the breakpoints. Fragments are connected components after the breakpoint atoms are
  removed. Components are found as the transitive closure of a masked adjacency matrix on the GPU,
  then deduplicated across queries; empty patterns are dropped. Breakpoint atoms are themselves excluded
  from those fragments. Fragment generation is not differentiable ("truncates the gradient", Sec. 5).

**Intensity predictor (Sec. 3.3, App. C-D).**
- **Fragment tokens (Eq. 14).** t_k = MLP([G || psi(f_k) || psi(r_form − f_k) || OHE(n_broken_k)]).
  Here psi is an absolute-sine formula embedder, f_k is the fragment formula and r_form − f_k is the
  neutral-loss formula. The text also mentions H count and the "maximum allowable hydrogen addition and
  removal (i.e., hydrogen shift, bounded by the number of broken bonds)" as fragment statistics.
- **Attention.** A transformer decoder lets each fragment attend only to its own atoms in N (masked
  attention, "dynamic embedding"). A transformer encoder then runs across all fragments (Eqs. 7-8).
- **Ion vocabulary.** Quote: "an MLP that maps each fragment embedding to a 26 dimensional vector that
  represents 13 hydrogen shift states (losing or obtaining up to 6 hydrogen atoms) and both charge
  retention fragmentation (CRF) and charge migration fragmentation (CMF)" (Sec. 3.3). So the output is
  13 shifts (−6..+6) x 2 charge modes = 26.
- **Output head (App. D).** It is written only per H shift: y_i,delta = sigmoid(MLP(H_hat_i)_delta)
  (Eq. 15). The binned intensity is the plain sum of y over (fragment, shift) pairs whose m/z falls in
  the bin (Eq. 16). ICEBERG's softmax attention over same-bin predictions is removed, so the trained
  model can be re-binned at inference.
- **Not specified.** The text does not say how CMF changes the m/z, or whether shifts beyond the
  broken-bond bound are masked.
- **No explicit neutral-loss channel.** Losses such as water or adduct carriers have no separate
  output; a neutral loss has to be a heavy-atom subgraph removal.

**Training objective (Sec. 3.4, Eq. 10).**
- L_train = w_magma * (w_inten * L_inten_hat + w_frag * L_fragment) + (1 − w_magma) * w_inten * L_inten.
- L_inten is the spectral cosine distance between binned predicted and true spectra. Bins are 0.1 Da on
  NIST'20 and 0.01 Da on MassSpecGym.
- L_inten_hat is the same loss computed on MAGMa-labelled fragments: teacher forcing for the intensity
  head.
- w_magma = 1 for n_magma steps (2,500 in the Table 5 ablation), then decays exponentially; the
  ablation row uses 0.9. There is no peak-likelihood or mass-error model; matching is by bin.

**Contrastive finetuning (Sec. 3.4, App. E).**
- **Source.** Adapted from ICEBERG 2.0.
- **Negatives.** 50% are same-formula PubChem structures and 50% are single-step graph mutations.
  Each step uses one positive and k negatives.
- **Ranking loss.** d_i is the entropy distance between predicted and observed spectra, and
  D_ij = d_i − d_j. The soft rank is D_bar = Sinkhorn(−D, tau) with tau = 0.5; d1_bar is its top-left
  entry. L_contr = ReLU(−log(d1_bar + delta)) (Eq. 18).
- **Finetuning objective (Eq. 19).** w_magma*w_frag*L_fragment + w_inten*L_inten + w_contr*L_contr.
  The MAGMa intensity term is dropped. The validation objective also drops L_fragment (Eq. 20).
- **Hyperparameters.** They are written as (delta, d). "Harsher" means lower delta and higher d.
  d is never defined in the text. It is plausibly the number of negatives k; ICEBERG 2.0 used 3 (see
  [full/iceberg2.md](full/iceberg2.md)), but this is my inference.
- **Reported settings differ by dataset.** The NIST'20 headline numbers match delta = 0.4, d = 5
  (Tables 11-12). The MassSpecGym headline numbers (69.95 / 49.88) are closest to delta = 0.6, d = 3
  (0.699 / 0.499, Tables 13-14). The selection procedure is not stated.

## Data

- **NIST'20 (forbidden for us).** 530,640 HCD spectra, 25,541 structures (Sec. 4.1). Two splits:
  random by InChIKey and Murcko scaffold. Positive and negative adducts. Baselines are copied from
  ICEBERG 2.0 (Wang et al. [29]).
- **NIST'20 retrieval candidates.** The candidate protocol is not described in the GLACIER text. It
  inherits the ICEBERG 2.0 benchmark, which uses PubChem candidates. The speed test (Sec. 4.2.4)
  implies about 2.7M spectra for the scaffold test including decoys. The candidate count and formula
  constraint are not stated here.
- **MassSpecGym.** "official MassSpecGym data split, which contains 231,104 tandem mass spectra
  (MS/MS) spanning 31,602 unique molecules", MCES split (Sec. 4.1). The paper does not say whether
  retrieval uses the simulation-challenge subset (spectra with CE annotations) or the full retrieval
  test set.
- **MassSpecGym CE handling.** GLACIER needs collision energy as input, but how missing CEs in
  MassSpecGym are handled is not described. MARASON, by the same group, pseudo-labelled them with a
  NIST-pretrained model.
- **Which MassSpecGym subset (inference).** The NEIMS, FraGNNet and MARASON baseline rows in Table 1
  are identical to MARASON's Table 2, which quotes MassSpecGym's own reported numbers. That suggests,
  but does not prove, the simulation-challenge protocol.
- **Pretraining and leakage.** Whether the MassSpecGym model is trained from scratch or uses NIST in
  any way is not stated. Code check (2026-11-19): the MassSpecGym config uses no NIST checkpoint or labels; the
  paper's runs and the released file remain unverified ([ms-pred-code-2026-11](ms-pred-code-2026-11.md) 1.9).
- **CF negatives.** PubChem same-formula structures plus mutations. Table 15 checks leakage by
  filtering retrieval candidates out of the CF negatives (NIST'20 only).
- **Other forbidden sources.** No NPAtlas, NPASS or HMDB use is mentioned.

## Results

**MassSpecGym retrieval, Table 1.** Recall@k. Values are means with 99.9% bootstrap CIs (20,000
resamples). Mass challenge = up to 256 same-mass candidates; formula challenge = up to 256 same-formula
candidates. MolSpecFlow uses 0.1 Da bins and reports the mass challenge only.

| Model | R@1 | R@5 | R@20 |
|---|---|---|---|
| *Mass challenge* | | | |
| NEIMS (FFN) | 8.44 (7.56-9.34) | 21.43 (20.10-22.79) | 38.57 (36.99-40.23) |
| NEIMS (GNN) | 3.95 (3.37-4.62) | 11.92 (10.87-13.00) | 26.27 (24.83-27.82) |
| FraGNNet | 46.64 (44.98-48.26) | 72.56 (71.18-74.00) | 83.58 (82.34-84.75) |
| MolSpecFlow | 55.32 (52.97-56.87) | 79.98 (79.01-81.32) | 89.54 (88.32-90.76) |
| ICEBERG 2.0 | 63.95 (62.39-65.58) | 83.83 (82.56-84.99) | 92.56 (91.61-93.41) |
| GLACIER w/o CF | 69.69 (68.16-71.21) | 86.58 (85.41-87.69) | 93.34 (92.42-94.14) |
| GLACIER w/ CF | 69.95 (68.36-71.50) | 86.47 (85.30-87.56) | 93.52 (92.62-94.31) |
| *Formula challenge* | | | |
| NEIMS (FFN) | 7.62 (6.77-8.54) | 22.70 (21.32-24.12) | 44.12 (42.51-45.75) |
| NEIMS (GNN) | 3.63 (3.05-4.29) | 13.55 (12.46-14.68) | 33.77 (32.26-35.37) |
| FraGNNet | 31.93 (30.40-33.50) | 63.20 (61.64-64.76) | 82.70 (81.45-83.93) |
| MARASON | 34.03 (32.86-35.20) | 64.04 (62.77-65.19) | 85.39 (84.48-86.24) |
| ICEBERG 2.0 | 44.35 (42.75-46.02) | 73.57 (72.06-75.02) | 89.45 (88.44-90.43) |
| GLACIER w/o CF | 48.49 (46.88-50.15) | 76.56 (75.19-78.01) | 90.60 (89.62-91.57) |
| GLACIER w/ CF | 49.88 (48.25-51.49) | 78.13 (76.78-79.47) | 90.75 (89.75-91.70) |

The ICEBERG 2.0 rows here are not comparable to the data-safe ICEBERG in
[full/massspecgym-wild.md](full/massspecgym-wild.md) Table 3. That model scores 36.18% Hit@1 on the
full test with imputed CEs, which is a different subset and protocol.

**NIST'20 retrieval, all adducts, Table 2.** Top-k accuracy. Values are means ± 95% CI over 3 seeds.
Baselines come from ICEBERG 2.0.

| Split / model | Top-1 | Top-3 | Top-5 | Top-10 |
|---|---|---|---|---|
| Random: GrAFF-MS | 0.165 ± 0.003 | 0.406 ± 0.004 | 0.535 ± 0.001 | 0.708 ± 0.007 |
| Random: MassFormer | 0.212 ± 0.004 | 0.465 ± 0.005 | 0.595 ± 0.006 | 0.765 ± 0.003 |
| Random: ICEBERG 2.0 | 0.335 ± 0.000 | 0.662 ± 0.004 | 0.777 ± 0.004 | 0.889 ± 0.005 |
| Random: GLACIER w/o CF | 0.390 ± 0.007 | 0.680 ± 0.007 | 0.785 ± 0.003 | 0.892 ± 0.004 |
| Random: GLACIER w/ CF | 0.525 ± 0.008 | 0.774 ± 0.002 | 0.857 ± 0.003 | 0.925 ± 0.004 |
| Scaffold: GrAFF-MS | 0.140 ± 0.004 | 0.364 ± 0.007 | 0.506 ± 0.003 | 0.698 ± 0.001 |
| Scaffold: MassFormer | 0.179 ± 0.007 | 0.420 ± 0.003 | 0.559 ± 0.003 | 0.757 ± 0.006 |
| Scaffold: ICEBERG 2.0 | 0.316 ± 0.007 | 0.648 ± 0.005 | 0.775 ± 0.005 | 0.899 ± 0.008 |
| Scaffold: GLACIER w/o CF | 0.384 ± 0.002 | 0.692 ± 0.007 | 0.809 ± 0.007 | 0.912 ± 0.003 |
| Scaffold: GLACIER w/ CF | 0.460 ± 0.004 | 0.731 ± 0.009 | 0.826 ± 0.009 | 0.907 ± 0.007 |

On the [M+H]+ subset (Table 21), GLACIER w/ CF gets 0.533 ± 0.009 top-1 (random) and 0.452 ± 0.005
(scaffold). ICEBERG 2.0 gets 0.400 ± 0.008 and 0.335 ± 0.005; MetFrag gets 0.107 and 0.127. On all
positive adducts (Table 22), GLACIER w/ CF gets 0.520 ± 0.011 (random) and 0.451 ± 0.004 (scaffold).

**CF trades spectral similarity for ranking, Table 4.**

| Model | MSG mass top-1 | MSG formula top-1 | MSG cos | MSG JS | NIST rand top-1 | NIST scaff top-1 | NIST rand cos | NIST scaff cos |
|---|---|---|---|---|---|---|---|---|
| ICEBERG 2.0 (w/ CF) | 63.95 | 44.35 | 0.47 | 0.41 | 0.335 | 0.316 | 0.773 | 0.733 |
| GLACIER w/o CF | 69.69 | 48.49 | 0.58 | 0.50 | 0.390 | 0.384 | 0.821 | 0.785 |
| GLACIER w/ CF | 69.95 | 49.88 | 0.58 | 0.48 | 0.525 | 0.460 | 0.802 | 0.756 |

- **Harsher CF.** On NIST'20 random, harsher CF (delta 0.4, d 5) lowers cos, entropy and coverage
  relative to delta 0.6, d 3: 0.802 / 0.736 / 0.843 vs 0.824 / 0.767 / 0.868 (Table 16). It still
  raises top-1, from 0.486 to 0.525 (Table 11).
- **CF settings on MassSpecGym.** The differences are small. Mass-challenge top-1 is 0.681 / 0.698 /
  0.699 (Table 13); formula-challenge top-1 is 0.490 / 0.490 / 0.499 (Table 14).
- **Candidate filtering.** Removing retrieval candidates from CF negatives gives 0.505 top-1 vs 0.510
  without filtering (Table 15, NIST'20 random, seed 1).

**Speed, Table 3.** Measured on the NIST'20 scaffold retrieval set (2,707,082 spectra including
decoys), 2 x A5000, averaged over 3 seeds. ICEBERG 2.0 runs at 10.8 ms/spec (46.4 spec/s/GPU) and
GLACIER at 1.3 ms/spec (368.7 spec/s/GPU), a 7.95x speedup.

**Ablations.** All values are test loss; the Table 5 run is NIST'20 random, seed 1.

| Table | Variant | Test loss |
|---|---|---|
| 5: MAGMa weight schedule | w_magma always 0 | not converged |
| 5 | Decays from 1 (lambda 0.9) | 0.177 |
| 5 | Always 1 | 0.243 |
| 6: fragment prediction | End-to-end spectral loss only | not converged |
| 6 | GraphDETR atom masks | 0.477 |
| 6 | Breakpoints | 0.418 |
| 7: encoder (text says "Table 8") | GNN | 0.433 |
| 7 | NeuralWalker | 0.423 |
| 7 | Graphormer | 0.418 |
| 8: fragment token initialization | Graph token only | 0.411 |
| 8 | Graph token + descriptor | 0.418 |
| 8 | Descriptor only | 0.421 |

The fragment-token result means the descriptors are not needed.

**Bin width, Table 17.** MassSpecGym top-1. The best results use 0.01 Da test bins:

| Train bin | Mass, test 0.1 | Mass, test 0.01 | Formula, test 0.1 | Formula, test 0.01 |
|---|---|---|---|---|
| 0.1 Da | 0.664 | 0.685 | 0.479 | 0.490 |
| 0.01 Da | 0.652 | 0.697 | 0.471 | 0.485 |

**Spectral similarity (Tables 18-20).** NIST'20, [M+H]+, random split: GLACIER w/o CF scores cos 0.838,
entropy 0.781 and peak coverage 0.887. ICEBERG 2.0 scores 0.794 / 0.763 / 0.856. MassSpecGym cos/JS
appear in Table 4; Figure 3 is figure only and is not transcribed.

## Limitations and caveats

- **Authors' concessions (Sec. 5).** Fragment generation is not end-to-end (the gradient is truncated,
  and supervision is MAGMa-derived). GLACIER "does not handle complex rearrangements that involve
  changes in the heavy atom connectivity". Some predicted breakpoints are chemically implausible and
  rely on the intensity head to suppress them (Sec. 4.2.3).
- **Inconsistent baselines.** The abstract says NIST'20 top-1 improves "from 33.2%". Sec. 1 says "from
  33.5% to 52.5%". Table 2 shows ICEBERG 2.0 at 0.335. The text also cites "Table 8" for the encoder
  ablation, which is Table 7.
- **CF settings may be test-selected.** Settings differ between NIST'20 and MassSpecGym, no selection
  protocol is reported, and d is undefined. The CF gain on MassSpecGym is small and inside the CIs:
  mass 69.69 to 69.95, formula 48.49 to 49.88. Most of the CF gain is on the in-distribution NIST
  random split, as the authors note.
- **Thin ablations.** They are single-seed and report test loss only, with no retrieval metric. Loss
  values are not comparable across tables; Table 5 is NIST, while Tables 7-8 are MassSpecGym.
- **Undocumented MassSpecGym protocol.** The subset, missing-CE handling and pretraining are not
  documented. The ICEBERG 2.0 baseline on MassSpecGym is also on this undocumented protocol. The
  MolSpecFlow comparison uses a different bin width.
- **Underspecified CMF.** The 26-way CRF/CMF output is described in one sentence, and the App. D
  equations index only the H shift.
- **NIST dependence.** The most convincing gains (NIST'20) use forbidden data.
- **Missing hyperparameters.** Model sizes and n_query are not in the text; the code is the reference.

## Code-verified details (coleygroup/ms-pred e2fc3a9, read 2026-11-19)

Read from the public repository (`src/ms_pred/glacier/joint_model.py`, `iceberg/graph_mutate.py`,
`configs/glacier/joint_train_msg.yaml`, `joint_contr_finetune_msg.yaml`). These fill the gaps the text leaves.
Code at a later commit than the paper may differ from what produced the tables.

- **Sizes (MassSpecGym config).** hidden 256; Graphormer 5 layers (+ random-walk PE k 14, not in the paper);
  breakpoint slot decoder 4 layers; intensity decoder 4 layers (cross-attention masked to the fragment's own
  atoms, self-attention across fragments); intensity encoder 3 layers across fragments. So 7 layers mix
  fragments (corrected 2026-11-19, [ms-pred-code-2026-11](ms-pred-code-2026-11.md) 1.3). max-breakpoints 200 query slots, max-broken-bonds 6, linsat-tau 15; 150,000 bins (0.01 Da).
- **Conditioning.** `embed-collision: True`, `embed-instrument: True` with instruments [Orbitrap, QTOF];
  supported adducts [M+H]+ only. Conditions are concatenated onto every atom's input features; there is no
  condition attention bias (the paper says there is). A NaN CE maps to a frozen zero embedding. The config's
  `msg` labels are 119,029 simulation-subset spectra with observed, integer-floored CEs.
- **Fragment token.** A single Linear over [root token, formula embedding of the fragment, formula embedding of
  root − fragment, one-hot broken-bond count]. Fragments are components after deleting the breakpoint atoms;
  lone single atoms are dropped (no self-loops in the closure).
- **H-shift masking (answers "Not specified" above).** Shifts run −6..+6. Removal is capped at
  min(fragment H, 6) and addition at min(H outside the fragment, 6). The broken-bond count is only a feature;
  it does not bound the shift.
- **CMF mass.** The two base masses are [fragment + adduct mass] (CRF) and [fragment − electron mass] (CMF) in
  positive mode. For [M+H]+ CRF shift s equals CMF shift s+1, so there are 14 distinct m/z, not 26. Outputs are
  independent sigmoids, max-pooled per bin in training and add-pooled at retrieval (corrected 2026-11-19).
- **Losses.** `inten-loss: cosine`; `frag-weight 0.1`. For the first 2,500 steps L = L_magma + 0.1 L_frag (no
  end-to-end term); then w = 0.9^((step-2500)//2500) and L = w L_magma + (1-w) L_e2e + 0.1 w L_frag. Validation is
  the end-to-end cosine only (corrected 2026-11-19).
- **Contrastive finetuning.** `contr-loss-fn: entropy` (the ranking distance is JS-type entropy, while the fit
  loss stays cosine); `num-decoys 5` sampled from `all-decoy-nums 20` that are regenerated on every training
  item, not a fixed pool (val decoys cached per worker; corrected 2026-11-19);
  `contr-threshold 0.4`; `sk-tau 0.05` (App. E says 0.5); lr 0.00027, batch 16. top1_prob = Sinkhorn of
  −|d_i − sorted d_j| at tau, entry [0,0]; contr = relu(−log(top1_prob + 0.4)). Validation also uses Sinkhorn
  (`use_hun` is a no-op; corrected 2026-11-19). The step counter is not checkpointed, so finetuning restarts
  MAGMa teacher forcing for 2,500 steps. So the MassSpecGym headline is closest to (delta 0.4, d 5) in code defaults,
  not the (0.6, 3) inferred above; which run produced Table 1 remains unstated.
- **Decoys (`generate_decoys`).** 50% `mutate()` and 50% PubChem same formula, deduplicated by InChIKey, stereo
  removed. `mutate()` is formula-preserving, with move probabilities down/up bond 0.03, down bond + make ring
  0.14, break ring + up bond 0.03, break ring + make ring 0.2, cut-and-paste 0.6.
- **Consequence for the reading of the gain.** ICEBERG 2.0's Score also has 3 fragment-set attention layers
  (see [iceberg2](iceberg2.md)), so cross-fragment attention does not distinguish GLACIER from ICEBERG. The
  remaining candidates are the Graphormer backbone, fragment-to-own-atom attention, the 200-slot learned
  support trained jointly with intensities, and the sparse unbinned output.

## Relevance to CASMI

What GLACIER does that forward-v2 does not:
- **Learned support.** A learned, sparse fragment set replaces our exhaustive enumeration of up to
  8192 subsets from at most 3 bond cuts. A fragment is "delete up to 3 boundary atoms" per query. That
  is a different family from our boundary-bond cuts: it drops the breakpoint atoms themselves, while
  our cuts keep both sides.
- **Fragment interactions.** Fragment-to-own-atoms attention plus fragment-to-fragment self-attention.
- **Wider ion vocabulary.** H shifts of ±6 and a CRF/CMF channel; we use ±3 H, 0-2 water losses and a
  carrier.
- **Different objective.** Binned cosine distance (0.01 Da) instead of a weighted peak-density
  likelihood, plus Sinkhorn soft-rank contrastive finetuning against same-formula PubChem isomers and
  one-step mutants.
- **Speed.** One GPU pass at 1.3 ms per spectrum on A5000s.

What their evidence predicts for our same-formula problem:
- **Contrastive finetuning.** The formula challenge is the closest public analogue to our setting. CF
  moves top-1 by only +1.4 points there (Table 1, overlapping CIs). It moves NIST random by +13.5
  points, where test scaffolds are seen in training. Our generated near-isomers resemble their
  "single-step graph mutation" negatives. Their evidence fits our own finding that ranking-aware
  training can help, but the out-of-distribution effect is small.
- **Vocabulary breadth.** GLACIER does not test whether ±6 H or CMF matters; there is no ablation. Our
  own evidence says wider vocabularies reduce truth-vs-isomer separation. So "±6 H" should not be
  adopted on their authority.
- **Learned support.** The breakpoint detector reduces fragment count, which serves speed, and
  fragments are MAGMa-supervised. Nothing shows it beats exhaustive enumeration at separating isomers.
  Their ablations compare against GraphDETR, not enumeration.
- **The likely accuracy source.** It is plausibly the shared Graphormer embedding with masked fragment
  attention plus cross-fragment attention. (Code check: ICEBERG 2.0 also has 3 cross-fragment layers, so the
  cross-fragment part cannot explain GLACIER's lead over ICEBERG; it remains what both have and F lacks.) That would give context-dependent intensities on shared
  peaks, which is where our losses concentrate (shared-peak density 38%). This is extrapolation; the
  paper does not decompose its gain.

Concrete, testable recommendation:
1. **Fragment cross-attention.** Keep enumerated support. Add a small fragment-set transformer layer,
   or our formula-pooled ion states, after pooling and before the ion head. This mirrors GLACIER
   Eq. 8. Train on the same eligible data and compare fixed-pool same-formula top-1 and MRR on the
   generated-competitor slice.
2. **Sinkhorn soft-rank auxiliary.** Try GLACIER/ICEBERG-style CF on a separate head or as a short
   finetune, with negatives drawn from our own generator's edits (attach, detach, redox, move). Measure
   the generated-only top-1 (currently 0.195) rather than likelihood, since we know likelihood does not
   select for ranking.
3. **Bin width.** Their Table 17 shows finer bins helping. Our ppm Gaussian is already finer, so no
   action is needed.
