# ms-pred code audit: ICEBERG, GLACIER, MARASON, SCARF vs our F / fwd-v2 / c2 / W1 (2026-11-19)

**Source.** github.com/coleygroup/ms-pred, cloned at commit **e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6**
(2026-11-02) into `data/external/ms-pred/` (gitignored; registered in [data.md](../data.md)).

**How it was read.** The whole of `src/ms_pred/{iceberg,glacier,marason,magma,retrieval,common}` was read,
together with `scarf_pred` (briefly), `configs/{iceberg,glacier,marason}`, `data_scripts/` and
`run_scripts/{iceberg,glacier,marason}`. Nothing from the clone was run, and no checkpoint or NIST data was
downloaded.

**References.** Paths are relative to `src/ms_pred/` unless they start with `configs/`, `data_scripts/` or
`run_scripts/`. A † marks a line range that was reported by a reading agent and not reopened by me. Every
other range was re-read.

**Scope of the claims.** This note covers what the code at this commit does, which is not necessarily what
produced the papers' tables. The README calls the current ICEBERG "2.1": GPU-batched generation, about 3x
faster, a new adduct and instrument table, and a stated incompatibility with the 2.0 weights.

## 0. Bottom line

1. **F already has one plausible source of GLACIER's edge over ICEBERG; the edge itself cannot be split.**
   - That source is atom states computed in the context of the whole molecule, read per fragment, together with
     fine mass resolution. GLACIER also differs from ICEBERG in end-to-end training on its own support, 0.01 Da
     training bins, Graphormer vs GGNN and 7 fragment-mixing layers. Nothing in the code or the paper isolates
     any one of these, so this is a hypothesis.
   - F's trunk is larger (10 x 512 pair-biased, against GLACIER's 5 x 256 Graphormer). That is a size
     comparison, not evidence of strength.
   - F's fragment state adds explicit cut-site messages (kept atom, lost atom, pair state per cut bond), which
     GLACIER's fragment token lacks. GLACIER's token knows only its atoms (through masked attention), its
     formula and its broken-bond count.
   - The clearest difference from both published models is the objective and the scoring statistic:
     - They train on a symmetric, scale-free spectral distance (binned cosine) and rank by a symmetric one
       (JS-type "entropy" similarity on sqrt spectra). JS is bounded per peak and linear in predicted mass that
       lands on no peak.
     - F scores Σ_p w_p log density_p: unbounded below per peak (softened by the noise gate) and log(1/M) in the
       predicted mass M that lands on measured peaks.
     - Two competing explanations of F's far-rival leak follow. (H1) absent mass is under-charged at the
       moderate M diffuse rivals have. (H2) per-peak log sensitivity punishes a truth that misses a few peaks
       more than a rival that is mildly wrong everywhere. V3 (g fixed at .99 makes each peak's term nearly linear,
       a bounded score) fits H2 at least as well as H1.
     - Both can be tested without retraining, and Test A separates them.
2. **Their contrastive finetune is weaker evidence than our notes said.**
   - On the closest public analogue (MassSpecGym formula challenge) it moves top-1 by +1.4, inside the CIs.
   - Its decoys are random PubChem same-formula picks plus mutants.
   - The mutator rejects any product with a ring larger than 6, so a macrocyclic NP's only mutants are
     ring-opened ones, which are easy decoys.
   - The code's choices that matter are these: the ranking distance is always the symmetric entropy
     distance, the term is a saturating hinge, decoys are fresh every step, and the fit loss stays on.
3. **Several published MassSpecGym numbers carry evaluation artefacts** (section 1.8):
   - CE imputation from the true structure in the `msg_all` ICEBERG workflow;
   - ties broken in the truth's favour on PubChem lists (mechanism only; the count is unmeasured and probably
     small, since exact ties are mostly missing predictions at distance 1);
   - a train-max / test-add pooling mismatch in GLACIER;
   - GLACIER's MassSpecGym config trains on the 119,029-spectrum simulation subset, not the full 231,104.
4. **One ms-pred mechanism is already measured null here.** Their multi-CE weighting (spectra weighted by peak
   count, 4/1/0) leaves F's np-ex RR exactly unchanged, .1737 vs .1737 (n 250): every np-ex spectrum has ≥ 5
   peaks. The best unfitted alternative, weighting by n_peaks, gives .1779; that is not a lever.
5. **The released MassSpecGym checkpoints are disallowed until their provenance is checked.** The code path
   behind each is NIST-free, but no checkpoint can be tied to a run (section 1.9). One provenance check plus a
   short GPU read would settle whether GLACIER as a whole beats F on hidden-like rows (Test B). That needs the
   lead's approval.

## 1. What the code does, where it differs from the papers

### 1.1 ICEBERG Generate (`iceberg/gen_model.py`)

- **Per-atom removal probability.** For each atom, an MLP reads [root pool, root − fragment pool, the atom's
  embedding, broken-count one-hot, abs-sine formula encodings of the fragment and of root − fragment], then a
  sigmoid (216-223, 383-405 †).
- **Encoder.** GGNN with bond-order edge types only, mean pooling (`nn_utils/nn_utils.py:219-262` †). The
  msg_all config is 6 layers, hidden 512, random-walk PE k = 14.
- **The beam is global, not per depth.**
  - Existing nodes and new candidates are argsorted together and the top 2·max_nodes kept. Only new nodes above
    `threshold` expand (596-608).
  - Configs use threshold 0.0 and max_nodes 100.
  - Deduplication keeps the first occurrence (650-668 †): an existing node beats a later duplicate even when the
    duplicate's probability is higher.
- **Broken-bond count mismatch.** At inference the count is the summed bond order of the cut edges. MAGMa
  labels count it differently for ring atoms (`magma/fragmentation.py:502-580` †). The count is a generator
  input and the H-shift bound, so the two disagree on ring removals.

### 1.2 ICEBERG Score (`iceberg/inten_model.py`)

- **Fragment vector.** [root pool, root − fragment pool, pool of a GGNN run on the cut-out fragment subgraph,
  broken one-hot] plus formula encodings, then an MLP (583-607 †).
  - The fragment GNN sees the subgraph alone. Its context is only the root's pooled vector.
  - This is why ICEBERG needs set attention for any inter-fragment dependence.
- **Set attention.** `frag_set_layers` 3 of `nn.TransformerEncoderLayer` (8 heads) over the ≤ 100 fragments
  (610-616).
- **Output.** 13 H shifts × 2 m/z groups, CRF (+ ion mass) and CMF (− e).
- **H-shift bound at inference.** Addition ≤ broken bond order. Removal ≤ min(broken, fragment H)
  (`common/misc_utils.py:388-398`; mask at 622-638).
  - Score's MassSpecGym config trains on predicted trees (`preds_train_100`), so this bound holds in training too.
  - The MAGMa labels that supervise Generate use a different cap: removal ≤ min(fragment H, 6, depth),
    addition ≤ min(H outside, 6, depth) (`magma/fragmentation.py:236-241`).
  - Our critique §2.3 ("bounded by H availability, not broken bonds") is true of GLACIER and of the MAGMa
    labels, not of ICEBERG Score.
- **Bin pooling.**
  - Masses are bucketized into `linspace(0, 1500, 15000)` (0.1 Da).
  - Within a bin, logits are scatter-softmax-pooled over every (fragment, group, shift) entry and the pooled
    value is sigmoided (660-707).
  - Intensities are independent per bin, not normalised across bins. The loss is scale-free cosine, so only
    the shape counts.
- **MassSpecGym training resolution.** Score trains at 0.1 Da, but MassSpecGym retrieval re-bins at 0.01 Da
  (`run_scripts/iceberg/msg_simulation/04_run_retrieval_msg_simulation.py:31` †). Sub-bin intensity splits are
  never trained.

### 1.3 GLACIER (`glacier/joint_model.py` = jm, `glacier/dataset.py` = ds)

**Backbone.**
- Graphormer, 5 layers × 256, 8 heads, FFN 1024, post-LN.
- Spatial bias from shortest-path distance; multi-hop edge encoding (max distance 10); degree centrality.
- Atom features as in paper Tables 9-10, plus a **random-walk PE k = 14** the paper omits (`train_joint.py:65`,
  ds:420-422 †).
- **Conditions enter only as features concatenated onto every atom:** adduct one-hot (14) + multi-hot (9), CE
  sinusoid (64, base 10,000, on raw eV), instrument one-hot (4). There is no condition in the attention bias,
  contrary to the paper. A NaN CE maps to a frozen zero vector (jm:151-152, 282-284).

**Breakpoint detector.**
- 200 learned slots through 4 decoder layers (`nn_utils.py:715-758` †). The affinity is a raw dot product with
  atom states.
- Cardinality head over k ∈ {0..3}. k = 3 comes from `max_tree_depth`; `max-broken-bonds 6` is the H-shift
  range, not k.
- LinSAT τ = 15 with 1 iteration (config `linsat-tau 15`); a hard top-k at inference.
- Fragments are the connected components after deleting the breakpoint atoms: a Floyd-Warshall closure and
  `torch.unique` over slots (jm:575-627). There is no fragment-count cap.
- The closure has no self-loops, so a lone heavy atom has an empty row and is dropped (jm:576-578): single-atom
  ions are never emitted.
- Hungarian matching of slots to MAGMa boundary patterns (jm:1212-1267 †). There is no "no-object" class, so
  unmatched slots still emit fragments, and the intensity head is trained on them.

**Intensity head.**
- The fragment token is a single `Linear` over [graph token, formula embedding, root − formula embedding,
  one-hot of the broken-bond count]. The paper says MLP.
- 4 decoder layers whose cross-attention is masked to the fragment's own atoms (`memory_mask`), and whose
  **self-attention runs across all fragments**. Then 3 encoder layers across fragments.
- **So 7 layers mix fragments, not 3** (jm:383-397). This corrects critique §2.1 and glacier.md.

**Output.**
- `Linear(256, 26)` with an independent sigmoid per entry (jm:432-436). The H mask is H availability only:
  removal ≤ min(fragment H, 6), addition ≤ min(H outside, 6) (jm:350-355, 417-428).
- Base masses: CRF = fragment + (H − e), CMF = fragment − e (`common/chem_utils.py:150-152`).
  - **For [M+H]+ the two channels coincide:** CRF shift s equals CMF shift s+1. So the "26-way" vocabulary is
    14 distinct m/z. ICEBERG has the same structure.

**Losses.**
- 1 − cosine on 0.01 Da bins (150,000 bins), max-pooled within a bin (jm:1347-1348). The precursor is kept.
- Teacher forcing: for the first 2,500 steps L = L_magma + 0.1·L_frag with no end-to-end term. After that the
  weight w = 0.9^((step − 2500)//2500) and L = w·L_magma + (1 − w)·L_e2e + 0.1·w·L_frag (jm:681-686, 800-802).
- No gradient reaches the breakpoint choice from intensity: it runs under `no_grad` with a discrete top-k
  (jm:457-460).

**Train/test pooling mismatch.** Training max-pools same-bin entries; retrieval add-pools them
(`retrieval/retrieval_benchmark.py:193` †). The degenerate CRF/CMF pair and symmetric fragments are therefore
double-counted at test.

### 1.4 Contrastive finetune (both models)

**GLACIER** (`train_contr_joint.py`, jm:689-785, ds:793-864).
- Decoys are **regenerated on every training `__getitem__`**: 10 PubChem same-formula picks (`random.choices`,
  uniform, with replacement) plus 10 `mutate()` products, then stereo stripped, deduplicated by InChIKey and 5
  sampled. Val and test decoys are cached per worker. The pool is not a fixed 20.
- d = sparse entropy distance (`contr-loss-fn: entropy`). The fit loss stays cosine.
- Ranking: `ranking_dist = |d_i − sort(d)_j|`, `top1 = sinkhorn(−ranking_dist, τ = 0.05)[0,0]`,
  `L = relu(−log(top1 + 0.4))` (jm:747; configs `sk-tau 0.05`, `contr-threshold 0.4`). The paper says τ 0.5.
- `use_hun` is a no-op, so validation also uses Sinkhorn.
- `self.step` is not checkpointed (jm:237), so the finetune restarts MAGMa teacher forcing and the fragment
  loss for 2,500 steps.
- lr 2.7e-4, batch 16.

**ICEBERG** (`iceberg/inten_model.py:751-784`, `iceberg/dag_data.py:814-927` †).
- **The ranking distance is hard-coded `self.entropy_loss`** whatever the fit loss is (754, 759). The offset is
  0.5 (784).
- 3 decoys are sampled per `__getitem__` from 10 pre-generated (val and test too). 50% are PubChem picks,
  uniform with replacement (`iceberg/predict_gen.py:156-178`), with no Tanimoto ranking.
- Unlike GLACIER, validation uses Hungarian matching (`use_hun=True`, 757-759). The contrastive term reads output
  channel 0 only (747).
- Finetuning reloads the checkpoint and overrides only `sk_tau` and `contr_weight` (`train_contr_inten.py:332-341`
  †). **Inferred:** the config's lr 0.0005 is ignored.

**`mutate()`** (`iceberg/graph_mutate.py:244-317`).
- Moves and probabilities: down + up bond .03, down bond + make ring .14, break ring + up bond .03, break ring +
  make ring .2, cut-and-paste .6. Formula-preserving.
- `ring_ok` rejects any product whose largest ring exceeds 6 (253-255), any ring allene, and any double bond in
  a 3- or 4-membered ring.
- `break_ring` (126-140) can cut a macrocycle bond, but cut-and-paste and bond-order moves keep the macrocycle
  and are rejected. So **a molecule with a 7+-membered ring (macrolides, many terpenoids) yields only
  ring-opened mutants**, through the .23-probability break-ring moves, and other draws silently drop. Its
  decoys are biased towards easy ones.
- GLACIER can drop decoys that appear in the retrieval candidate sets (`filter_decoys_by_retrieval_inchikey`,
  ds:828); the filter is off for MassSpecGym †. This hygiene is worth copying for Test C.

### 1.5 MAGMa supervision (`magma/`, `data_scripts/dag/run_magma.sh`)

- 50 peaks, **20 ppm** (iceberg2.md says 5), `max_broken_bonds 6`, `max_tree_depth 3`.
- A peak is matched if either CRF or CMF is within tolerance. All (fragment, shift) ties at the minimal ppm and
  then the minimal bond score are kept. A greedy per-depth set cover prunes the tree (`run_magma.py:41-144,
  220-309` †).
- **Fragment-hash bug** (`magma/fragmentation.py:262-333`).
  - Initial labels are the element symbol only (271-274).
  - The loop assigns `cur_hash = new_hashes` instead of `cur_hashes` (329), so labels never propagate and the
    loop stops after the second pass. The hash is one WL iteration over element labels.
  - Distinct fragments with the same multiset of (element, sorted (bond type, neighbour element)) collide, and
    the first one found wins.
  - **Inferred consequence:** collisions happen within one molecule's tree and between fragments of one formula
    (an equal multiset implies an equal formula). They corrupt *attribution*, i.e. which bond set explains an
    ion, in the labels for Generate and for GLACIER's breakpoints. They do not directly corrupt
    candidate-vs-candidate scores. Size unmeasured.

### 1.6 Data processing

**Spectra** (`common/misc_utils.py:2161-2224`; `data_scripts/forms/01_assign_subformulae.py:80-94`).
- Peaks above the precursor + 1 Da are dropped, then max-normalise and sqrt. The precursor peak is kept.
- Training targets: top 50 peaks, intensity > 0.001, per CE. CEs are never merged for training.
- Same-CE spectra are summed at 4-decimal m/z.

**Subformulae.**
- Full element-count cross product with RDBE ≥ 0.
- 20 ppm, with the ppm denominator floored at m/z 200 (`01_assign_subformulae.py:276-278` †).
- `no_subform.hdf5` keeps every raw peak; it serves as the gold target.

**CE handling.**
- Integer CE: MassSpecGym labels are floored (in the committed `msg/labels.tsv`). The embedding sees the raw
  integer eV.
- NCE → eV = NCE·m/z/500 (`misc_utils.py:2542-2566` †).

**Adducts.** `[M+H-H3N]+` is coded as −N −3H −e (`chem_utils.py:157`), about 1.008 Da too light. The true shift
is −N −2H.

**PubChem lists** (`data_scripts/pubchem/04_make_retrieval_lists.py:60-85`).
- Same formula, stereo flattened, the 49 nearest by Morgan r = 3 Tanimoto, and **the truth inserted at index
  0**.
- MassSpecGym candidate files are downloaded, not built.

### 1.7 MARASON and SCARF

**Reference retrieval** (`marason/train_inten.py:214, 316-331`).
- The library is the **train split only**.
- The distance is Jaccard on Morgan r = 3, 2048 bits. **Fingerprint-identical entries are set to 1**, which
  excludes self, other CEs of the same molecule and stereoisomers. Adduct and instrument must match; CE never
  excludes (`eng_threshold` inf).
- Up to 3 spectra of the nearest molecule are used.
- At inference **every candidate retrieves its own neighbour** (`marason/predict_smis.py:256-323` †).

**Reference reading** (`marason/inten_model.py:938-987` †).
- Reference intensities are read from **0.1 Da bins** at each reference fragment's 26 shifted masses.
- Soft matching runs over reference fragments with τ = 0.02.
- The reference DAG is embedded with the **target's** CE (679-682 †).

**Training.**
- MassSpecGym uses the binned entropy loss (`configs/marason/marason_inten_train_msg.yaml:38`); there is no
  decoy term.
- The MassSpecGym configs at this commit train on `msg_simulation` (observed CEs only).
- The paper-era run (commit fb4101c) used a `labels_withev_validinst.tsv` that is not in the repo, with imputed
  CEs. The paper calls the imputer NIST-pretrained.

**What this means for our reference channel.** MARASON never tests a library-present candidate (identical
fingerprints are always excluded). Near-isomer candidates usually retrieve the same neighbour. Both agree with
critique §3.11 ("no evidence a reference channel separates near-isomers").

**SCARF** (NIST-only, no CE input).
- Its prefix-tree formula generator gates forward and reverse heads with a network output per context and count
  (`scarf_pred/scarf_model.py:466-474` †). scarf.md calls it one α per atom; that is wrong.
- Its labels are MAGMa depth-3 subformulae.

### 1.8 Retrieval and evaluation artefacts in their numbers

- **Statistic.** Entropy similarity, 1 − (2H(mix) − H(p) − H(q))/ln 4, on sqrt spectra at 0.01 Da
  (MassSpecGym), with add-pooled predictions and max-pooled targets. The precursor is not masked by default.
- **Per-CE weighting.** Per-CE distances are weighted 4 if the measured spectrum has ≥ 5 peaks, 1 if it has 1-4,
  0 if none (`retrieval/retrieval_benchmark.py:447-452`). A missing prediction gets distance 1, the worst.
- **Ties go to the truth on PubChem lists.** `np.argsort(kind="stable")` with the truth at row 0 (461-466;
  `04_make_retrieval_lists.py:81`) puts the truth first among ties. The effect is unmeasured and probably small
  with continuous distances. Most exact ties are missing predictions (distance 1), which rarely include the
  truth.
- **InChIKey-14 targets.** The target mask is every candidate whose InChIKey-14 equals the truth's (780-783).
- **Spectrum-level queries.** Every spectrum is a query, so many-spectrum molecules count several times.
- **CE imputation leaks the truth in the `msg_all` ICEBERG workflow.**
  - The CE of each missing-CE spectrum is chosen as the argmax entropy match of ICEBERG's prediction **for the
    labelled SMILES** (`run_scripts/iceberg/msg_all/04_impute_missing_collision_energies.py:316-372`;
    `pred_name = f"pred_{spec}"`).
  - It is then written into the **test** candidate tables (`05_build_msg_all_iceberg_dataset.py:5-6, 154-163`).
  - That covers 7,394 of 17,556 full-test spectra.
  - Any ICEBERG "full MassSpecGym test" number from this workflow is therefore truth-informed. Whether Wild v2's
    36.18 (critique §1) came from it is **not verified**.
- **GLACIER's MassSpecGym config dataset is `msg`.** The committed labels hold **119,029 spectra**: the
  simulation subset, all [M+H]+, all with observed CE, Orbitrap 81,323 / QTOF 37,706. The paper says 231,104.

### 1.9 Released checkpoints (data rule)

None of the configs or run scripts behind the MassSpecGym models loads a NIST checkpoint or NIST-derived labels:
`configs/iceberg/msg_simulation/*`, `configs/iceberg/msg_all/*`, `configs/glacier/joint_*_msg.yaml`. MAGMa runs on
the dataset's own spectra; decoys come from a PubChem formula map (Zenodo 15529765). But no Dropbox file can be
tied to a run. The links appeared or changed in commits c35bf82 and ed8311f †, and `run_scripts/glacier/` only
runs nist20.

| Checkpoint | Code path | Verdict |
|---|---|---|
| ICEBERG `msg_simulation` | NIST-free | **disallowed until provenance is checked** |
| ICEBERG `msg_all` | NIST-free, but its CE imputation leaks test truths into eval only | **disallowed until provenance is checked** |
| GLACIER MSG | labels clean | **disallowed until provenance is checked** |
| MARASON | — | none released |

The hosts have approved MassSpecGym-trained GLACIER and ICEBERG in principle (ABLATIONS 2026-11-09, discussion
ids 742991 / 745841 / 748882). What is missing is evidence that a given file is one.

## 2. Ranked: what they do that we don't, or do differently

Our counterparts:
- **F**: `src/casmi/one/forward.py`, branch `forward` f711fe2.
- **fwd-v2**: `src/casmi/forward/model.py`.
- **c2**: the SMILES writer `casmi.aligned.writer`.
- **W1**: a LightGBM ranker over fwd_ll, inverse and analog features.

Expected effects are judgement. "RR" is np-ex full-window RR@25 unless stated; F's baseline there is **.1737**
(f0 step 4737, `data/tmp/basin_20261119/fread_npex_nolib`, n 250, expected ties).

### 2.1 Symmetric, scale-free scoring statistic (highest expected value, cheapest decisive test)

**Theirs.**
- Rank by JS-type entropy similarity of sqrt spectra, which penalises predicted intensity with no measured
  peak as much as measured intensity with no prediction.
- Train on cosine, which is also symmetric and scale-free.
- Their contrastive ranking distance is entropy even when the fit is cosine. The authors chose a symmetric
  distance for ranking deliberately (inten_model 754).

**Ours.**
- F: Σ_p w_p log[(1 − g_p) Σ_i π_i N(Δm_i) + g_p/range], with π normalised over every item of the candidate.
- If a candidate keeps its shape but moves a share 1 − M of its mass onto ions nobody measured, it pays
  log(1/M) per spectrum: 0.69 nats at M = .5, less with the gate. That penalty is unbounded as M → 0, so at
  the extreme F charges absent mass *harder* than JS, which is capped at (1 − M)·log 2.
- Per peak, the log term is unbounded below, softened only by the candidate-independent noise gate g_p.
- fwd-v2 is the same family.

**Why it matters here.**
- toy-observe puts F's np-ex loss at far rivals, about 82 above the truth per query at Tanimoto < .3, which
  spectra separate easily (.0007 replicate confusion).
- Two mechanisms could produce that, and they call for different fixes.
  - **H1, under-charged absent mass at moderate M.** A diffuse rival with M around .3-.6 pays about .5-1.2 nats. The
    fix is an explicit absent-mass or detection term.
  - **H2, per-peak sensitivity.** A truth whose prediction misses a few observed peaks takes large log hits, while
    a diffuse rival that is mildly wrong everywhere does not. The fix is a bounded per-peak score (JS-like, or
    a higher noise floor).
- V3 is evidence for H2 at least as much as H1. Fixing g at .99 took fwd-v2 np RR from .219 to .306, and at
  g = .99 each peak's term is nearly linear in Σπ N, a bounded dot-product score.
- JS-type similarity is bounded per peak *and* linear in absent mass, so it addresses both. That may be why it is
  the published ranking default; nobody has isolated it.

**Evidence.**
- ICEBERG 2.0's entropy loss gave +7.4 top-1 (NIST, training-side).
- Every Coley-group model ranks by the symmetric statistic.
- V3 (ours).

**Expected effect.** Standalone RR from −.02 to +.06, P(≥ +.02) about .35; fused with log F, 0 to +.04. Caveat:
F's π was fitted for likelihood, not for this statistic. A positive read argues for changing the objective's
per-peak form or adding an absent-mass term (whichever arm wins), not for replacing the likelihood.

**Test A.** Covered in section 4.

### 2.2 GLACIER-as-is as a standalone forward scorer on hidden-like rows (settles the whole comparison)

**What it is.** Not a mechanism but the decisive comparison. Their recipe is trained on 99k Orbitrap/QTOF
[M+H]+ spectra. The question is whether it beats F on np-ex windows.

**What each outcome means.**
- If it does, F is missing something in the recipe as a whole (objective, support or training), and items
  2.1 / 2.3 / 2.4 rise in priority.
- If F wins clearly, the ms-pred line holds no large untapped lever for us. Their remaining value is the
  symmetric statistic and evaluation hygiene.

**Expected.** F ahead on np-ex (.17 vs about .08-.15 for GLACIER, very uncertain), because:
- GLACIER has no timsTOF condition; QTOF stands in;
- MassSpecGym's NP coverage is thin;
- its support comes from MAGMa labels with the hash bug.

**Test B.** Covered in section 4. It needs a provenance check and the lead's approval for GPU.

### 2.3 Ranking-aware finetune with a saturating symmetric term (CF)

**Theirs.**
- Fit loss plus relu(−log(top1 + δ)), where top1 is a Sinkhorn soft rank of the truth over 3-5 decoys, the
  ranking distance is entropy, δ is .4-.5 and τ is .05.
- Fresh decoys every step: random same-formula PubChem plus formula-preserving mutants.

**Ours.** F has no discriminative term (one.md; E3 and joint-rank-mined failed with asymmetric sampled negatives
on a shared head).

**Why it may matter.** It aims at the same far-rival leak as 2.1, but through training.

**Evidence against a large effect.**
- On the MassSpecGym formula challenge, CF gives +1.4 (inside the CIs). ICEBERG 2.0 gets +0.6 on NIST.
- Their decoys are easier than ours (random PubChem, not Tanimoto-near), and the large NIST gains (+13.5) are
  in-distribution.
- critique §3.1 ranks this first; the code evidence makes me rank it below 2.1.
- The parts worth copying are concrete:
  - a symmetric distance inside the ranking term;
  - a hinge so the gradient stops once the truth leads;
  - the fit loss kept on;
  - fresh rivals each step.

**Expected effect.** Standalone RR +0 to +.03. It is risky (shortcut learning), so it needs the swapped-spectrum
and shuffled-bag controls of critique §3.1.

**Test C.** Covered in section 4. Run it after A: if A is positive, the ranking term should use A's statistic.

### 2.4 Inter-fragment attention before emission

**Theirs.** ICEBERG has 3 set layers over ≤ 100 fragments. GLACIER has 7 fragment-mixing layers over ≤ 200.

**Ours.** F has none; π is a softmax over items whose logits come from per-fragment states.

**Why it is lower than critique §3.3 says.**
- ICEBERG's fragment GNN runs on the cut-out subgraph, and its outputs are independent sigmoids. Set attention
  is its only route to context and competition.
- F's fragment states pool atoms that already carry 10 layers of whole-molecule context, plus explicit cut
  messages. Its softmax couples items only through one scalar normalisation, which is not content-dependent
  competition.
- What attention would add is dependence on *other fragments' predicted states*, for example a parent depleted
  by its children at high CE. Unmeasured.

**Evidence.**
- Neither paper isolates it.
- fwd-v3 `frag_layers=2` (a fwd-v2 variant, not F) tied fwd-v2 on likelihood at 4.7x the step cost (ABLATIONS
  2026-10-07). Yet it added +.011 [+.003, +.019] route-free in the PoE (ABLATIONS 2026-11-09 notes), so it
  carried some ranking information the likelihood did not show.

**Expected effect.** Standalone RR 0 to +.015, low confidence. It ranks below 2.1-2.3 mainly on cost and test
order, not because the evidence is negative.

**Test D.** Covered in section 4.

### 2.5 Fragment family: atom deletion (theirs) vs ≤ 3 bond cuts (ours)

**The difference.**
- GLACIER deletes up to 3 atoms per step, and each deletion can cut up to 4 bonds.
- ICEBERG chains 3 deletions.
- Both reach ring excisions in fused polycycles that need more than 3 bond cuts, which F cannot enumerate.

**What our coverage study does and does not settle.** It shows F's chance-corrected *formula* coverage equals
the subformula ceiling. It does not show *attribution*: whether the truth needs a > 3-cut fragment for an ion
that a rival explains with ≤ 3 cuts. That is the case that would rank the rival above the truth.

**Expected effect.** Small (the ≤ .01 range) except on fused-polycyclic NPs, where it is unknown.

**Test E.** Covered in section 4.

### 2.6 Measured null and minor items

- **Per-spectrum weighting by peak count (theirs: 4/1/0).** Measured here: np-ex RR is .1737 under the equal
  weighting and identically .1737 under 4/1/0. Weighting ∝ log1p(n) gives .1752, √n .1741 and n .1779. These
  arms are unfitted and have no CI (`data/tmp/ms_pred_audit_20261119/spec_weight.py`, 1 s CPU). Not a lever.
- **H-shift bound.**
  - ICEBERG ties the shift to the broken bond order. F allows ±3 for every fragment, but it sees the cut count
    in the fragment state, so it can learn the dependence.
  - Our own evidence says wider vocabularies hurt isomer separation, so do not widen to ±6.
  - Do not adopt CRF/CMF either: it is degenerate for [M+H]+ (1.3), and our carrier axis covers Na/K.
- **Stepped CE.**
  - ICEBERG elucidation sums the per-CE predictions for a stepped acquisition (`iceberg/iceberg_elucidation.py`
    †).
  - fwd-v2's kinetics rung already models a stepped spectrum as the equal mixture of per-energy item
    distributions (`casmi.forward.kinetics`).
  - F treats each CE as its own spectrum. That only matters if hidden spectra are stepped.

## 3. Where we are ahead, and what does not transfer

**Ahead (code-verified on both sides).**

- **Fragment state.** (By construction; there is no measured comparison.)
  - F has per-cut-bond messages (kept atom, lost atom, pair state) and inside and outside means of context-rich
    atoms (`one/forward.py:127-165`).
  - GLACIER's token gets cut location only implicitly, from which atoms attend (no boundary feature).
  - ICEBERG's fragment GNN has no molecule context at all.
- **Trunk.** A 10 × 512 pair-biased transformer with triangle updates (`one/trunk.py`), against a 5 × 256
  Graphormer and a 4 × 256 GGNN.
- **Support.**
  - Every ≤ 3-cut fragment, log-sum-exp per formula. Formula coverage equals the subformula ceiling.
  - Theirs is MAGMa-limited: depth 3, 50 peaks at 20 ppm, colliding hashes (1.5). GLACIER also never emits
    single-atom ions.
- **Mass model.**
  - A ppm Gaussian with a per-domain offset and width, matching at 30 ppm / 3 mDa (`one/forward.py:276-303`,
    `forward/data.py:40-41`).
  - Theirs is fixed 0.1 or 0.01 Da bins; 0.01 Da is 50 ppm at m/z 200.
- **Peaks.** 128 peaks with sqrt weights, against 50 (training) and 20 (elucidation).
- **Ion items.** A water-loss axis (0-2 H2O per fragment, `fdata.py:11-14`) that neither ms-pred model has; their
  neutral losses must be heavy-atom subgraph removals.
- **Noise.** A candidate-independent peak noise model.
- **Conditioning.** Library, domain and the unknown-library row, against an instrument one-hot of 2-4 values;
  timsTOF absent.
- **Likelihood.** A proper likelihood, so F can enter a joint score (log F + β·pmi; K1: F +.169 over the
  writer).
- **Cost.** F's T(G) is cacheable. One np-ex read is 121 GPU-s for 1.75M instances (`read_0.json`).

**Does not transfer, or is worse than ours.**
- Learned breakpoints. They buy speed, not reach, and their supervision is MAGMa's.
- The binned losses and the train-max / test-add mismatch.
- The ±6 H × CRF/CMF vocabulary.
- Random-with-replacement PubChem decoys, and macrocycle mutants that are only ring-opened.
- MARASON-style reference forwarding: it is evaluated without library-present candidates, and near-isomers share
  neighbours.
- SCARF: NIST-only.
- CE imputation by fitting the truth.

**Evaluation hygiene to copy, inverted.**
- Break ties against the truth, or use expected ties as we do.
- Never derive a query attribute (CE, adduct) from the truth.
- Weight per molecule, not per spectrum, when comparing to their numbers.

## 4. Decisive tests for the top items (fast, cached, cheap)

### Test A: symmetric statistic from F's own prediction (2.1)

**Change.** Add one output to `casmi.one.fread read`, computed on the GPU so nothing large is stored. Per
instance:
1. per-peak matched mass b_p = Σ_i π_i r_ip, where r_ip is item i's responsibility for peak p (its Gaussian
   weight normalised over the peaks i matches), so each item's mass is split, never double-counted;
2. M = Σ_p b_p (the rest, 1 − M, is predicted-but-absent mass);
3. the entropy similarity between the observed weights a_p and (b_p, 1 − M). A JS term needs only the total of
   the unmatched mass, since each bin with no peak contributes b·log 2 (checked against
   `common/misc_utils.py:654-683`);
4. the cosine;
5. π's entropy.

**Score arms.**
- (i) the entropy similarity alone;
- (ii) the cosine alone;
- (iii) log F + λ·log(M) (the explicit absent-mass penalty: tests H1);
- (iv) log F + λ·JS;
- (v) g fixed at .99, the V3 read on F (a bounded per-peak score: tests H2).

If (iii) wins, H1 holds and the fix is an absent-mass or detection term. If (v) or (i) wins while (iii) does not,
H2 holds and the fix is the per-peak form.

λ is cross-fitted over query folds.

**Rows.**
- np-ex full windows (250 queries, 732k rows, 1.75M instances);
- K1 clean z (685, series-held-out);
- S1.

**Read.**
- RR and top-1 per arm;
- the count of far rivals (Tanimoto < .3) above the truth, against 82 per query;
- a swapped-spectrum control (same-formula query spectra exchanged). Any lift must vanish there.

**Cost.** The analytic minimum is one F pass. That is about 121 GPU-s on np-ex (measured), about 4 GPU-min for
all three sets, plus about +20% for the extra reductions. CPU < 0.1 CPU-h. Peak RSS about 5 GB (the fread
profile).

**Kill.** No arm beats log F on both np-ex and K1 z by more than +.01 RR.

### Test B: released GLACIER-MSG vs F on np-ex [M+H]+ windows (2.2)

**Step 1: provenance, CPU only.**
- Download the GLACIER MassSpecGym checkpoint into its own directory.
- List the Lightning zip and disassemble `hyper_parameters` with `pickletools.dis` (no unpickling).
- Require `dataset_name: msg`, `[M+H]+` only, no NIST path, and no init checkpoint.
- If any field is missing or ambiguous it stays disallowed; ask the authors.

**Step 2: GPU, only if step 1 passes and the lead approves.**
- Own venv; driver scripts outside the clone; paths as arguments.
- Score np-ex queries whose spectra are [M+H]+ (the count is to be read from `npex_queries`; ≤ 250).
- Each candidate is predicted at each query CE (eV, integer) with instrument QTOF.
- Score both by their entropy similarity and by our expected-tie RR over the identical rows, beside F's .1737.

**Cost.**
- About 1.8M (candidate, CE) predictions.
- Their featurisation (BFS, multi-hop paths, RWPE) costs about 10-20 ms of CPU per molecule, LRU-cached across
  CEs: about 2-4 CPU-h at 8 workers.
- GPU about 40 min at their 1.3 ms/spectrum on an A5000; to be profiled on our card before queueing.
- Halving it: queries with windows ≤ 3,216 (the 75th percentile) cut the rows by roughly 3x.

**Read.** Standalone RR against F. Then, as a diagnostic only, F + GLACIER fused cross-fitted.

### Test C: head-only ranking finetune on frozen F (2.3)

**Setup.**
- Freeze the trunk and `FragmentStates`; finetune `Emission`, `ItemMass` and `PeakNoise` only.
- Loss: F's NLL + relu(−log(p_top1 + .5)), with p_top1 a softmax over the truth and K window rivals of the
  per-spectrum score. Use Test A's statistic if A is positive.
- Rivals: same-formula store-window members from cached T(G). They are never the evaluation rows; draw them
  fresh each step.

**Controls.** Shuffled bags and swapped spectra, with one weight per molecule (critique §3.1).

**Read.** np-ex, K1 z and S1 RR against frozen F.

**Cost.** Only v (fragment states) and the head are recomputed. Their read is cheap (121 s per 1.75M
instances), so a 20k-structure × 8-rival finetune is about 15-30 GPU-min. Profile one step before queueing.

### Test D: attention over formula-pooled item states (2.4)

**Setup.**
- On frozen F, add a 2-layer acquisition-conditioned attention over per-formula pooled states (U ≤ about 3k per
  structure), giving an additive logit correction to items.
- Train on F's training spectra for a fixed short budget; read truth NLL and RR on K1 z and np-ex.

**Cost.** About 20-40 GPU-min.

**Gate.** Do this only after A and C. Prior evidence (fwd-v3) says a tie is likely.

### Test E: attribution beyond 3 cuts (2.5)

**Setup.**
- CPU over graph arrays (no RDKit in the loop).
- For np-ex truths and their top-10 F rivals, enumerate GLACIER-style fragments: delete ≤ 3 atoms, keep the
  components.
- Find the measured peaks whose formula is reachable in the truth only beyond 3 cuts, but within ≤ 3 cuts in
  the rival.

**Read.** The share of truth sqrt weight affected, and whether those queries are the ones F loses.

**Cost.** About 250 × 11 structures × a few thousand deletion sets: well under 0.5 CPU-h.

## 5. Corrections to our notes (applied in place, dated 2026-11-19)

**[critique-2026-11.md](critique-2026-11.md) §2.**
- GLACIER mixes fragments in 7 layers, not 3.
- ICEBERG Score also trains on its own predicted top-100 support.
- ICEBERG Score's H shift is bounded by the broken bond order; the MAGMa labels' by H availability and depth.
- For [M+H]+ the CRF/CMF output is 14 distinct m/z.
- GLACIER's CF decoys are regenerated every step, not a fixed pool of 20.
- GLACIER's validation uses Sinkhorn, not Hungarian (ICEBERG's uses Hungarian).
- ICEBERG's ranking distance is always entropy.
- `mutate` rejects products with rings larger than 6, so macrocycle mutants are only ring-opened.
- GLACIER trains on 119,029 MassSpecGym spectra.

**[glacier.md](glacier.md) "Code-verified details".**
- The "fragment decoder 4 layers (own-atom mask)" is the breakpoint slot decoder; the masked decoder is the
  intensity decoder.
- Pooling is max in training and add at retrieval.
- The loss has no e2e term for the first 2,500 steps.
- Decoys are not a fixed pool; validation is not Hungarian.
- Conditions are concatenated onto atoms, not added as attention biases.
- RWPE k = 14.
- The NIST caveat for the MassSpecGym config is lifted for the code. It remains open for the paper's runs and
  the released file.

**[iceberg2.md](iceberg2.md).**
- MAGMa runs at 20 ppm in code.
- The ranking distance is always entropy.
- Decoys are re-sampled each item, val included.
- PubChem decoys are uniform with replacement.

**[iceberg.md](iceberg.md)** describes v1. The current code has:
- a global (not per-depth) beam;
- no > 2-heavy-atom filter;
- a one-iteration, element-only fragment hash (bug).

**[marason.md](marason.md).**
- Exclusion is fingerprint-identical, not same-InChIKey.
- Retrieval runs per candidate.
- Reference peaks are read from 0.1 Da bins.
- The current MassSpecGym configs use observed CEs only.

**[scarf.md](scarf.md).** The forward/reverse gate is a network output, not one α per atom.
