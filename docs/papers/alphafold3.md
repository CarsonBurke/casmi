# AlphaFold 3: Accurate structure prediction of biomolecular interactions with AlphaFold 3

| | |
|---|---|
| Authors, venue, year | Abramson, Adler, Dunger, Evans, Green, Pritzel, Ronneberger, Willmore, ..., Bapst, Kohli, Jaderberg, Hassabis, Jumper (Google DeepMind; Isomorphic Labs); Nature 630, 493-500 (2024) |
| Links | Paper https://doi.org/10.1038/s41586-024-07487-w; code https://github.com/google-deepmind/alphafold3 (inference only, released after publication; weights on request). Inherited mechanisms: AlphaFold 2, Jumper et al., Nature 596 (2021), https://doi.org/10.1038/s41586-021-03819-2, Supplementary Information; AlphaFold-Multimer, Evans et al., bioRxiv https://doi.org/10.1101/2021.10.04.463034 (version of 2022-03-10) |
| Full text | Not in `full/`. Read from local copies under `data/tmp/af3_notes/` (gitignored): `af3_main/`, `af3_si/`, `af2_si/`, `afm/` (PDF + pdftotext), `af3_code/alphafold3/` (git HEAD 54a3413). |
| Task | structure prediction of biomolecular complexes (not MS; architectural reference for E2S) |
| Input → output | polymer sequences, ligand chemical graphs (CCD code or SMILES), covalent bonds, MSAs, up to 4 single-chain templates → 3D coordinates of every heavy atom (a sample from a diffusion model), per-atom / per-pair confidence distributions, a distogram |

## How to read these notes

- Citation tags. `SI` = AlphaFold 3 Supplementary Information (section, `Alg n`, `Table n`, `Eq n`). `Main` = AlphaFold 3 article and its Methods. `AF2 SI` = AlphaFold 2 Supplementary Information. `AF-M` = AlphaFold-Multimer preprint. `code:` = file under `src/alphafold3/model/` of the released repository.
- Status of a statement. Unmarked statements with a citation are what the source states. **[code]** = seen only in the released inference code. **[inferred]** = my reading or arithmetic, not stated. **[unverified]** = could not be checked from the sources I had. **[as printed]** = the source text is internally odd or contradicts another source; reproduced literally and the alternative given.
- Symbols (SI 1). i, j, k index tokens; l, m index atoms in the flat atom list; s, t index MSA sequences or templates; h attention heads. `Linear` has a bias, `LinearNoBias` has none. `LN` = LayerNorm with learnable gain and bias unless stated. `x += f(x)` is a residual update. `⊙` elementwise product, `⊗` outer product. Equations are plain text.
- Sections 1-12 are about AlphaFold only. Section 13 is the only place that discusses our problem.
- Section map: 1 claim; 2 system overview and sizes; 3 inputs and features; 4 trunk; 5 diffusion module; 6 confidence and distogram heads; 7 losses; 8 training; 9 data; 10 inference and ranking; 11 results; 12 evidence, ablations, changes from AF2, limitations, tricks, surprises, source discrepancies, gaps; 13 implications for CASMI.

## 1. Claim in one paragraph

AlphaFold 3 predicts the joint 3D structure of proteins, nucleic acids, small-molecule ligands, ions and modified residues with one network. It is "a conditional diffusion model, where unlike most other diffusion models most of the computation is happening in the conditioning" (SI 3): a deterministic trunk (template embedder, 4-block MSA module, 48-block Pairformer, recycled) produces a single and a pair representation per token, and a separate, cheaper diffusion module denoises raw Cartesian coordinates of all heavy atoms conditioned on them. Relative to AlphaFold 2 the MSA representation is removed from the main stack, the frame/torsion structure module and its violation losses are removed, and nothing in the generative module is equivariant. Confidence heads are trained on a 20-step sampling rollout with gradients stopped. Reported accuracy exceeds specialised tools on protein-ligand (PoseBusters), protein-nucleic acid, and antibody-antigen prediction (Main Fig. 1c). The paper contains almost no architectural ablations; the evidence for individual choices is mostly the AlphaFold 2 ablations plus statements of what was observed (section 12).

## 2. System overview

### 2.1 Data flow at inference (SI Alg 1, Main Fig. 1d)

```
features f  ──► InputFeatureEmbedder (3 atom blocks) ──► s_inputs [N_token, 449]
s_init = LinearNoBias(s_inputs)                               [N_token, 384]
z_init = LinearNoBias(s_inputs_i) + LinearNoBias(s_inputs_j)
         + RelativePositionEncoding + LinearNoBias(token_bonds)   [N_token, N_token, 128]
zhat = 0, shat = 0
repeat N_cycle times (recycling):
    z = z_init + LinearNoBias(LN(zhat))
    z += TemplateEmbedder(f, z)             (2 pair-only Pairformer blocks, c=64)
    z += MsaModule(f_msa, z, s_inputs)      (4 blocks, c_m=64)
    s = s_init + LinearNoBias(LN(shat))
    s, z = PairformerStack(s, z)            (48 blocks)
    shat, zhat = s, z
x_pred = SampleDiffusion(f, s_inputs, s, z)     (200 steps; 3 + 24 + 3 blocks per step)
confidences = ConfidenceHead(s_inputs, s, z, x_pred)   (4 Pairformer blocks)
distogram  = DistogramHead(z)
```

- Order inside a cycle is stated in Alg 1 and matches `code: network/evoformer.py` (prev-pair embedding, relative position, bonds, templates, MSA stack, single, Pairformer). In the code the relative-position and bond terms are re-added inside each recycle; this is the same function because they are constants of the input.
- `N_cycle = 4` in SI Alg 1. **[code]** `model.py` has `num_recycles: int = 10`, meaning 10 additional trunk passes after the first (11 total); SI Table 8 timings are stated "with 10 recycles". See 12.7.
- The structure is never fed back into the trunk. Only s and z are recycled (contrast AF2, which also recycled a distogram of predicted Cβ positions, section 4.9). The predicted coordinates are read only by the confidence head.
- The trunk is deterministic given the features and the random MSA subsample. Sample diversity comes from (a) the model seed, which changes the MSA subsample each cycle and the diffusion noise, and (b) diffusion samples for a fixed trunk output.

### 2.2 Sizes

| Quantity | Value | Source |
|---|---|---|
| single (trunk) c_s | 384 | SI Alg 1 |
| pair c_z | 128 | SI Alg 1 |
| s_inputs width | 384 + 32 + 32 + 1 = 449 **[inferred arithmetic from Alg 2 and Table 5]** | SI Alg 2 |
| MSA c_m | 64 | SI Alg 8 |
| atom single c_atom | 128 | SI Alg 5 |
| atom pair c_atompair | 16 | SI Alg 5 |
| token width inside diffusion c_token | 768 | SI Alg 20 |
| template pair width | 64 | SI Alg 16 |
| blocks: input atom encoder / template / MSA / Pairformer / diffusion (atom enc + token + atom dec) / confidence | 3 / 2 / 4 / 48 / 3 + 24 + 3 / 4 | Main Fig. 1d, SI Algs |
| heads: Pairformer single attention / diffusion token attention / atom attention / triangle attention / MSA pair-weighted averaging | 16 / 16 / 4 / 4 / 8 | SI Alg 17, 20, 5, 14, 10 |
| MSA rows constructed / used per cycle | up to 16,384 / **[code]** 1,024 after shuffle | SI 2.3; `code: network/evoformer.py` |
| templates used | up to 4 | SI 2.4 |
| crop size (tokens) | 384, then 640, then 768 | SI Table 6 |
| trunk batch / diffusion samples per trunk sample | 256 / 48 (initial), 32 (fine-tuning) | SI 5.4, Table 6 |
| diffusion steps at inference / in the training mini-rollout | 200 / 20 | SI 3.7.1, 4.1 |
| parameter count | not stated in any source I read **[unverified]** | |

Complexity (SI 3): the Pairformer and MSA module contain triangle operations, cubic in N_token. The diffusion module "is a considerably cheaper sub-network that encodes a single denoising step. Notably it scales quadratically in the number of tokens rather than cubically", because it only reads the pair representation as an attention bias and never updates it.

## 3. Inputs

### 3.1 Parsing (SI 2.1)

- mmCIF input. Alternative locations resolved by largest occupancy. MSE residues converted to MET. Waters removed. Arginine atom naming ambiguity fixed. The first bioassembly is expanded.
- At inference a dummy mmCIF with zeroed coordinates is built from the user input and goes through the same pipeline.

### 3.2 Tokenisation (SI 2.6)

- A standard amino acid or standard nucleotide is one token.
- Every heavy atom of a ligand and of a modified (non-standard) residue is its own token.
- Each token has a centre atom: Cα (protein), C1′ (nucleic acid), the atom itself (per-atom tokens). Centre atoms are used for cropping and for distances in the confidence head (section 6.5 uses "representative" atoms, which are the distogram atoms of SI 4.4).
- Consequence **[inferred]**: for a ligand, token-level and atom-level representations have the same granularity; the ligand's full pair representation lives in z with c_z = 128 and passes through all 48 Pairformer blocks.

### 3.3 Features (SI 2.8, Table 5)

Token features:

| Feature | Shape | Content |
|---|---|---|
| residue_index | [N_token] | residue number in the original chain |
| token_index | [N_token] | running token number |
| asym_id | [N_token] | unique id per chain |
| entity_id | [N_token] | unique id per distinct sequence |
| sym_id | [N_token] | index among chains of the same entity |
| restype | [N_token, 32] | one-hot: 20 amino acids + unknown, 4 RNA + unknown, 4 DNA + unknown, gap; ligands are "unknown amino acid" |
| is_protein, is_rna, is_dna, is_ligand | [N_token] each | molecule-type masks |

Reference conformer features (per atom):

| Feature | Shape | Content |
|---|---|---|
| ref_pos | [N_atom, 3] | atom positions in the reference conformer, in Å, after a random rotation and translation |
| ref_mask | [N_atom] | atom is used in the reference conformer |
| ref_element | [N_atom, 128] | one-hot atomic number |
| ref_charge | [N_atom] | formal charge |
| ref_atom_name_chars | [N_atom, 4, 64] | one-hot of the 4 characters of the unique atom name |
| ref_space_uid | [N_atom] | id of the residue / ligand the atom's reference conformer belongs to (chain id + residue index) |

MSA features:

| Feature | Shape | Content |
|---|---|---|
| msa | [N_msa, N_token, 32] | one-hot of the processed MSA, restype classes |
| has_deletion | [N_msa, N_token] | binary, deletion to the left |
| deletion_value | [N_msa, N_token] | 2/π · arctan(d/3), d = raw deletion count |
| profile | [N_token, 32] | residue-type distribution of the main MSA (before subsampling to rows) |
| deletion_mean | [N_token] | mean deletions per position in the main MSA |

Template features:

| Feature | Shape | Content |
|---|---|---|
| template_restype | [N_templ, N_token] | one-hot residue type |
| template_pseudo_beta_mask | [N_templ, N_token] | Cβ (Cα for glycine) has coordinates |
| template_backbone_frame_mask | [N_templ, N_token] | N, Cα, C all have coordinates |
| template_distogram | [N_templ, N_token, N_token, 39] | one-hot of Cβ distance, 38 bins of equal width between 3.25 Å and 50.75 Å plus one bin for larger |
| template_unit_vector | [N_templ, N_token, N_token, 3] | unit vector of the displacement of Cα of residue j in the backbone frame of residue i |

Bond feature:

| Feature | Shape | Content |
|---|---|---|
| token_bonds | [N_token, N_token] | "indicating if there is a bond between any atom in token i and token j, restricted to just polymer-ligand and ligand-ligand bonds and bonds less than 2.4 Å during training". Bonds inside standard residues and the polymer backbone are not given here; they are implied by residue type and the reference conformer **[inferred]**. Bonds inside one ligand are included: SI 2.8 describes the bond features as "the expected locations of polymer-ligand bonds, and of intra-/inter-ligand bonds". So a ligand's chemical graph (connectivity only, no bond order) enters the pair representation through this one binary channel; bond orders and stereochemistry reach the model only through the reference conformer and atom names. |

Reference conformer generation (SI 2.8): RDKit v2023_03_3, ETKDGv3. If generation fails, fall back to the CCD ideal coordinates, then the CCD representative coordinates (if not from an entry after the training cutoff); otherwise zeros. The conformer supplies the model with intra-residue / intra-ligand geometry and stereochemistry; it is not a pose.

SI 3.1.1: "The reference conformer is embedded in a permutation invariant way using the AtomAttentionEncoder". **[inferred]** What this can mean given Alg 5: atoms get no index embedding; they are identified by element, charge, atom-name characters and conformer geometry. The attention windows of 4.2 are defined on the atom list order, so invariance to atom order holds only for reorderings that keep each atom's window. The conformer is not embedded rotation-invariantly: `ref_pos` (randomly rotated and translated per example, Table 5) is embedded by a linear layer, and pair offsets are raw vectors.

### 3.4 Genetic search and MSA construction (SI 2.2, 2.3, Tables 1-2)

- Protein databases and limits: UniRef90 (jackhmmer, max 10,000 sequences), UniProt (jackhmmer, 50,000), Uniclust30 + BFD (HHBlits), Reduced BFD (jackhmmer, 5,000), MGnify (jackhmmer, 5,000). RNA: Rfam, RNACentral, Nucleotide collection (nhmmer, 10,000 each). No MSA for DNA or ligands.
- The UniProt result is kept separate and used only for cross-chain pairing by species (AF-M 7.4). The other results are stacked in listed order and deduplicated to form the main MSA.
- Training augmentation: the main MSA per sequence is subsampled from n rows to k = Uniform[1, n] rows chosen at random (SI 2.2).
- Assembled MSA: up to 16,384 rows. Row 1 is the query. Up to 8,191 rows are species-paired UniProt rows. The remainder is dense: for each chain the remaining rows are the first rows of that chain's own main MSA (unlike AF-M's block-diagonal unpaired layout, where a row holds one chain and gaps elsewhere).
- If no hits: a length-1 MSA containing only the query.
- **[code]** `network/evoformer.py`: each recycle shuffles the MSA rows and truncates to `num_msa = 1024`.

### 3.5 Templates (SI 2.4)

- Protein single chains only. No multi-chain templates, and no attempt to pick templates from the same PDB entry for different chains.
- Search: deduplicated UniRef90 MSA (first 300 sequences in training) → hmmbuild → hmmsearch (`--noali --F1 0.1 --F2 0.1 --F3 0.1 --E 100 --incE 100 --domE 100 --incdomE 100`) against all protein PDB sequences.
- Date filter: PDB training examples use templates released at least 60 days before the example. Distillation sets: max template date 2018-04-30. Inference: max template date 2021-09-30 unless stated.
- Removed: templates containing the exact query sequence with more than 95% coverage; templates shorter than 10 residues or covering less than 10% of the query.
- Sorted by e-value; at most 20 returned; the model uses at most 4. Inference takes the first 4. Training chooses k random templates out of the n available with k ~ min(Uniform[0, n], 4): "This reduces the efficacy of simply copying the template."
  - **[inferred]** With n = 20 available, k = 0 has probability 1/21 and k = 4 has probability 17/21, so when templates are plentiful the drop is mild. The date gap and the exact-sequence removal are the stronger anti-copy measures. AF2 SI 1.2.3 gives the fuller reason for the same rule: "showing the network potentially bad templates, or no templates at all, during training so the network cannot rely on just copying the template."
- Template geometry is re-indexed to query tokens through the hmmsearch alignment (Kalign fallback). The alignment is computed outside the network.

## 4. Trunk

### 4.1 Input embedder (SI Alg 2)

```
a = AtomAttentionEncoder(f, r=none, s_trunk=none, z=none; c_atom=128, c_atompair=16, c_token=384)
s_inputs_i = concat(a_i, restype_i, profile_i, deletion_mean_i)
```

Run once, outside recycling (**[code]** `model.py` computes `target_feat` once).

### 4.2 Atom attention encoder (SI 3.2, Alg 5) — used here and in the diffusion module

Sequence-local atom attention (SI 3.2): atoms are in a flat list in input order. Queries are processed in windows of 32 atoms; each window attends to the 128 atoms centred on it. Window centres are at 15.5, 47.5, 79.5, ... . The mask is beta_lm = 0 if |l − c| < N_queries/2 and |m − c| < N_keys/2 for a window centre c, else −1e10. "The restriction to a certain sequence neighbourhood is sub-optimal, but was necessary to keep the memory and compute costs within reasonable bounds" (SI 3.2). There is no spatial neighbour search: an atom reaches atoms far away in the list only through its token.

Alg 5, in order:

1. Per-atom conditioning: `c_l = LinearNoBias(concat(ref_pos, ref_charge, ref_mask, ref_element, ref_atom_name_chars))`, width c_atom = 128.
   - **[code]** `network/atom_cross_attention.py` instead sums separate biased Linears of ref_pos, ref_mask, one_hot(element, 128), arcsinh(charge), and the flattened atom-name one-hots. Equivalent up to biases except that charge passes through arcsinh.
2. Atom-pair conditioning from the reference conformer: `d_lm = ref_pos_l − ref_pos_m`; `v_lm = (ref_space_uid_l == ref_space_uid_m)`; `p_lm = LinearNoBias(d_lm) · v_lm`; `p_lm += LinearNoBias(1 / (1 + ||d_lm||^2)) · v_lm`; `p_lm += LinearNoBias(v_lm) · v_lm`. Width c_atompair = 16. Offsets are only valid inside one residue or ligand.
3. `q_l = c_l` (the atom single representation starts as a copy of the conditioning).
4. Only when noisy positions r are given (diffusion module):
   - `c_l += LinearNoBias(LN(s_trunk_tok(l)))` (trunk single broadcast to the token's atoms);
   - `p_lm += LinearNoBias(LN(z_tok(l),tok(m)))` (trunk pair broadcast to atom pairs);
   - `q_l += LinearNoBias(r_l)` (the noisy coordinates enter by one linear layer).
   - **[code]** both trunk projections are zero-initialised; a code comment says the pair broadcast should help ligands.
5. `p_lm += LinearNoBias(relu(c_l)) + LinearNoBias(relu(c_m))`.
6. `p_lm += LinearNoBias(relu(LinearNoBias(relu(LinearNoBias(relu(p_lm))))))` (3-layer MLP; **[code]** last layer zero-initialised).
7. `q = AtomTransformer(q, c, p; N_block=3, N_head=4)` (Alg 7: a DiffusionTransformer, section 5.3, with the window mask beta; so atom blocks use AdaLN on c and a pair bias from p).
8. Aggregate to tokens: `a_i = mean over atoms l of token i of relu(LinearNoBias(q_l))`, width c_token.
9. Return `a`, and skips `q_skip = q`, `c_skip = c`, `p_skip = p`.

### 4.3 Atom attention decoder (SI Alg 6) — diffusion module only

```
q_l = LinearNoBias(a_tok(l)) + q_skip_l          (token activations broadcast to atoms)
q   = AtomTransformer(q, c_skip, p_skip; N_block=3, N_head=4)
r_update_l = LinearNoBias(LN(q_l))               (3 outputs per atom; [code] zero-initialised)
```

### 4.4 Relative position encoding (SI Alg 3; r_max = 32, s_max = 2)

```
same_chain   = (asym_id_i == asym_id_j)
same_residue = (residue_index_i == residue_index_j)
same_entity  = (entity_id_i == entity_id_j)
d_residue = clip(residue_index_i − residue_index_j + r_max, 0, 2 r_max)  if same_chain  else 2 r_max + 1
d_token   = clip(token_index_i − token_index_j + r_max, 0, 2 r_max)      if same_chain and same_residue  else 2 r_max + 1
d_chain   = clip(sym_id_i − sym_id_j + s_max, 0, 2 s_max)                if [see note]  else 2 s_max + 1
p_ij = LinearNoBias(concat(one_hot(d_residue, 66), one_hot(d_token, 66), same_entity, one_hot(d_chain, 6)))
```

- Note on d_chain **[as printed]**: SI Alg 3 conditions on "not same_chain". AF-M Alg 5 and **[code]** `network/featurization.py` condition on same entity. The entity version is the one that makes sense (sym_id only orders copies of one entity) and is what runs.
- d_token distinguishes atoms inside one modified residue or ligand residue (they share a residue index). For a multi-atom ligand all atoms have the same residue_index, so d_residue is constant and d_token carries the arbitrary atom order **[inferred]**.
- sym_id is an arbitrary label that breaks the symmetry between identical chains; the resulting label ambiguity is resolved at loss time by permutation alignment (section 7.3).
- One-hot of a real value takes the nearest bin (Alg 4).
- Concatenated width 66 + 66 + 1 + 6 = 139 **[inferred arithmetic]**.

### 4.5 Template embedder (SI 3.4, Alg 16; N_block = 2, c = 64)

```
b_frame_ij = template_backbone_frame_mask_i · template_backbone_frame_mask_j     (per template t)
b_pb_ij    = template_pseudo_beta_mask_i · template_pseudo_beta_mask_j
a_tij = concat(template_distogram_tij, b_frame_tij, template_unit_vector_tij, b_pb_tij)
a_tij = a_tij · (asym_id_i == asym_id_j)             (templates are intra-chain only)
a_tij = concat(a_tij, template_restype_ti, template_restype_tj)
u_ij = 0
for each template t:
    v_ij  = LinearNoBias(LN(z_ij)) + LinearNoBias(a_tij)        (width 64)
    v    += PairformerStack(v; N_block=2)                        (pair-only blocks: triangle updates + transition, no single track)
    u_ij += LN(v_ij)
u_ij = u_ij / N_templ
u_ij = LinearNoBias(relu(u_ij))                                 (back to c_z)
return u                                                         (added to z in Alg 1)
```

- The current pair representation z (which includes the recycled zhat) is an input to every template's embedding: "This allows the network to attend to specific regions in the template based on its current belief about the structure" (SI 3.4).
- Templates are averaged, not attended over. Origin: AF-M 7.7 replaced AF2's template pointwise attention (section 4.10) by averaging and "observed no significant drop in accuracy", with a memory saving.
- **[code]** `network/template_modules.py`: transition factor 2 in these blocks; dropout as in the Pairformer (SI 5.5).
- With zero templates u = 0 (the sum is empty) **[inferred]**; the SI does not print the N_templ = 0 case.

### 4.6 MSA module (SI 3.3, Alg 8; N_block = 4, c_m = 64)

Role (SI 3.3): "fullfills a similar role to the Extra MSA Stack in AlphaFold 2". A new random subset of MSA rows is sampled in every recycling iteration.

```
m_si = concat(msa_si, has_deletion_si, deletion_value_si)        (width 34)
m    = SampleRandomWithoutReplacement(m)                          (row subset)
m_si = LinearNoBias(m_si) + LinearNoBias(s_inputs_i)              (query features added to every row)
for 4 blocks:
    z += OuterProductMean(m)                                      (MSA → pair, first)
    m += DropoutRowwise_0.15(MSAPairWeightedAveraging(m, z; c=8)) (pair → MSA)
    m += Transition(m)
    z += DropoutRowwise_0.25(TriangleMultiplicationOutgoing(z))
    z += DropoutRowwise_0.25(TriangleMultiplicationIncoming(z))
    z += DropoutRowwise_0.25(TriangleAttentionStartingNode(z))
    z += DropoutColumnwise_0.25(TriangleAttentionEndingNode(z))
    z += Transition(z)
return z                                                          (m is discarded)
```

OuterProductMean (Alg 9, c = 32): `m = LN(m)`; `a_si, b_si = LinearNoBias(m_si)` (two projections to 32); `o_ij = flatten(mean over s of a_si ⊗ b_sj)` (32 × 32 = 1024 values); `z_ij = Linear(o_ij)`.

MSAPairWeightedAveraging (Alg 10, c = 32 per head in the algorithm header, N_head = 8; Alg 8 calls it with c = 8 **[as printed; the two values are not reconciled in the SI]**):

```
m = LN(m)
v_si^h = LinearNoBias(m_si)
b_ij^h = LinearNoBias(LN(z_ij))
g_si^h = sigmoid(LinearNoBias(m_si))
w_ij^h = softmax over j of b_ij^h
o_si^h = g_si^h ⊙ sum over j of w_ij^h v_sj^h
m~_si  = LinearNoBias(concat over h of o_si^h)
```

- The attention weights are "entirely projected from the pair representation, i.e. there is no key-query based attention" (SI 3.3). Each MSA row is processed independently with the same weights.
- There is no attention across rows (AF2's column attention is gone): "we do not combine information across different rows of the MSA directly, but rather all information has to flow via the pair representation. The motivation behind this is that the pair representation should contain as much information as possible about the structure or the co-evolution, as it forms the backbone for the rest of the network" (SI 3.3).
- Rows interact only through the mean in OuterProductMean. This depends on the rows being aligned to the query's tokens: every row has one entry per query token, so a_si ⊗ b_sj is a statistic about query positions i and j **[inferred, but it is what the operation computes]**.
- The MSA track's final state is thrown away. No masked-MSA loss exists in AF3 (section 12.3).

Transition (Alg 11, n = 4): `x = LN(x)`; `a = LinearNoBias(x)` (width n·c); `b = LinearNoBias(x)` (width n·c); `x = LinearNoBias(swish(a) ⊙ b)`. This SwiGLU form is used in all transition blocks (SI 3.3, 7), replacing AF2's ReLU MLP.

### 4.7 Pairformer (SI 3.6, Alg 17; N_block = 48, c_s = 384, c_z = 128)

```
for 48 blocks:
    z += DropoutRowwise_0.25(TriangleMultiplicationOutgoing(z))
    z += DropoutRowwise_0.25(TriangleMultiplicationIncoming(z))
    z += DropoutRowwise_0.25(TriangleAttentionStartingNode(z))
    z += DropoutColumnwise_0.25(TriangleAttentionEndingNode(z))
    z += Transition(z)                                   (n = 4)
    s += AttentionPairBias(s, none, z, beta=0; N_head=16)
    s += Transition(s)                                   (n = 4)
return s, z
```

- Information flows pair → single only. Nothing in a Pairformer block writes the single representation into the pair representation. The single representation enters the pair only at initialisation (z_init from s_inputs) and through recycling of z itself. In AF2 the MSA → pair path (outer product mean) was inside every Evoformer block; in AF3 it exists only in the 4 MSA-module blocks.
- The single attention here is `AttentionPairBias` (Alg 24, section 5.3) with no conditioning signal s, so its first line is a plain LayerNorm instead of AdaLN and there is no output gate from s.
- The same block (without the single track) is used in the template embedder; with the single track it is reused in the confidence head.

### 4.8 Triangle primitives (SI Alg 12-15; identical in form to AF2 SI Alg 11-14)

Triangle multiplicative update, outgoing (Alg 12, c = 128):

```
z = LN(z)
a_ij = sigmoid(LinearNoBias(z_ij)) ⊙ LinearNoBias(z_ij)
b_ij = sigmoid(LinearNoBias(z_ij)) ⊙ LinearNoBias(z_ij)
g_ij = sigmoid(LinearNoBias(z_ij))
z~_ij = g_ij ⊙ LinearNoBias(LN(sum over k of a_ik ⊙ b_jk))
```

Incoming (Alg 13): the sum is over a_ki ⊙ b_kj.

Triangle attention, starting node (Alg 14, c = 32, N_head = 4):

```
z = LN(z)
q_ij, k_ij, v_ij = LinearNoBias(z_ij)
b_ij = LinearNoBias(z_ij)                       (one scalar per head)
g_ij = sigmoid(LinearNoBias(z_ij))
a_ijk = softmax over k of (1/sqrt(c) · q_ij · k_ik + b_jk)
o_ij  = g_ij ⊙ sum over k of a_ijk v_ik
z~_ij = LinearNoBias(concat over heads of o_ij)
```

Ending node (Alg 15): `a_ijk = softmax over k of (1/sqrt(c) · q_ij · k_kj + b_ki)`, `o_ij = g_ij ⊙ sum over k of a_ijk v_kj`.

Dropout shapes (AF2 SI 1.11.6): row-wise dropout uses one mask of shape [1, N, channels] shared across rows; column-wise uses [N, 1, channels].

Cost: each is O(N^3) in tokens. Memory handling is in section 10.4.

### 4.9 Recycling (SI Alg 1 for the wiring; AF2 SI 1.10 for the training procedure, which AF3 does not restate)

Wiring in AF3: `z = z_init + LinearNoBias(LN(zhat))`, `s = s_init + LinearNoBias(LN(shat))`, zhat = shat = 0 on the first cycle. Templates and MSA module are re-run every cycle with the updated z and a fresh MSA subsample. **[code]** the recycle projections are zero-initialised.

AF2 SI 1.10, at full detail:

- Inference (AF2 Alg 30): outputs start at zero; `for c in 1..N_cycle: outputs = Model(inputs_c, outputs)`. N_cycle = 4.
- Training (AF2 Alg 31): sample `N' ~ Uniform(1, N_cycle)`, shared across the batch. Run N' cycles. `outputs = stopgrad(outputs)` before every re-entry, so gradients flow only through the last cycle. The loss is computed only on the last cycle's outputs.
- Stated objective: the average loss over all cycle counts 1..N_cycle; sampling N' is an unbiased Monte-Carlo estimate of it. This "acts as auxiliary loss for the model, requiring to provide plausible outputs mid-way".
- Cost: a forward pass is about 4 times cheaper than a forward + backward round, so each extra forward-only cycle adds 25%; on average (N_cycle + 1)/2 cycles are run, i.e. 12.5·(N_cycle − 1)% extra = 37.5% for N_cycle = 4, against 300% for a fully unrolled 4-cycle backward pass.
- The stop-gradient biases the gradient relative to full unrolling, but "does not hamper training".
- What AF2 recycled: the pair representation, the first row of the MSA representation, and predicted Cβ coordinates (Cα for glycine). AF2 Alg 32 RecyclingEmbedder: `d_ij = Linear(one_hot(||x_i − x_j||, 15 bins of width 1.25 Å from 3 3/8 Å to 21 3/8 Å))`; `z_ij += d_ij + LN(zhat_ij)`; `m_1i += LN(mhat_1i)`.
- AF2 SI 1.13 on what recycling provides (unresolved by the authors): "it is not clear which missing features of recycling (embedding of intermediate structures, much deeper network, intermediate losses, or weight tying) explain the severe ablation".
- Whether AF3 trains with the same random-N' procedure is not stated in the AF3 SI **[unverified]**; SI 3 and Alg 1 only give the inference loop, and the training code is not released.

### 4.10 What AF2 and AF-M did in the places AF3 simplified (for comparison when borrowing)

AF2 template stack (AF2 SI 1.7.1):

- Pairwise template features linearly projected to c_t = 64, per template.
- AF2 Alg 16 TemplatePairStack, N_block = 2, per template, independent of z: TriangleAttentionStartingNode (c = 64, 4 heads, row dropout 0.25), TriangleAttentionEndingNode (column dropout 0.25), TriangleMultiplicationOutgoing, TriangleMultiplicationIncoming (c = 64, row dropout 0.25), PairTransition (n = 2); returns LN(t).
- AF2 Alg 17 TemplatePointwiseAttention (c = 64, 4 heads): for each pair ij, `q = LinearNoBias(z_ij)`; `k, v = LinearNoBias(t_s,ij)`; softmax over templates s; `Linear(concat over heads)`. The query pair chooses among templates per position.
- Template torsion-angle features are embedded by a small MLP and concatenated to the MSA representation as extra rows. AF3 has no equivalent (no torsion features, no MSA rows from templates).
- AF-M 7.7 changes: order of operations in the template stack swapped to match the Evoformer (multiplicative updates first); unit-vector features switched on; pointwise attention replaced by averaging.
- AF3 change on top of AF-M: the template embedding is conditioned on z before the triangle blocks (4.5).

AF2 extra MSA stack (AF2 SI 1.7.2, Alg 18; 4 blocks, c_e = 64), the ancestor of the AF3 MSA module:

- Per block: MSA row attention with pair bias (c = 8, row dropout 0.15); MSA global column attention (AF2 Alg 19: one query per column formed as the mean over sequences, c = 8, 8 heads); MSA transition; OuterProductMean → pair; then the pair stack (TriMulOut, TriMulIn, TriAttStart, TriAttEnd, PairTransition). Returns the pair representation only.
- AF3's module differs by: no column attention at all; row attention weights from the pair representation alone (no query-key term); OuterProductMean moved to the start of the block (AF-M 7.7 did this for the Evoformer: the MSA and pair stacks then evolve independently within a block, which lowers backprop memory and allows parallel execution at inference).

AF2 Evoformer (AF2 SI 1.6): 48 blocks, c_m = 256, c_z = 128, c_s = 384, with MSA row attention with pair bias, MSA column attention, MSA transition, OuterProductMean and the pair stack in every block. AF2 MSA handling that AF3 dropped: MSA clustering with cluster profiles (AF2 SI 1.2.7), 15% BERT-style masking with a masked-MSA loss of weight 2.0 (AF2 SI 1.2.7, 1.9.9), MSA block deletion (AF2 SI 1.2.6), ensembling over MSA samples (AF2 SI 1.11.2; N_ensemble = 1 gave GDT 87.56 against 87.65 with 3, AF2 SI 1.12.2).

## 5. Diffusion module

### 5.1 What it is (SI 3.7, Main "Network architecture and training")

- "relatively standard non-equivariant point-cloud diffusion model over all atoms" (SI 3.7). It receives noisy coordinates of every heavy atom and a noise level, and predicts the denoised coordinates.
- Conditioning enters in three ways (SI 3.7): "we initialise the activations from the single embedding, use a variant of Adaptive Layernorm [27] for the single conditioning and logit biasing for the pair conditioning."
- "standard modern transformer tricks (e.g. SwiGLU [28]) and methods used in AlphaFold 2 (gating)".
- "two-level architecture, working first on atoms, then tokens, then atoms again".
- "the transformer only uses a single linear layer to embed all atom positions and a single linear layer to project the updates at the end, there are no geometric biases involved (e.g. locality or SE(3) invariance). This is in contrast to contemporary trends of using stronger domain specific inductive biases."
- No triangle updates and no update of any pair representation inside the module. The pair conditioning is computed once per noise level by a linear layer and two transition blocks (5.2), then only read.
- Stated reasons for the generative formulation (Main): "the denoising task at small noise emphasizes understanding very local stereochemistry and the denoising task at high noise emphasizes the large-scale structure"; a generative model produces a distribution, so "local structure will be sharply defined (for example, side-chain bond geometry) even when the network is uncertain about the positions. For this reason, we are able to avoid both torsion-based parametrizations of the residues and violation losses on the structure".

### 5.2 One denoising step (SI Alg 20; sigma_data = 16 Å, c_atom = 128, c_atompair = 16, c_token = 768)

```
s, z = DiffusionConditioning(t_hat, f, s_inputs, s_trunk, z_trunk)
r_noisy = x_noisy / sqrt(t_hat^2 + sigma_data^2)                       (input scaling to unit variance)
a, q_skip, c_skip, p_skip = AtomAttentionEncoder(f, r_noisy, s_trunk, z; c_token=768)
a_i += LinearNoBias(LN(s_i))                                           (activations initialised from the single conditioning)
a   = DiffusionTransformer(a, s, z, beta=0; N_block=24, N_head=16)     (full self-attention over tokens)
a   = LN(a)
r_update = AtomAttentionDecoder(a, q_skip, c_skip, p_skip)
x_out = sigma_data^2 / (sigma_data^2 + t_hat^2) · x_noisy
        + sigma_data · t_hat / sqrt(sigma_data^2 + t_hat^2) · r_update
```

- The last two lines are EDM preconditioning (Karras et al. 2022, SI ref [29]): the network output is a correction mixed with a skip of the input; at t_hat → 0 the output is the input, at large t_hat the output is sigma_data · r_update.
- The atom encoder gets the trunk single (s_trunk) for its atom conditioning and the conditioned pair z for its atom-pair conditioning (Alg 5 lines in 4.2 step 4).
- All atoms of all molecule types are treated identically. Coordinates are in Å.

DiffusionConditioning (SI Alg 21):

```
z_ij = concat(z_trunk_ij, RelativePositionEncoding(f)_ij)
z_ij = LinearNoBias(LN(z_ij))                         (to c_z = 128)
z_ij += Transition(z_ij, n=2)       (twice)
s_i  = concat(s_trunk_i, s_inputs_i)
s_i  = LinearNoBias(LN(s_i))                          (to c_s = 384)
n    = FourierEmbedding(1/4 · log(t_hat / sigma_data), 256)
s_i += LinearNoBias(LN(n))                            (the noise level enters only here, on the single track)
s_i += Transition(s_i, n=2)         (twice)
return s, z
```

- The pair conditioning does not depend on the noise level; only s does. **[inferred]** so z after conditioning can be computed once per trunk output and reused across all steps and samples; the code structure is consistent with this.
- FourierEmbedding (SI Alg 22): `w, b ~ N(0, I_c)` drawn once before training and frozen; output `cos(2π(t·w + b))`. **[code]** `network/noise_level_embeddings.py` stores the 256 constants; they were generated with a normal weight and a uniform[0,1) bias.
- **[code]** `network/diffusion_head.py` `_conditioning`: `single_embedding = use_conditioning * embeddings['single']`, `pair_embedding = use_conditioning * embeddings['pair']`, with a config `conditioning.prob = 0.8`. Inference passes `use_conditioning=True`. **[inferred]** This looks like a training-time drop of the trunk conditioning with probability 0.2 (the diffusion module then sees only s_inputs, relative positions and reference conformers). The SI never mentions it, the training code is not released, and no classifier-free guidance is used at inference. Treat as a hint, not a fact.

### 5.3 DiffusionTransformer and its parts (SI Alg 23-26)

DiffusionTransformer (Alg 23) **[as printed]**:

```
for n in 1..N_block:
    b = AttentionPairBias(a, s, z, beta; N_head)
    a = b + ConditionedTransitionBlock(a, s)
```

As printed, both sub-layers read the same input a and the old a is not added back. **[code]** `network/diffusion_transformer.py` is a standard sequential residual block: `act += self_attention(act)`, then `act += transition_block(act)`. The code is what the released weights run.

AttentionPairBias (Alg 24), with c = c_a / N_head:

```
a = AdaLN(a, s)            if s is given   (diffusion)
a = LN(a)                  otherwise        (Pairformer single track)
q_i^h = Linear(a_i)                         (with bias)
k_i^h, v_i^h = LinearNoBias(a_i)
b_ij^h = LinearNoBias(LN(z_ij)) + beta_ij   (pair bias; beta is the atom-window mask or 0)
g_i^h = sigmoid(LinearNoBias(a_i))          (gate)
A_ij^h = softmax over j of (1/sqrt(c) · q_i^h · k_j^h + b_ij^h)
a_i = LinearNoBias(concat over h of g_i^h ⊙ sum over j of A_ij^h v_j^h)
if s is given:
    a_i = sigmoid(Linear(s_i, bias init = −2.0)) ⊙ a_i        (output gate "from adaLN-Zero")
```

ConditionedTransitionBlock (Alg 25, n = 2):

```
a = AdaLN(a, s)
b = swish(LinearNoBias(a)) ⊙ LinearNoBias(a)                  (both to width n·c)
a = sigmoid(Linear(s, bias init = −2.0)) ⊙ LinearNoBias(b)
```

AdaLN (Alg 26):

```
a = LN(a, no gain, no bias)
s = LN(s, no bias)
a = sigmoid(Linear(s)) ⊙ a + LinearNoBias(s)
```

- The gain is sigmoid-bounded in (0, 1); the shift is unbounded. This is the SI's "variant of Adaptive Layernorm".
- Gate bias −2.0 gives sigmoid ≈ 0.12 at initialisation, so every conditioned sub-layer starts mostly closed (SI cites adaLN-Zero from DiT).
- **[code]** the 24 token blocks are grouped into super-blocks of 4; the pair bias for a super-block is produced by one `Linear(LN(pair_cond))` emitting the logits for all 4 blocks' heads. The atom transformer likewise projects the pair logits for its 3 blocks in one linear. The SI prints a per-block projection (Alg 24). Functionally equivalent in expressiveness except that the LayerNorm is shared.

### 5.4 Training the diffusion module (SI 3.7.1)

- "largely follows [29] [EDM]. With some notable differences, mostly to the loss."
- Noise level per sample: `t_hat = sigma_data · exp(−1.2 + 1.5 · N(0, 1))`. (EDM's default log-normal has standard deviation 1.2 — my recollection of Karras et al., not checked here. AF3's 1.5 is wider.)
- Per trunk sample: "we run the trunk once and then create 48 versions of the input structure by randomly rotating and translating according to Algorithm 19 and adding independent noise to each structure. We then train the Diffusion Module on all of them in parallel. This is efficient since the Diffusion Module is much cheaper than the model trunk." 48 in initial training, 32 in fine-tuning (Table 6). Main Methods: mini batch of 256 trunk samples, 256 × 48 = 12,288 diffusion samples in initial training, 256 × 32 = 8,192 in fine-tuning.
- Augmentation (Alg 19 CentreRandomAugmentation): subtract the mean position; apply a uniformly random rotation; add a translation drawn from 1 Å · N(0, I_3). This replaces equivariance.
- The ground truth used here has already been chain- and atom-permuted to best match the mini-rollout prediction (7.3).
- Loss: section 7.1.

### 5.5 Sampling (SI Alg 18, 3.7.1 Eq 7)

Noise schedule (Eq 7): `c_tau = sigma_data · (s_max^(1/p) + tau · (s_min^(1/p) − s_max^(1/p)))^p`, s_max = 160, s_min = 4e-4, p = 7, tau uniformly spaced in [0, 1] with step 1/200. So noise runs from 2560 Å to 0.0064 Å **[arithmetic]**.

```
x ~ c_0 · N(0, I)
for c_tau in c_1 .. c_T:
    x = CentreRandomAugmentation(x)                        (re-centre, random rotation, small translation at every step)
    gamma = gamma_0 if c_tau > gamma_min else 0            (gamma_0 = 0.8, gamma_min = 1.0)
    t_hat = c_{tau−1} · (gamma + 1)
    xi    = lambda · sqrt(t_hat^2 − c_{tau−1}^2) · N(0, I)  (lambda = 1.003, noise scale)
    x_noisy    = x + xi
    x_denoised = DiffusionModule(x_noisy, t_hat, f, s_inputs, s_trunk, z_trunk)
    delta = (x − x_denoised) / t_hat                        [as printed]
    dt    = c_tau − t_hat
    x     = x_noisy + eta · dt · delta                      (eta = 1.5, step scale)
```

- **[code]** `network/diffusion_head.py`: `grad = (positions_noisy − positions_denoised) / t_hat`. The printed `x` in the delta line is a typo for `x_noisy` (this is the EDM Euler step).
- First-order only: there is no second-order (Heun) correction step.
- Departures from the EDM stochastic sampler **[my comparison]**: the step scale eta = 1.5 over-steps toward the denoised estimate; the random rigid re-augmentation at each step.
- Noise is injected (gamma = 0.8) at every step whose noise level exceeds 1.0 Å, i.e. for most of the schedule; the last steps are deterministic.
- **[code]** `SampleConfig(steps=200, gamma_0=0.8, gamma_min=1.0, noise_scale=1.003, step_scale=1.5)`, 5 samples per seed.
- No guidance of any kind at inference. Main: "We use multiple seeds to ensure correct chirality and avoid slight protein-ligand clashing (as opposed to a method like diffusion guidance to enforce)".
- Training mini-rollout uses the same sampler with 20 steps (6.1).

## 6. Confidence and distogram heads

### 6.1 Why a rollout, and how (Main; SI 4.1)

- AF2 trained confidence by regressing the error of the structure module's output during training. "this procedure is not applicable to diffusion training, as only a single step of the diffusion is trained instead of a full-structure generation" (Main).
- Remedy: during training, after the trunk pass, run a "short rollout of the Diffusion Module from pure noise with 20 steps ... No gradients are applied to this mini-rollout" (SI 4.1); Main: "using a larger step size than normal". The resulting full structure x_pred is used for three things:
  1. permuting the ground truth chains and symmetric ligand atoms to match (7.3);
  2. computing the confidence targets (errors of x_pred against the permuted ground truth);
  3. as an input to the confidence head.
- Cost **[inferred]**: 20 forward-only passes of the diffusion module per trunk sample, next to 48 forward + backward passes for the diffusion loss.

### 6.2 Which examples train confidence (SI 4.3)

"only applied for the PDB training set (i.e. it is not applied for any of the distillation sets), with a further filter that the resolution of the ground truth structure is between 0.1 and 4" Å. So about half of the training samples (all distillation samples) give no confidence gradient. AF2 used 0.1-3.0 Å and excluded NMR (AF2 SI 1.9.6).

### 6.3 Head architecture (SI 4.3.5, Alg 31; N_block = 4)

```
z_ij += LinearNoBias(s_inputs_i) + LinearNoBias(s_inputs_j)
d_ij  = || x_pred_rep(i) − x_pred_rep(j) ||                   (representative atom of each token)
z_ij += LinearNoBias(one_hot(d_ij, bins))                      (bins from 3 3/8 Å to 21 3/8 Å in 1.25 Å steps, as in AF2 recycling)
s, z += PairformerStack(s, z; N_block=4)
p_pae_ij      = softmax(LinearNoBias(z_ij))                    (64 bins)
p_pde_ij      = softmax(LinearNoBias(z_ij + z_ji))             (64 bins, symmetric)
p_plddt_l     = softmax(LinearNoBias_{token_atom_idx(l)}(s_i(l)))   (50 bins; separate weights per atom slot within a token)
p_resolved_l  = softmax(LinearNoBias_{token_atom_idx(l)}(s_i(l)))   (2 bins)
```

- "During training, a stop gradient is applied to the single and pair embeddings and predicted structure" (SI 4.3.5). The confidence losses therefore update only the confidence head's own 4 Pairformer blocks and projections; they cannot change the trunk or the diffusion module.
- The head sees the predicted structure only as binned distances between one atom per token. Ligand atoms are tokens, so for ligands this is the full atom distance matrix; for polymers it is one atom per residue.
- The head is a separate module on top of the trunk outputs. It does not reuse the diffusion module's activations.
- **[code]** `network/confidence_head.py`: the distance one-hot uses the default distogram feature config (39 bins, 3.25-50.75 Å) instead of the SI's 15 bins; `no_embedding_prob: float = 0.2` in the config is unused at inference **[inferred: a training-time drop of the trunk embeddings into the confidence head with probability 0.2, mirroring 5.2; not in the SI]**; `max_error_bin = 31.0`, `num_bins = 64`, `num_plddt_bins = 50`. The confidence head is run once per diffusion sample.

### 6.4 Targets and losses

All targets come from x_pred of the mini-rollout against the permuted ground truth. All four are classification over bins with cross-entropy; point estimates are expectations over bin centres.

pLDDT, per atom (SI 4.3.1, Eq 8-9):

- Target: per-atom lDDT of atom l. Eq 8 **[as printed]** reads `lddt_l = sum over m in R of 1/4 · sum over c in {0.5, 1, 2, 4} Å of (d_lm < c)` with d_lm described as a distance in the mini-rollout prediction. Standard lDDT uses |d_pred_lm − d_GT_lm| < c and divides by |R|; the printed equation omits both. I read it as standard lDDT **[inferred]**.
- R = atoms m whose ground-truth distance to l is below 15 Å if m is a protein atom, below 30 Å if m is a nucleic acid atom; only atoms in polymer chains; only one atom per token (Cα for standard amino acids, C1′ for standard nucleotides). So the lDDT of a ligand atom is measured against the surrounding polymer, never against the other atoms of its own ligand (Main Methods calls this "LDDT_to_polymer").
- Head: single representation → [N_max_atoms_per_token, 50] logits; 50 bins on [0, 1]. Loss Eq 9: cross-entropy averaged over atoms.

PAE, per token pair (SI 4.3.2, Alg 29-30, Eq 10):

- Frames. Protein residue: (N, Cα, C). Nucleotide: (C1′, C3′, C4′). Any other token (ligand atom, glycan atom, ion): frame centre b = the token's atom, a = "the closest atom to the token atom", c = the second closest (the SI does not say in which structure closeness is measured, nor whether atoms of other chains qualify beyond "if three atoms do not exist in the chain" **[unverified]**). A frame is invalid if the three atoms are within 25° of colinear or the chain has fewer than 3 atoms (e.g. an ion). PAE is not trained on invalid frames and ranking ignores them.
- Alg 29 (express x in frame (a, b, c)): `w1 = (a − b)/||a − b||`, `w2 = (c − b)/||c − b||`, `e1 = (w1 + w2)/||w1 + w2||`, `e2 = (w2 − w1)/||w2 − w1||`, `e3 = e1 × e2`, `d = x − b`, output `(d·e1, d·e2, d·e3)`.
- Alg 30: `e_ij = sqrt(|| x_pred expressed in predicted frame i (of token j's representative atom) − x_GT expressed in GT frame i ||^2 + eps)`, eps = 1e-8 Å^2.
- 64 bins from 0 to 32 Å in 0.5 Å steps; the last bin also takes larger errors. Cross-entropy averaged over token pairs (Eq 10). PAE_ij = sum over bins of bin centre × probability.
- Trained only in the final fine-tuning stage (alpha_pae = 0 before; section 8.1). This is the only place frames survive in AF3 (SI 7).

PDE, per token pair (SI 4.3.3): `e_ij = | d_pred_ij − d_GT_ij |` between representative atoms. 64 bins 0-32 Å. Head projects z_ij + z_ji. Cross-entropy; expectation. Symmetric and frame-free, so defined for every token. **[code]** `max_error_bin = 31.0`.

Experimentally resolved, per atom (SI 4.3.4): 2 bins (resolved or not in the ground truth), cross-entropy.

Distogram (SI 4.4): "identical to AlphaFold 2". AF2 SI 1.9.8: linear projection of z_ij + z_ji to 64 bins, equal width covering 2-22 Å, last bin also takes anything farther; cross-entropy averaged over pairs. AF3 representative atoms: Cβ for protein (Cα for glycine), C4 for purines, C2 for pyrimidines; ligand tokens use their single atom. Predicted from the trunk pair representation only (not from any structure), with gradients into the trunk. **[code]** `network/distogram_head.py`: breaks from 2.3125 to 21.6875 Å, 64 bins, logits = half + transpose(half), zero-initialised; contact probability = mass in bins whose upper edge is ≤ 8 Å.

### 6.5 Definitions inherited from AF2 and AF-M

AF2 pLDDT head (AF2 SI 1.9.6, Alg 29): `a = relu(Linear(relu(Linear(LN(s_i)))))` with width 128; `p = softmax(Linear(a))` over 50 bins of width 2 (bin centres 1, 3, ..., 99); target = per-residue lDDT-Cα of the final predicted structure against the ground truth, binned; cross-entropy averaged over residues; trained only on examples with resolution 0.1-3.0 Å. AF2's head read the structure module's single representation with no stop-gradient stated, and the loss weight was 0.01: "The very small confidence loss allows the construction of the pLDDT value without compromising the accuracy of the structures themselves – we had previously fine-tuned this loss after training but it is just as accurate to train from the beginning with a small loss" (AF2 SI 1.9).

AF2 pTM (AF2 SI 1.9.7):

- TM-score of a prediction is a maximum over alignments of `1/N · sum over j of f(d_j)`, `f(d) = 1 / (1 + (d/d0(N))^2)`, `d0(N) = 1.24 · cuberoot(max(N, 19) − 15) − 1.8`.
- Restricting to alignments defined by single-residue frames and taking the expectation inside (a lower bound by Jensen; the SI calls the result a "pessimistic predictor"): `pTM = max over i of 1/N · sum over j of E[f(e_ij)]`, the expectation over the predicted PAE bin distribution of pair ij.
- e_ij = || T_i^-1 x_j − T_i_true^-1 x_j_true ||; 64 bins from 0 to 31.5 Å, width 0.5 Å, final bin takes larger errors; head = linear projection of z_ij + softmax.
- Trained by fine-tuning with cross-entropy weight 0.1: "weights 0.01 and 1.0 were also tried but those weights lowered either pTM accuracy or structure prediction accuracy, respectively". Fine-tuning took about 16 hours, 3e5 samples; only non-NMR structures at 0.1-3.0 Å.
- pTM over a subset D of residues: the same formula with sums and N restricted to D (AF2 Eq 40).

AF-M ipTM (AF-M 7.9): `ipTM = max over i of 1/|D_−chain(i)| · sum over j in D_−chain(i) of E[f(e_ij)]` with d0 evaluated at |D_−chain(i)|; D_−chain(i) is all residues not in the chain of i. AF-M model confidence = 0.8 · ipTM + 0.2 · pTM (AF-M 2.8).

AF3 versions (SI 5.9.1, Eq 17): `pTM(D) = max over i in D with a valid frame of 1/|D| · sum over j in D of sum over bins b of p_b_ij · 1/(1 + (Delta_b / d0(|D|))^2)`. ipTM restricts j to tokens not in the chain of i. Chain pTM takes D = one chain. Chain-pair ipTM takes D = two chains with the interface restriction.

## 7. Losses

### 7.1 Diffusion loss (SI 3.7.1, Eq 2-6)

Per noised copy, with x = DiffusionModule output and x_GT the permuted ground truth:

1. Rigidly align the ground truth onto the denoised output (Alg 28 weighted_rigid_align): weighted centroids with weights w_l; SVD of `sum over l of w_l · x_GT_l ⊗ x_l` (centred); remove a reflection if the determinant is negative; apply rotation and translation; `stop_gradient` on the aligned ground truth. The loss is then invariant to rigid motion of the output without the network being so.
2. `L_MSE = 1/3 · mean over atoms l of w_l · || x_l − x_GT-aligned_l ||^2`, with `w_l = 1 + 5·is_dna_l + 5·is_rna_l + 10·is_ligand_l`. Ligand atoms weigh 11 times a protein atom.
3. `L_bond = mean over (l, m) in B of ( ||x_l − x_m|| − ||x_GT_l − x_GT_m|| )^2`, B = the bonds between a bonded ligand and its parent chain. Introduced in fine-tuning "To ensure that the bonds for bonded ligands (including bonded glycans) have the correct length". Bonds inside ligands or polymers get no explicit loss.
4. `L_smooth_lddt` (Alg 27): for all atom pairs l ≠ m: `delta_lm = | d_pred_lm − d_GT_lm |`; `eps_lm = 1/4 · [ sigmoid(0.5 − delta_lm) + sigmoid(1 − delta_lm) + sigmoid(2 − delta_lm) + sigmoid(4 − delta_lm) ]`; inclusion mask `c_lm = (d_GT_lm < 30 Å)` if l is a nucleotide atom else `(d_GT_lm < 15 Å)`; `lddt = mean(c_lm · eps_lm) / mean(c_lm)`; loss = 1 − lddt. A differentiable local-distance score with no alignment.
5. `L_diffusion = (t_hat^2 + sigma_data^2) / (t_hat + sigma_data)^2 · (L_MSE + alpha_bond · L_bond) + L_smooth_lddt`. alpha_bond "is 0 for regular training, and 1 for both fine tuning stages" (SI 3.7.1; Table 6 lists 1 for all three fine-tuning stages).

- The weighting factor lies between 1/2 (at t_hat = sigma_data) and 1 (t_hat → 0 or ∞), so every noise level counts about equally in raw Å^2. (EDM's weight is (sigma^2 + sigma_data^2)/(sigma · sigma_data)^2, which grows without bound as sigma → 0 — my recollection of Karras et al. The AF3 SI flags the loss as its main departure from EDM.) Consequence **[inferred]**: the low-noise MSE term is numerically tiny, and local accuracy at low noise is carried by the unweighted smooth-lDDT term.
- The smooth lDDT term has no noise-level weight.
- SI 5.2 text: "In the first stage of fine tuning, smooth lddt loss was turned off". Table 6 has no row for this **[as stated; not reflected in the table, and the SI does not say whether it returns in later stages]**.
- "Masked diffusion loss" on the disordered-PDB distillation set (Table 6): in initial training the diffusion loss on non-protein chains of that set is masked; from fine-tuning stage 1 on it is not (8.1).

### 7.2 Total loss (SI 5.3, Eq 15)

```
L = alpha_confidence · ( L_plddt + L_pde + L_resolved + alpha_pae · L_pae )
  + alpha_diffusion  · L_diffusion
  + alpha_distogram  · L_distogram
```

| Weight | Value |
|---|---|
| alpha_confidence | 1e-4 |
| alpha_diffusion | 4 |
| alpha_distogram | 3e-2 |
| alpha_pae | 0, except 1 in the final fine-tuning stage |
| alpha_bond (inside L_diffusion) | 0 initial, 1 fine-tuning |

- **[inferred]** Because the confidence head's inputs are stop-gradiented, alpha_confidence scales gradients of a parameter set that receives no other gradient. Under Adam that scale largely cancels in the update, except through epsilon (1e-8) and through the global-norm clip, where a 1e-4-weighted term contributes almost nothing to the norm. The value therefore does not express a trade-off against the structure losses in AF3, unlike AF2's 0.01, which did (6.5). The SI gives no reason for 1e-4.
- In the final stage the structure and distogram losses are off (Table 6), so that stage trains the confidence head alone (plus whatever the 1e-4-weighted terms reach, which is only the head).
- No masked-MSA loss, no FAPE, no torsion loss, no violation or clash loss (SI 7): "Other than a bond loss ... no violation or clash losses are applied."
- AF2 for comparison (AF2 SI 1.9 Eq 7): `0.5 L_FAPE + 0.5 L_aux + 0.3 L_dist + 2.0 L_msa + 0.01 L_conf`, plus `0.01 L_exp_resolved + 1.0 L_viol` in fine-tuning; each example's loss multiplied by sqrt(N_res after cropping). On how the weights were set: "hand-selected and only lightly-tuned ... typically a couple of values for the coefficient of each loss was tried when the loss term was introduced and the weights rarely adjusted after that ... we have generally not observed strong sensitivity to the precise values". On the purpose of the distogram loss: it "assures that all entries in the pair representation have a clear relationship to the associated ij residue pair ... (ablations show that this is only a minor effect however)". The AF3 SI gives no account of how its weights were chosen.
- AF2 on violation losses (AF2 SI 1.9): "Using the violation losses early in training causes a small drop in final accuracy since the model overly optimizes for the avoidance of clashes, so we only use this during fine-tuning." AF-M 2.5 set its violation weight "by looking at the gradient magnitude of the different terms" (1 → 0.03, raised to 0.5 in fine-tuning).

Confidence and distogram loss definitions are in 6.4.

### 7.3 Permutation alignment of the ground truth (SI 4.2; AF-M 7.3)

Problem: chains with identical sequence, and symmetric atoms within a ligand or residue, can be labelled in several equivalent ways; a loss against one fixed labelling penalises correct predictions.

- AF3 runs the alignment against the mini-rollout prediction x_pred, once per trunk sample, and uses the resulting labelling both for the confidence targets and "to create the noised GT for diffusion training" (SI 4.2). So all 48 noised copies share one labelling.
- Chains (AF-M 7.3, Alg 3-4): pick the anchor ground-truth chain as the least ambiguous one (fewest copies; ties → longest). For each predicted chain with the same sequence as the anchor: align the ground truth onto the prediction using that chain pair; greedily assign each predicted chain to the nearest unassigned ground-truth chain of the same sequence by distance between chain centroids; keep the anchor choice with the lowest RMSD between assigned chain centroids. In training this is restricted to the cropped region.
- Ligands are included (SI 4.2); a bonded ligand is permuted together with its polymer chain (they share an entity id for this purpose).
- Atom-level symmetry inside ligands and residues: up to 1,000 symmetry-equivalent atom permutations are enumerated with RDKit; the one with minimal RMSD to the prediction is used (SI 4.2).
- AF2 handled side-chain atom-naming ambiguity inside FAPE; AF3 does it by relabelling the target.

## 8. Training

### 8.1 Stages (SI 5.2, Table 6)

| | Initial | Fine-tune 1 | Fine-tune 2 | Fine-tune 3 |
|---|---|---|---|---|
| Crop size (tokens) | 384 | 640 | 768 | 768 |
| Initialised from | random | initial | FT1 | FT2 |
| Sampling weight, disordered-PDB distillation | 0.02 | 0.01 | 0.02 | 0.02 |
| Transcription-factor distillation sets | off | off | on | on |
| Diffusion loss masked on non-protein chains of the disordered-PDB distillation set | yes | no | no | no |
| Train structure (diffusion) and distogram | yes | yes | yes | no |
| Train PAE head | no | no | no | yes |
| Diffusion samples per trunk sample | 48 | 32 | 32 | 32 |
| Training samples | ≈20M | ≈1.5M | ≈1.5M | ≈1.8M |
| Days on 256 A100s | ≈10 | ≈3 | ≈5 | ≈2 |
| Polymer-ligand bond loss weight | 0 | 1 | 1 | 1 |
| Max chains in an example | 20 | 20 | 20 | 50 |

- Text additions (SI 5.2): FT1 "smooth lddt loss was turned off" (not in the table). FT2: protein residues of the DNA-motif (transcription factor) distillation set with predicted resolved probability below 0.9 are treated as unresolved. FT3: "we trained the PAE head while removing all structure-based losses (diffusion and distogram) from training".
- **[inferred arithmetic]** At batch 256: ≈78,000 steps initial, ≈5,900 / 5,900 / 7,000 steps per fine-tuning stage. About 2,560 A100-days initial and 5,120 in total. Fine-tuning is per-sample far costlier (3 days for 1.5M samples at crop 640 against 10 days for 20M at 384), consistent with cubic cost in crop size.
- Why stage by crop size (Main, Fig. 2d, Extended Data Fig. 2): training on small crops is cheap; "fine-tuning with a larger crop size improves all metrics with an especially high uplift on protein-protein interfaces".
- Learning dynamics (Main, Fig. 2d): local structure is learned quickly, "all intrachain metrics ... reach 97% of the maximum performance within the first 20,000 training steps", while "protein-protein interface LDDT passes the 97% bar only after 60,000 steps". "During AF3 development, we observed that some model abilities topped out relatively early and started to decline (most likely due to overfitting to the limited number of training samples for this capability), while other abilities were still undertrained. We addressed this by increasing or decreasing the sampling probability for the corresponding training sets ... and by performing early stopping using a weighted average of all of the above metrics and some additional metrics to select the best model checkpoint."
- The PoseBusters model (SI 5.2): trained like the primary model "but without PDB structures released after 2021-09-30" **[as printed]**, without RNA MSAs or RNA distillation, without the resolved filter in FT. Main Methods and Fig. 1 state that the PoseBusters model used a training cutoff of 2019-09-30. The two disagree; the Main date is the one that makes the PoseBusters set (2021 onwards) held out with margin, and is the one the Main text repeats.
- AF2 for comparison (AF2 SI 1.11 Table 4, initial / fine-tune): crop 256 / 384; N_seq 128 / 512; extra sequences 1024 / 5120; learning rate 1e-3 / 5e-4; warm-up 128,000 samples / 0; violation loss weight 0 / 1; ≈10M / 1.5M samples; ≈7 / 4 days (128 TPU v3 cores). AF-M 2.6: ≈10M samples, about 2 weeks, crop 384; fine-tune 2 days with half learning rate.

### 8.2 Optimisation (SI 5.4)

- Adam, beta1 = 0.9, beta2 = 0.95, eps = 1e-8.
- Base learning rate 1.8e-3; linear warm-up from 0 over the first 1,000 steps; multiplied by 0.95 every 50,000 steps. **[inferred]** Over ≈78,000 steps that is a single decay step: the learning rate is effectively constant at 1.8e-3 then 1.71e-3. Whether fine-tuning stages restart the schedule is not stated **[unverified]**.
- Batch size 256 (trunk samples). Gradient clipping when the global norm exceeds 10.
- AF2 for comparison (AF2 SI 1.11.3): Adam beta1 0.9, beta2 0.999, eps 1e-6; batch 128; clipping per example at global norm 0.1; learning rate ×0.95 after 6.4M samples.
- No weight decay is mentioned in either SI.

### 8.3 Dropout, EMA, precision (SI 5.5, 5.6)

- Dropout only in the MSA module, the Pairformer and the template embedder, at the rates in the algorithms (0.15 row-wise on the MSA update, 0.25 row- or column-wise on triangle updates). None in the diffusion module, none on the single track.
- Inference uses an exponential moving average of the parameters, decay 0.999.
- **[code]** `model_config.py`: `bfloat16: 'all'` at inference. AF2 SI 1.11.8 trained with bfloat16 activations. AF3 training precision is not stated **[unverified]**.

### 8.4 Initialisation (AF2 SI 1.11.4; AF3 SI does not restate; the released code agrees on the zero-inits)

- Linear layers: LeCun (fan-in) truncated normal by default; He initialisation for layers followed by ReLU; Glorot uniform for query/key/value projections.
- "we zero-initialize the weights of the final weight layers in every residual layer", so each residual block is the identity at initialisation; AF2 says this improves training stability.
- Final projection layers of all heads are zero-initialised.
- Gating linears: zero weights, bias 1 (sigmoid(1) ≈ 0.73, mostly open).
- LayerNorm gains 1, biases 0.
- **[code]** `model_config.py` `final_init: 'zeros'`, used for residual outputs, the distogram logits, recycle projections, the trunk-to-atom conditioning and the coordinate output. AF3-specific: conditioned-layer output gates in the diffusion transformer start at bias −2.0 (5.3).

### 8.5 Model selection (SI 5.7, 5.8, Table 7)

- Validation set: 1,220 PDB targets released after 2021-09-30 and before 2023-01-13, at most 2,048 tokens, containing 2,333 low-homology interfaces and 2,099 low-homology chains. Low homology: no training target contains chains with more than 40% sequence identity (polymers) or more than 0.85 Tanimoto similarity (ligands) to the chains involved. Interface types are subsampled by cluster (protein-protein 600, protein-ligand 600, ligand-ligand 200, protein-DNA 100, DNA-DNA 100, DNA-ligand 50, all of the RNA types; 40 protein monomers, all nucleic acid monomers).
- Five samples per target. Scores are the mean of the top-1 and the best-of-5 prediction, where "top" is by global PDE: `gPDE = sum over ij of p_ij · PDE_ij / sum over ij of p_ij`, p_ij = distogram probability of contact (bins under 8 Å). So checkpoint selection ranks with the PDE head and the distogram, not with the ipTM formula of 10.2 (the PAE head does not exist until the last stage).
- One scalar: weighted mean over metric types, Table 7 (initial training / fine-tuning):

| Metric | Initial | Fine-tune |
|---|---|---|
| Protein-protein interface LDDT | 20 | 20 |
| DNA-protein interface LDDT | 10 | 10 |
| Protein-RNA interface LDDT | 10 | 2 |
| DNA-ligand interface LDDT | 5 | 5 |
| Ligand-protein interface LDDT | 10 | 10 |
| Ligand-RNA interface LDDT | 5 | 2 |
| Protein intra-chain LDDT | 20 | 20 |
| DNA intra-chain LDDT | 4 | 4 |
| RNA intra-chain LDDT | 16 | 16 |
| Ligand intra-chain LDDT | 20 | 20 |
| Modified residue intra-chain LDDT | 10 | 0 |
| Unresolved protein RASA | 10 | 10 |

- Nucleic acid LDDTs use a 30 Å inclusion radius, proteins 15 Å. "Unresolved protein RASA" (relative solvent accessible surface area of residues unresolved in the experiment) is the hallucination check: disordered regions should come out exposed, not packed.

## 9. Data

### 9.1 Mixture (SI 2.5, Table 3)

Procedure: sample a dataset by weight; draw an example (weighted for PDB-based sets, uniform otherwise); sample a crop.

| Dataset | Source of structure | Sampling within set | Weight |
|---|---|---|---|
| Weighted PDB | experimental | weighted (Eq 1) | 0.5 |
| Disordered protein PDB distillation | AF-Multimer v2.3 prediction of the protein, ground-truth nucleic acids and ligands inserted | weighted | 0.02 (0.01 in FT1) |
| Protein monomer distillation | AF2 predictions, MGnify, > 200 residues | uniform | 0.495 |
| Short protein monomer distillation | AF2 predictions, MGnify, 4-200 residues | uniform | 0.005 |
| RNA distillation | AF3 predictions, Rfam | uniform | 0.05 |
| Transcription factor negatives | AF3 dsDNA + random distilled monomer, placed apart | uniform | 0.011 (FT2 on) |
| Transcription factor positives | AF3 predictions, JASPAR/SELEX | uniform | 0.021 (FT2 on) |

- The printed weights sum to 1.07 without the transcription-factor sets and 1.102 with them; the SI does not say they are renormalised **[inferred: they must be]**. Normalised over the first five, experimental structures are 0.5 / 1.07 = 47% of samples and predicted structures 53%.
- The SI text says "a mixture of five structural datasets" and "four other datasets were obtained via AlphaFold distillation, three of which coming from AlphaFold 2 predictions and one from AlphaFold 3 predictions", while the table has seven rows and the list six distillation sets **[as printed]**.
- AF2 used 75% self-distillation / 25% PDB (AF2 SI 1.2.4).
- All distillation examples are full model inputs (sequence, MSA, templates) paired with a predicted structure as the label. None is an unconditional or input-dropped sample.

### 9.2 Weighted PDB sampling (SI 2.5.1, Eq 1)

- Items are single chains and chain-pair interfaces (two chains with minimum heavy-atom distance below 5 Å).
- `w ∝ beta_r / N_clust · (alpha_prot · n_prot + alpha_nuc · n_nuc + alpha_ligand · n_ligand)`, beta_chain = 0.5, beta_interface = 1, alpha_prot = 3, alpha_nuc = 3, alpha_ligand = 1; n counts chains of each type in the item; N_clust is the size of the item's cluster.
- The drawn chain or interface then biases the crop toward itself (9.5).
- Clustering (SI 2.5.3): proteins at 40% sequence identity; nucleic acids at 100%; peptides (< 10 residues) at 100%; small molecules by CCD identity (only identical molecules share a cluster); an interface cluster is the unordered pair of its chains' clusters. Modified residues are mapped to standard residues (SCOP convention) before clustering.

### 9.3 Distillation sets (SI 2.5.2)

1. Protein monomer distillation: AF2 predictions of MGnify sequences > 200 residues (the AF-Multimer set).
2. Short protein monomer distillation: same run, 4-200 residues. About 41M structures across 1 and 2. SI 7: AF-M's restrictions (pLDDT > 80, length > 200) were removed.
3. Disordered protein PDB distillation: AF-Multimer v2.3 predictions of training-set PDB proteins, aligned to the ground truth, with the ground-truth nucleic acids and small molecules inserted. Kept if ≥ 40 unresolved residues, GDT ≥ 60 to the ground truth, no clashes after insertion. About 25,000 structures. Purpose: "to ensure predictions of unstructured regions are consistent with disordered strands seen in AlphaFoldDB predictions". Main: "generative models are prone to hallucination ... we use a cross-distillation method in which we enrich the training data with structures predicted by AlphaFold-Multimer (v.2.3). In these structures, unstructured regions are typically represented by long extended loops instead of compact structures, and training on them 'teaches' AF3 to mimic this behaviour. This cross-distillation greatly reduced the hallucination behaviour of AF3" (Extended Data Fig. 1; CAID 2 set, 151 proteins, 46,093 residues).
4. RNA distillation: Rfam v14.9 clustered at 90% identity / 80% coverage, one sequence per cluster; AF3 predictions; kept if ≥ 10 residues and mean PDE ≤ 2. About 65,000 structures. This is self-distillation filtered by the model's own confidence.
5. Transcription factor positives: JASPAR profiles matched to SELEX gene ids; proteins clustered at 10% identity / 60% coverage, half of the clusters used; 10 motifs sampled per protein from the position frequency matrix; protein + DNA strand + reverse complement; 16,439 complexes over 1,165 proteins; predicted by an AF3 trained without this set; kept if protein-DNA PDE is under 5 Å **[the SI prints "a minimum ... PDE of 5 Å" and adds that 99% are under 3 Å]**. At training time the DNA is randomly extended with idealised B-DNA (N_new ~ U{0, 100 − N_orig}, split at random between the two ends), rejected if the extension introduces a clash (two heavy atoms within 1.5 Å) or a geometry violation (bond angle off by > 20°, bond length off by > 0.2 Å from the RDKit conformer).
6. Transcription factor negatives: random dsDNA (length U{60, 100} with probability 0.3, else from the PDB length distribution) predicted by AF3, plus a random protein from set 1, randomly rotated and placed so that the minimum distance is at least 25 Å + N(2, 3) Å. Teaches "these do not bind" as a geometric output.

### 9.4 Filtering of PDB training data (SI 2.5.4, 5.1)

- Targets: released before 2021-09-30; resolution ≤ 9 Å; at most 300 polymer chains in training (1,000 in evaluation); polymer chains with fewer than 4 resolved residues removed.
- Bioassemblies: hydrogens removed; chains of all-unknown residues removed; clashing chains removed (> 30% of atoms within 1.7 Å of another chain's atom; of two, remove the one with the larger clashing fraction, then fewer atoms, then larger chain id); atoms not in the CCD definition removed; leaving atoms of covalent ligands removed; protein chains with consecutive Cα more than 10 Å apart removed; above 20 chains, pick a random interface token (centre atom within 15 Å of another chain's) and keep the 20 closest chains; crystallisation aids removed for crystallographic entries (Table 9: SO4, GOL, EDO, PO4, ACT, PEG, DMS, TRS, PGE, PG4, FMT, EPE, MPD, MES, CD, IOD), in training and at inference (SI 5.1).
- Bond information is removed where a bonded ligand exists on only some symmetric copies of a homomer: "In consequence the model has to learn to infer these bonds by itself" (SI 5.1).

### 9.5 Cropping (SI 2.7, Table 4; AF-M 7.2)

| Dataset | Contiguous | Spatial | Spatial interface |
|---|---|---|---|
| Weighted PDB | 0.2 | 0.4 | 0.4 |
| Disordered protein PDB distillation | 0.2 | 0.4 | 0.4 |
| Monomer / short monomer / RNA distillation | 0.25 | 0.75 | 0 |

- Crops are in tokens (AF-M cropped residues).
- Contiguous (AF-M Alg 1): chains in random order; for chain k of length n_k with n_added tokens already taken and n_remaining tokens in later chains: `crop_size_max = min(N_crop − n_added, n_k)`, `crop_size_min = min(n_k, max(0, N_crop − (n_added + n_remaining)))`, `crop_size ~ Uniform(crop_size_min, crop_size_max)`, `crop_start ~ Uniform(0, n_k − crop_size)`.
- Spatial (AF-M Alg 2): choose a reference atom at random among token centre atoms (restricted to the sampled chain or interface for PDB-based sets); keep the N_crop tokens whose centre atoms are nearest (ties broken by adding i · 1e-3).
- Spatial interface: the reference atom is drawn from token centre atoms within 15 Å of another chain's centre atom.
- AF-M 7.2 on the mix: 50:50 interface:contiguous "worked best" in AF-M. AF3 gives no comparison for its 0.2 / 0.4 / 0.4.
- Inference never crops (SI 5.6). The network trained on ≤ 768 tokens is run on up to 5,120.

## 10. Inference

### 10.1 Procedure (Main Methods; SI 5.6, 5.9)

- For each model seed: trunk with recycling (fresh MSA subsample per cycle), then 5 diffusion samples, 200 steps each, then the confidence head per sample.
- Standard evaluation: 5 seeds × 5 diffusion samples = 25 candidates, top-ranked reported. Antibody-antigen: 1,000 seeds. PoseBusters: 5 seeds × 5 samples.
- EMA weights, no cropping, no relaxation step ("The relax postprocessing step is rarely needed", SI 7).

### 10.2 Ranking (SI 5.9)

- Whole complex (Eq 19): `0.8 · ipTM + 0.2 · pTM + 0.5 · disorder − 100 · has_clash`. disorder = fraction of protein atoms with relative solvent accessibility above 0.581; it "very slightly up weight[s] predictions with more disorder ... to further reduce issues with hallucinations".
- has_clash (SI 5.9.2): for any two polymer chains A, B: `clashes(A, B) = number of atom pairs closer than 1.1 Å`; clash if clashes > 100 or clashes / min(N_A, N_B) > 0.5. **[code]** `confidences.py` implements the same constants.
- Single chain: chain pTM. Interface A-B: `1/2 · (R(A) + R(B))`, R(c) = mean chain-pair ipTM of c with every other chain. Interface with a ligand, ion or bonded ligand chain C*: R(C*) only. Modified residue: its mean pLDDT.
- ipTM (Eq 18) **[as printed]** uses d0(|D|) in the denominator; AF-M 7.9 uses d0(|D_−chain(i)|).
- PoseBusters ranking (Main Methods): the ligand-protein ipTM aggregate, "further divided by 100 if the ligand had chirality errors or had clashes with the protein". So chemistry validity is enforced by a post-hoc penalty in the ranker, not by the generator.
- Checkpoint selection used a different ranking (gPDE, 8.5).

### 10.3 Cost (SI 5.10 Table 8; code `docs/performance.md`)

| Tokens | 16 A100, 10 recycles (SI Table 8) | 1 A100 80 GB **[code docs]** | 1 H100 **[code docs]** |
|---|---|---|---|
| 1,024 | 22 s | 62 s | 34 s |
| 2,048 | 71 s | 275 s | 144 s |
| 3,072 | 126 s | 703 s | 367 s |
| 4,096 | 228 s | 1,434 s | 774 s |
| 5,120 | 347 s | 2,547 s | 1,416 s |

GPU wall-clock only; MSA search, featurisation, compilation excluded. The split between trunk and diffusion is not reported.

### 10.4 Memory and speed measures (AF2 SI 1.11.8; AF3 code)

- AF2: gradient checkpointing between the 48 blocks. Without it the triangle-attention logits alone at crop 384 need 384^3 · 4 heads · 48 blocks · 2 bytes = 20.25 GiB; with it 0.4 GiB (one block), plus 1.7 GiB of pair activations across blocks. Recomputation costs +33% training time.
- AF2: bfloat16 activations.
- AF2 inference: attention computed in chunks over the batch-like dimension (chunk size 4).
- AF-M 7.7: averaging templates instead of attending; outer product mean at block start.
- **[code]** AF3 `model_config.py`: `pair_attention_chunk_size ((1536, 128), (None, 32))`, `pair_transition_shard_spec ((2048, None), (None, 1024))`, flash attention (`'triton'`), bfloat16.
- AF3 architecture-level savings, as stated across SI 3: MSA processing cut to 4 blocks at width 64 with attention weights reused from the pair representation; no column attention; templates averaged; the generative module quadratic; atom attention restricted to 32 × 128 windows; the trunk run once per training example against 48 diffusion samples; recycling trained with stop-gradient (4.9).

<!-- CONTINUE -->


