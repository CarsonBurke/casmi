# Encoder and fragment pooling

## What is a graph transformer versus Graphormer?

### Takeaway
Graph transformer names a family: attention-based networks operating on graphs. Graphormer is one specific member, with structural information added to otherwise ordinary Transformer attention. Our encoder already implements most of its central recipe; replacing the name or wholesale swapping encoders is not an established improvement.

### Cited Findings
- Graphormer is presented as a standard Transformer augmented by graph structural encodings. — [Original paper](https://arxiv.org/abs/2106.05234)
- Its reference implementation embeds node degrees, shortest-path distance, a global graph token, and (in multi-hop mode) bond features along the shortest path, with position-specific transforms. — [Official implementation](https://raw.githubusercontent.com/microsoft/Graphormer/main/graphormer/modules/graphormer_layers.py)
- Our atom embeddings sum nine chemistry feature embeddings: element, degree, hydrogen count, charge, aromaticity, ring count, smallest ring size, hybridization, valence. Thus the centrality/degree feature is already present, although we use one undirected chemical degree rather than separate directed in/out degree embeddings. — [Atom features](/home/marvin/Documents/repositories/casmi/src/casmi/molstore.py:40); [embedding sum](/home/marvin/Documents/repositories/casmi/src/casmi/forward/model.py:127)
- Our encoder has per-head shortest-path bias, direct-bond type bias, directional global-token biases, and one learned global token. It attends across all atoms of the same molecule, not just neighbors. — [Encoder](/home/marvin/Documents/repositories/casmi/src/casmi/forward/model.py:84)
- Our pair table stores hop distance plus the directly connecting bond type; non-neighbor pairs receive bond code zero. It does not encode the sequence/types of bonds along a multi-hop shortest path. Hop distances are capped at 16. — [Pair construction](/home/marvin/Documents/repositories/casmi/src/casmi/forward/data.py:435); [distance cap](/home/marvin/Documents/repositories/casmi/src/casmi/forward/data.py:139)
- Our Transformer numerical recipe uses pre-norm, per-head RMS-normalized queries/keys, zero-initialized residual outputs, and squared-ReLU MLPs. These are additional implementation choices rather than the defining graph encodings of Graphormer. — [Shared Transformer](/home/marvin/Documents/repositories/casmi/src/casmi/transformer.py:15)
- The inverse graph tower reuses exactly this encoder, but initializes the global token with a fingerprint MLP. — [Inverse graph tower](/home/marvin/Documents/repositories/casmi/src/casmi/inverse/model.py:236)
- Selected forward-v2 is six layers, width 256, eight attention heads, four pooling heads, width-128 ion head; these notes inspect main and selected configuration, not experimental worktree architectures. — [Selected config](/home/marvin/Documents/repositories/casmi/runs/forward/v2/config.json:2); [maintained model context](/home/marvin/Documents/repositories/casmi/docs/data_model.md:74)

### Inferences
- A reasonable incremental Graphormer-inspired experiment is adding path-bond features. For two pairs of atoms both three hops apart, it can distinguish a single–double–single path from three single bonds directly in attention. Our layers may learn such distinctions indirectly from neighboring atom/bond evidence; missing an explicit encoding does not prove inability or inferior performance. Evidence: [direct-pair construction](/home/marvin/Documents/repositories/casmi/src/casmi/forward/data.py:439).

### Gaps
- No controlled result establishes that the original Graphormer edge-path encoding improves our isomer ranking. Original Graphormer performance should not be substituted for a CASMI comparison.

## How exactly do we pool fragment features?

### Takeaway
We encode the whole molecular graph once, then summarize each enumerated fragment and its surroundings into a 256-dimensional vector. This is richer than a plain average, but the attention pooling uses four globally learned atom-scoring functions rather than a different query for every fragment.

### Cited Findings
- Fragment bitmasks select atoms from whole-molecule contextual atom states. Global and padding tokens are explicitly zeroed before pooling. — [Fragment membership and states](/home/marvin/Documents/repositories/casmi/src/casmi/forward/model.py:197)
- Each atom gets four scalar scores: `10*tanh(pool_q(atom_state)/10)`, then exponentiation. `pool_v` projects the atom's 256-dimensional state into four 64-dimensional value blocks. For each fragment/head, the model sums selected weighted values and divides by the selected weights' sum. Scores are computed once per atom, outside any fragment-specific query calculation; membership changes the normalization and selected values. — [Attention pooling](/home/marvin/Documents/repositories/casmi/src/casmi/forward/model.py:216)
- The seven width-256 input blocks are: (1) mean of inside atom states, (2) four-head attention-pooled inside values, (3) mean of outside/complement atom states, (4) summed cut-boundary embeddings, (5) formula embedding, (6) cut-count embedding, (7) whole-molecule global-token state. — [Seven-block MLP](/home/marvin/Documents/repositories/casmi/src/casmi/forward/model.py:173); [construction](/home/marvin/Documents/repositories/casmi/src/casmi/forward/model.py:254)
- A cut-boundary embedding is an MLP of the contextual inside endpoint, outside endpoint, and the cut bond's three chemistry features (type, conjugation, ring membership), summed across boundary bonds. The optimized code computes equivalent linear algebra without materializing the full concatenation for every bond. — [Boundary code](/home/marvin/Documents/repositories/casmi/src/casmi/forward/model.py:236); [bond features](/home/marvin/Documents/repositories/casmi/src/casmi/molstore.py:60)
- Formula features are `log1p(element_counts)` concatenated with element-presence indicators and projected to width 256. Cut count has four embedding choices, 0–3. The effective concatenation is 7*256=1792 dimensions, then MLP 1792→512→256 with GELU and LayerNorm. — [Formula and MLP](/home/marvin/Documents/repositories/casmi/src/casmi/forward/model.py:177); [optimized first layer](/home/marvin/Documents/repositories/casmi/src/casmi/forward/model.py:254)
- Fragment pooling itself is independent of acquisition. Adduct, library, domain, polarity, CE summary, and precursor mass enter the condition encoder; a condition-dependent FiLM transformation scales/shifts the projected fragment vector immediately before the ion head. Conditions also affect the noise gate. — [Condition encoder](/home/marvin/Documents/repositories/casmi/src/casmi/forward/model.py:137); [FiLM placement](/home/marvin/Documents/repositories/casmi/src/casmi/forward/model.py:269)
- Structure-distinct fragments sharing a formula remain separate through feature extraction and the ion head. Their item logits then merge by log-sum-exp, followed by per-spectrum normalization across all valid formula/ion alternatives. This sums positive probability contributions, rather than selecting just the best matching fragment. — [Formula merge and normalization](/home/marvin/Documents/repositories/casmi/src/casmi/forward/model.py:278); [formula row assignment](/home/marvin/Documents/repositories/casmi/src/casmi/forward/data.py:530)

### Inferences
- Toy example illustrating one head (with projected scalar values chosen as 2, 6, 10 and unnormalized weights 1, 3, 2): fragment {A,B} has mean 4, attention summary `(1*2+3*6)/(1+3)=5`, complement mean 10. Fragment {B,C} has mean 8 and attention summary `(3*6+2*10)/(3+2)=7.6`. These are illustrative values, not measured embeddings; the calculation matches [pooling implementation](/home/marvin/Documents/repositories/casmi/src/casmi/forward/model.py:226).
- "Shared across fragments" does not mean every fragment gets the same output. Membership, complement, boundary, formula and cut count all change the summary. It means the same atom's relative score against another atom is unchanged when both appear in a different fragment, for that pooling head. Evidence: [atom-only weight computation](/home/marvin/Documents/repositories/casmi/src/casmi/forward/model.py:218).
- If two same-formula fragment mechanisms receive identical item logits z, merged logit is z+log(2), so mechanism multiplicity contributes evidence. Whether it helps or creates combinatorial bias needs measurement. Evidence: [log-sum-exp merge](/home/marvin/Documents/repositories/casmi/src/casmi/forward/model.py:281).

### Gaps
- No attention-weight audit establishes which chemistry roles the four heads actually learned; labels such as "charge head" or "aromatic head" would be speculation.

## Which limitations plausibly merit adoption experiments?

### Takeaway
The useful architectural distinction is the expressiveness of fragment readout, not "graph transformer versus Graphormer" branding. Fragment-specific attention and fragment interactions are plausible improvements; the present model already has contextual atom states, complement information, cut chemistry, formula, and acquisition conditioning.

### Cited Findings
- Our per-fragment feature MLP has no direct attention over the collection of other fragment vectors. Fragments interact indirectly through shared whole-molecule atom/global representations and final probability normalization. — [Fragment feature extraction](/home/marvin/Documents/repositories/casmi/src/casmi/forward/model.py:197); [global normalization](/home/marvin/Documents/repositories/casmi/src/casmi/forward/model.py:289)
- Our fixed pooling weights do not depend on a fragment query, collision energy or ion choice. Acquisition changes ion logits later through FiLM. — [Pooling](/home/marvin/Documents/repositories/casmi/src/casmi/forward/model.py:218); [FiLM](/home/marvin/Documents/repositories/casmi/src/casmi/forward/model.py:275)
- Whole-molecule contextual atom states mean our average is not an average of raw atom identities: each state has already passed through all graph-attention layers. — [Molecule encoding](/home/marvin/Documents/repositories/casmi/src/casmi/forward/model.py:130); [pooling input](/home/marvin/Documents/repositories/casmi/src/casmi/forward/model.py:200)

### Inferences
- Fragment-query attention could reweight atoms according to fragment identity and boundary context before reducing them to one vector. Compare against an equal-compute wider MLP so any gain is attributable to readout rather than parameter count. Its motivation follows the verified fixed-score limitation, not a demonstrated performance gap.
- A small fragment-set layer could model relative fragmentation channels or precursor/product competition before global normalization. Our thousands of fragments make dense all-pairs attention expensive; use a bounded sparse subset or pooling scheme and preserve existing enumerated support for a first controlled test. Source for present representation/support: [model context](/home/marvin/Documents/repositories/casmi/docs/data_model.md:78).
- Multi-hop bond-path bias is a relatively isolated encoder improvement; fragment readout changes more directly address fragment-specific behavior. Neither should be described as clearly superior without frozen-pool, same-formula ranking validation.

### Gaps
- This agent did not establish ICEBERG/GLACIER comparative accuracy or evidence for those exact proposed upgrades; the sibling literature investigation owns that comparison. No ML runs or source changes were made.
