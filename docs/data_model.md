# Implementation

Verified 2026-10-09: main interfaces, v3_frag/forward-v2 configs, W1 staged manifest. Storage is Parquet
plus packed NumPy arrays; batches are tensor dictionaries. Code/configs define exact layouts.

Experimental interfaces outside W1: [raw decoding](../src/casmi/denovo/sample.py) preserves sampled
sequences and archived completed beam hypotheses before chemistry/metric selection;
[fixed-context diagnostics](../src/casmi/denovo/condition_factorial.py) bind development identities,
selection boundaries and source-matched CUDA certificates. The
[directional posterior](../src/casmi/denovo/posterior.py) is an untrained, normalized multimodal
proposal prototype, not independent spectral evidence. The
[FCP transfer bridge](../src/casmi/models/forward/transfer.py) and [packet coordinator](../scripts/fcp/transfer.py)
are templates: the coordinator copies them into a frozen `executor/` (the bridge becomes
`peak_export.py`), and jobs plus the committed `quick_*`/`run_transfer_followup.py` scripts load those
copies. Exports and bounded readout/ranker contrasts completed; see [research](research.md).

## Identities and observations

| Field | Contract |
|---|---|
| qid | Query join key; loader supplies row index if absent, preserves existing IDs |
| mol_id | Local to its corpus/test store; the reference library keeps corpus mol ids and appends new ones |
| spec_id | Source identifier; not necessarily a store row. Library additions continue past the corpus's |
| spectra | Row indices into the accompanying SpectrumStore |
| ik14 | Standard connectivity key used for candidate/score joins |
| metric key | Tautomer-canonical target equivalence; final answer deduplication |

[Test conversion](../src/casmi/core/data/test_set.py) groups molecule_id → local mol_id.
[Query loading](../src/casmi/core/queries.py) preserves store-row relationships. Test input has no truth
structure/formula/class. [SpectrumStore](../src/casmi/core/spectra.py): float64 m/z, float32 intensity,
int64 peak offsets, CE[n,6] with NaN for unknown, metadata and adduct vocabulary.

[Cleaning](../src/casmi/core/data/corpus.py): discard nonfinite/nonpositive peaks and m/z > precursor+2 Da;
keep strongest 512, sort, base-peak normalize. Scorers apply further selection. Store uses the
`enveda-np-examples` test proxy; inverse scoring normally remaps library to `unknown`, retaining domain.

[Reference library](../src/casmi/core/data/library.py) (`data/library`, built by `uv run python -m casmi.data.library_build`): what
library search, analogs and library-structure retrieval serve. It is the corpus at its mol ids and store rows, then
the admissible [MassBank release](../src/casmi/core/data/massbank.py) spectra the corpus lacks: same cleaning and
filters, a precursor consistent with the structure, and not a duplicate of a corpus spectrum of its structure (same
peaks, binned cosine >= 0.9 at the same precursor, or a C1 mirror). Added rows have lib `massbank_ext`, which
conditions as the trained `massbank` row (`casmi.spectra.LIB_ALIASES`); models still train on the corpus. Withholding
a structure by mol id withholds its added spectra; no added spectrum mirrors a corpus spectrum.
`--enveda180` also adds, after MassBank's rows and ids, the [Enveda-180 Zenodo release](../src/casmi/core/data/enveda180.py)'s
spectra of molecules the competition file lacks (lib `enveda-180_ext`, conditioning as `enveda-180`; peak-filtered,
every single-molecule ion label kept). Opt-in and unmeasured downstream: .65 of these spectra repeat a corpus spectrum
that the competition file assigns to another structure, which the duplicate filter (same structure) does not see.
Provenance and counts: [external data sources](history/external_data_sources.md).

## Candidate pool

[Retrieval](../src/casmi/core/eval/candidates.py): median adduct-corrected neutral mass over spectra,
10 ppm submission default; joins PubChem/COCONUT/LOTUS/corpus. Multiple formulas can survive.
Additional explicitly permitted datasets under the host's Oct 17 ruling (Topic 750330 & 748270)
include ChEBI, LIPID MAPS, open NP/metabolite databases (NPAtlas, HMDB), and open spectral collections
(MassSpecGym v1.5, Enveda-180, GNPS-NIST14-MATCHES, MoNA, MassBank). Only proprietary/closed libraries
(NIST, vendor-closed libraries) remain strictly disallowed.

```text
neutral_mass = (precursor_mz*abs(charge) + charge*electron_mass - adduct_delta_mass)
               / adduct_number_of_molecules
```

[Candidate pool](../src/casmi/core/eval/pool.py): one row per (qid, standard ik14); flat structure/formula/mass,
source membership, prior counts, library row, generated flag and edit/route/seed metadata. Retrieved
structures can also have generation provenance. Several rows can share one metric key.

[Main generation](../src/casmi/models/generate/pipeline.py): COCONUT/LOTUS seed mass windows → predefined RDKit
attach/detach/redox/move edits. Seed windows do not recheck realized product mass in this path.
W1 [guided generation](../src/casmi/models/generate/guided.py) selects wider-database seeds from
stage-1 candidate similarity, scores new products, then reranks stage 1. Still fixed-edit support.

## Inverse

[v3_frag config](../runs/inverse/v3_frag/config.json), [model](../src/casmi/models/inverse/model.py).

| Component | Selected recipe |
|---|---|
| Spectrum tower | Strongest 128 peaks, sqrt intensity, Fourier m/z + neutral loss, acquisition token; 6×384, 8 heads → unit 512-D embedding |
| Fingerprint | 4096 Morgan r3 + 2048 atom-pair + 1024 torsion counts; log1p counts, width-2048 MLP |
| Graph tower | Fingerprint initializes global token; 6×256, 8 heads; shortest-path/bond biases → unit 512-D embedding + atom states |
| Cross head | Strongest 64 peak states + formula/fragment annotations; 2 layers attend candidate graph → logit |

[Graph records](../src/casmi/core/molgraph.py): ≤128 atoms; nine atom features (element, degree, H, charge,
aromaticity, rings, smallest ring, hybridization, valence), bond type/conjugation/ring features.
Unsupported graphs use fingerprint-initialized global token only. Packing does not connect molecules
or spectra by attention.

[Formula annotations](../src/casmi/models/inverse/annotate.py) use max(20 ppm, 0.002 Da) for all isomers of
one formula. The [aligned writer](../src/casmi/models/aligned/annotate.py) uses the same window for its top four
alternatives. [Fragment evidence](../src/casmi/models/inverse/fragments.py): ≤2 cuts in v3_frag, ±2 H, cap 8192 with
lower-cut fallback. Prefer minimum cuts/abs shift; union tied atom masks. Feed match codes, ambiguity,
coverage/error and pooled matched-fragment/complement states. No trajectory or assignment posterior.

[Training](../src/casmi/models/inverse/train.py): retrieval contrastive CE with metric-equivalent positives
masked; cross CE over owner/decoy slots. v3_frag uses 15 same-formula decoys, cross weight 1.
[Scoring](../src/casmi/models/inverse/score.py): inv = scaled embedding dot product; xe = cross logit;
joint = inv+xe. Output each mean/max across spectra; joint_max = max of pairwise sums.
Graph scoring requires known adducts even though the spectrum tower has an unknown-adduct embedding.

Frozen-state acquisition extraction defaults to a persistent `JointScoringContext`, one CPU chunk
of lookahead, cached acquisition metadata and bounded durable CSR commits. Compiled BF16 scoring
retains FP32 scores/metadata and FP16 exported cross states. The reviewed October13 execution
matched all six old/new exports on two real chunks, then194,814 committed pairs exactly; this
promotes execution efficiency, not a learned scoring architecture. The
[cost protocol](../configs/inverse_architecture/acquisition_cost_protocol.json) passed (train ratio
0.9544, evaluation 1.0778). Learned readout v2 then stopped for decision value: no fixed-list gain
beyond calibration, a ≈−268 set-output offset that makes rankings precision-sensitive, and fit
variance above the detectable effect ([redesign](history/acquisition-readout-redesign-2026-10-14.md)).
Packed fragment alternatives store `x_alt_mask` as uint8 bit masks
([atom_masks](../src/casmi/models/inverse/atom_masks.py)); they are opt-in (`fragment_alternatives > 0`) and
their tested recipe is stopped. Inverse training defers eval CUDA-graph capture until the train graph
exists, so early evaluation never allocates a second private pool. [Run record](../ABLATIONS.md).

## 5. Forward model: can this structure produce these peaks?

[Forward-v2 config](../runs/forward/v2/config.json), [model](../src/casmi/models/forward/model.py),
[collation](../src/casmi/models/forward/data.py): 6×256 graph transformer, 8 heads, 4 fragment pooling heads,
width-128 acquisition-modulated ion head; strongest 128 peaks.

[MolStore](../src/casmi/core/molstore.py): connected heavy-atom subsets from ≤3 boundary cuts, cap 8192.
Overflow retries 2 cuts; second overflow is unusable. Pool fragment/complement/cut/formula/global
states. Same-formula fragment states combine by log-sum-exp into ion logits.

Experimental `fragment_query_pooling` adds four chemistry-conditioned queries to the existing
atom scores, using inside/complement means, cut boundaries, formula, cut count and global state.
[Fused pooling](../src/casmi/models/forward/pooling.py) avoids materializing head-wise fragment–atom scores.
Both experimental arms gather global states before the BF16 cast for stable shared-state gradient
reduction. Measured since: the pooled query arm lost to its matched control (quick FCP13804, −.0335 head RR25), and the fresh control's ranker increment is fragile (+.0056, P .62; ABLATIONS October24 (b)). Not adopted.
[Protocol](history/fragment-conditioned-pooling-plan.md) specifies the matched control and gates.
[Ranking evaluator](../src/casmi/models/forward/ranking.py) selects checkpoints on frozen real same-formula
W1 lists, while likelihood remains a separate diagnostic. Sessions retain optimizer/EMA/culling/RNG
state; [runner](../scripts/run_fragment_pooling.py) serializes resumable mlq jobs from hashed source.

42 item slots/formula: H shift −3..3 × water loss 0..2 × proton/deprotonation or adduct carrier.
Invalid ions masked. Conditions: adduct, library, domain, polarity, precursor and CE summaries.
Known adducts and singly charged ions required.

```text
item_mz = formula_mass + H_shift*H_mass - water_losses*water_mass
          + carrier_delta_mass - charge*electron_mass
w[p] = sqrt(intensity[p]) / sum(sqrt(intensity))      # v2 default
spec_ll = sum_p w[p] * log(ion_density(mz[p]) + uniform_noise_density)
fwd_ll = sum_s spec_ll(s)
fwd_explained = mean_s sum_p w[p] * ion_responsibility(p)
```

Item mass probabilities normalize per spectrum; learned gate assigns noise share. The forward
[item matcher](../src/casmi/models/forward/data.py) uses its own window, max(30 ppm, 0.003 Da).
Gaussian error has a domain-specific ppm scale, global absolute scale,
and domain/polarity offset.
[Scoring](../src/casmi/models/forward/score.py) returns null for unusable molecules.
`spec_ll` is weighted peak density: no peak-count/detection model, explicit missing-ion likelihood,
or joint spectrum-set process. Unobserved intensity affects it indirectly through normalization.

## Fusion and submission

The experimental [v13 generator](../src/casmi/models/denovo/model.py) lives in the root checkout.
It decodes formula-compatible SMILES from inverse embeddings and optional retrieved
relatives, then validates complete formulas and deduplicates metric keys. Its corpus,
hard-C3/time-split benchmarks, measured-error calibration and resumable training are
separate content-bound stages. [Protocol](history/v13-generator-plan.md) and
coordinator (`scripts/v13/run.py`; it and the v13 training and evaluation code
were retired on November 21, see [maintenance](maintenance.md#retired-code-november-21)).
Frozen numerical training passed CUDA correctness
and reached33,542updates; the selected EMA checkpoint is at12,288updates by development
teacher loss. Training is held while generation and full-chain usefulness are evaluated.
Current scalar readouts are in TensorBoard (`runs/denovo/v13`); completed diagnostic
candidate/readout shards are retained under `data/tmp/v13/execution_root_v4/`.
Reusable [CUDA-graph decoding](../src/casmi/models/denovo/fast_decode.py) has separate queued
correctness and bounded performance checks before baseline launch. Completed learned
outer proposal recall and system improvement remain unmeasured. See ABLATIONS for
exact source/checkpoint/job bindings and the distinction between development diagnostics,
hard-C3 known-formula reach and formula-driven full-stack MRR.

[Library](../src/casmi/core/eval/library.py): reference entropy similarity for a candidate.
[Analogs](../src/casmi/pipeline/analogs.py): fragment/loss spectral matches → ≤25 reference structures → candidate
Morgan similarity; ana_max = max(spectral similarity × structural similarity).

[Ranker](../src/casmi/pipeline/rank.py): LightGBM LambdaRank over raw scores, query gaps/percentiles,
formula-group comparisons, mass error, log priors, membership and edit provenance. Missing evidence
remains missing. Stage 1 retains LightGBM; structured spline PoE is the selected development direction
for Stage 2, with LightGBM retained as the benchmark.

[Submission](../src/casmi/pipeline/submit.py) supports an optional guided Stage-1 pass, scoring only new rows,
then top 500 → forward/Stage 2 → remaining Stage-1 rows. The explicit `--stage2-backend poe` loads a
portable [five-fold PoE artifact](../src/casmi/pipeline/poe.py); historical invocations default to LightGBM.
Artifact admission checks configured evidence producers and required assets before neural inference;
candidate dtype/key checks precede forward scoring. Serving computes the arithmetic mean of five
fold scores. Export validates individual held-out fold scores and OOF reciprocal ranks exactly;
this does not validate the serving ensemble's full-chain accuracy.

Optional [peak export](../src/casmi/models/forward/predict.py) and
[five-head readout](../src/casmi/models/forward/readout.py) supply `fwd_readout`; `--envprior` supplies the
trained environment evidence. Complete keyed joins preserve shortlist membership and row order.
Stage-2 rows precede all others; metric-key deduplicate the top-100 prelist to ≤25 SMILES.
The November 7 integration has passed pure orchestration tests and independent review; queued CUDA
qualification and full-chain validation remain pending. Research-only chimera admission and the
gate/v3/CSLS feature stack are not implicitly added by selecting PoE.

## Artifact scope

[W1 manifest](../data/kaggle/casmi-overlay-v10-guided/casmi-overlay.json): inverse v3_frag, forward v2,
ordinary/guided stage-1 rankers, ranker_v3frag_g_s2, readout_fwd_v2_g.pt; combined/critic unset.
Its archived omni source adds guided edits and [per-peak readout](../data/organization/v13-20261011/omni/source/src/casmi/forward/readout.py).
Recorded public score 0.484; [dated result](experiments/2026-10-09_legacy_v10-w0-leaderboard-probe-outcome.md).
Use staged source+manifest for reproduction; live worktree code can differ.

| Experimental implementation | Role |
|---|---|
| [combined/joint](../data/organization/v13-20261011/combined/source/src/casmi/joint/model.py) | Shared molecule encoder, distinct inverse/forward heads |
| [omni/critic](../data/organization/v13-20261011/omni/source/src/casmi/critic/model.py) | Joint query context and candidate fragment evidence |
| [One](../data/organization/v13-20261011/omni/source/src/casmi/critic/one.py) | Shared fragment/context states, split likelihood/critic heads, retrieval view |
| [Seven](../data/organization/v13-20261011/omni/source/src/casmi/critic/seven.py) | List posterior + reference offset; drops retrieval view |

These are outside the selected W1 manifest. Main/worktrees differ in metric/collation/audit changes;
bind checkout, cache and configuration together. [Future shared actions](shared-actions-plan.md).

## Generator interfaces after the B1 stop

[Measured supervision](../src/casmi/denovo/measured.py) verifies competition raw-row/library/structure
lineage and excludes inverse heldouts, metric-equivalent queries/recent identities and global generator
exclusions before exact paired embedding preparation; the alignment export/marginal runners import it.
[Alignment](../src/casmi/denovo/alignment.py) learns a normalized deterministic residual (A with
formula input, matched F formula-only control); [trainer](../src/casmi/denovo/train_alignment.py) uses
identity-uniform acquisition aggregation, compiled BF16, EMA/resume and swap controls. Twelve-epoch
A/F fits completed with a strong held-out latent gain; decoded truth support did not improve on NEW24
([research](research.md)). Development identities remain exposed to the frozen inverse initializer.

[Comparison](../src/casmi/denovo/comparison.py) preserves failures/raw multiplicity, separate native
full-InChI and harmonized metric-key frequency, exact-formula admission, provenance and paired query
readouts. [DiffMS inputs](../src/casmi/denovo/diffms_inputs.py) build formula-only heavy-atom graphs
with empty edges for a pinned isolated runtime; truth graphs/fingerprints cannot enter this interface.
[Protocol](history/generator-comparison-protocol-2026-10-12.md). Training-data scope is self-declared,
not enforced; upstream runtime parity, allowed-data retraining and common scoring remain unbuilt.
