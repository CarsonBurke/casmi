# Generator comparisons after stopping v13 B1

User decision: stop additional unchanged B1 generation. Existing partial artifacts are historical
observations, not a complete query denominator or a fresh baseline requirement. No inference job is
created by this protocol or its tooling. The GPU budget should first buy a changed mechanism or an
external-method contrast, rather than more copies of the same generation recipe.

## What the external methods actually test

Read local full texts: [DiffMS](../papers/full/diffms.md), [FRIGID](../papers/full/frigid.md).
Official DiffMS source inspected 2026-10-12 at commit
`814220bf0acf8433d8052e7f3e07be9fe7b6b9ca`:
[code](https://github.com/coleygroup/DiffMS/tree/814220bf0acf8433d8052e7f3e07be9fe7b6b9ca).

DiffMS uses MIST peak-subformula features and a graph transformer that denoises bonds over a fixed
heavy-atom inventory. Decoder pretraining is fingerprint-to-graph; spectral finetuning is end to end.
Hydrogen count is not fixed by the heavy-atom construction. Its native output rule is 100 draws,
connected valid molecules, frequency ranking. Thus formula-constrained topology and decoder
conditioning are distinct mechanisms from v13's autoregressive strings and learned embeddings.
The current official vocabulary is C/O/P/N/S/Cl/F/H; Br/I and other elements require unsupported
outcomes, not silent query removal.

FRIGID is a stronger efficiency-oriented comparator than treating graph diffusion as the only next
architecture. Its base is masked diffusion over SAFE strings, formula-to-length prediction and
fingerprint conditioning. It ranks by similarity to the same predicted fingerprint used for
conditioning. Its refinement assigns simulated peak consistency to atoms/tokens, then selectively
remasks and denoises. Paper controls suggest value beyond random masking, but its encoder and much
larger structure corpus confound attribution to the decoder. Candidate-specific energy selection
also gives its verifier flexibility. None of those paper results establishes CASMI score uplift.

## Data boundary and two tracks

**CASMI allowed-data track:** train all initializers, encoders, decoders, simulators and rankers only
from PubChem, COCONUT, LOTUS and competition data with frozen identity exclusions. No released DiffMS
pretrained decoder or end-to-end checkpoint: its corpus includes HMDB, and the
[official downloader](https://github.com/coleygroup/DiffMS/blob/814220bf0acf8433d8052e7f3e07be9fe7b6b9ca/data_processing/00_download_fp2mol_data.sh)
still fetches HMDB directly. DSSTox/MOSES suggestions in older paper notes are not an authorization
under this project's whitelist. FRIGID's UniChem-containing pretraining likewise lacks acceptable
provenance for importing its released decoder. Do not download these corpora/checkpoints to inspect
or use their features. A corpus name blacklist alone is insufficient; require positive provenance.

**Published-reference track:** paper tables and declared published settings supply external context
only. No imported contaminated predictions or weights are needed. Differences in dataset,
identity standardization, training exposure, formula availability, ranking and compute prevent a
CASMI gain claim. The code explicitly refuses a paired uplift comparison of `published_reference`
rows. This track need not be reproduced with prohibited assets.

## Comparison design

Freeze a new, shared development query manifest and separate outer holdouts before model selection.
Each query must represent a distinct metric-equivalent identity; aggregate acquisitions by a frozen
rule. Manifest columns: `qid`, `truth_key`, `formula`, `cell`, `split`. Freeze source files/hashes,
acquisition conditions, splits and weights. `formula` is the declared generation constraint, never
inferred from a label in an inferred-formula arm. Initially use a single shared formula; later a
multi-formula arm requires a dedicated declared allocation policy, not a quiet importer change.

1. Context-free native-method comparison: same allowed structure corpus and measured training
   identities, oracle formula, no retrieved relatives, 100 attempted draws, native ranking.
   Export native valid-connected readouts (`formula_policy=none`) and common exact-H/formula
   admission (`formula_policy=exact`) separately. Do not call frequency versus likelihood ranking
   differences decoder improvements. Query failures/unsupported elements remain zero-valued.
2. Common scorer comparison: same generated pools, same exact-formula admission and independently
   trained scorer/ranker, frozen shortlist size. Report support before selection, native ranking,
   fixed-pool ranking, then full-chain rescue/loss and C1/C2 displacement. This common-scorer branch
   is a subsequent integration task, not implemented by the native readout scaffold.
3. A production-context comparison gives both methods the identical allowed retrieved context and
   must name the changed adapter. Until then, v13-with-relatives versus context-free DiffMS is a
   system comparison, not decoder evidence. The strict pairing routine rejects differing context IDs.
4. Hold oracle and inferred formula comparisons separate. Use common formula inference and common
   draw allocation for an inferred arm. Complete all-query and common-supported readouts; the latter
   is diagnostic only. Truth keys enter scoring after generation; never insert missing truth.
5. Equal attempted draws and equal wall cost answer different questions. First compare frozen draw
   budgets; then compare measured cost curves on the same GPU, batching and precision with encoding,
   formula annotation, generation, refinement, filtering and ranking costs separately preserved.
   Unsupported/failed queries have actual elapsed cost. Incomplete attempts cannot masquerade as
   completed fixed-budget predictions. Single-run molecular bootstrap quantifies query variation,
   not checkpoint-selection or ranker-fit uncertainty.

## Implemented interchange and readouts

`src/casmi/denovo/comparison.py` defines `RunSpec`, raw decoded SMILES import, all-query native
ranking readouts, paired rescue/loss and stratified molecular bootstrap. Competition `metric_key`
merges stereo/tautomer equivalents. `native_inchi_frequency` follows pinned DiffMS `K_ACC_Collection`: count full InChI
identities and rank by count, then measure competition-key success. `frequency` instead merges
competition-key equivalents before counting and is a harmonized diagnostic; it can change native
top-1. `input_order` accepts a producer's native ordered list. Frequency ties resolve by earliest draw. Provenance requires
checkpoint, training manifest, query manifest and code hashes; scope is a declaration to audit,
not an automated certification that a checkpoint is clean. Raw invalid/disconnected samples are
retained. Frequency arms require every attempted slot, since omitted draws destroy multiplicity.
Native ordered arms can supply a shorter ranked output while declaring all attempted draws.

`python scripts/v13/compare_generators.py import --spec SPEC.json --queries QUERIES.parquet
--outcomes OUTCOMES.parquet --samples SAMPLES.json --output OUTPUT` produces raw `samples.parquet`,
per-query `queries.parquet` including provenance and TensorBoard scalar measurements. This JSON is
our explicit interchange convention: qid -> ordered raw SMILES list, invalid slots represented by
empty strings. It is **not** an upstream DiffMS artifact format. Outcome Parquet columns are qid,
status (ok/failed/unsupported), attempted_samples, wall_seconds. The full frozen manifest requires
one outcome per query; stopped historical prefixes cannot be silently called all-query results.

`compare --left LEFT/queries.parquet --right RIGHT/queries.parquet --output OUTPUT` requires matched
manifest, formula mode/policy, context, budget, labels/cells/split and unique identities; it produces
paired Parquet and TensorBoard deltas/intervals, not parallel result JSON files. Equal samples does
not imply equal compute. Identity macro means are provided; competition mixture-weight sensitivity
and outer learned-dependency nesting remain required for a adoption claim.

## Clean DiffMS adapter feasibility audit

Upstream Python 3.9, torch-geometric 2.3.1 and Lightning 2.0.4 differ from CASMI's Python 3.12 and
current Torch. Use an isolated source adapter/environment; do not mutate CASMI's runtime merely to
install old dependencies. Encoder features require allowed peak-formula assignments. Current
`configs/dataset/msg.yaml` projects 4096 encoder outputs to 2048 decoder conditions; preserve and
validate that bridge. Recompute graph/edge statistics from training only: upstream node counts
iterate both training and validation, unsuitable for our outer protocol.

Crucial inference boundary: upstream `Spec2MolDenoisingDiffusion.test_step` consumes `batch['graph']`
from labelled data and writes RDKit-object pickle batches at `preds/{name}_rank_{rank}_pred_{i}.pkl`.
Our adapter must construct atom nodes solely from the declared formula, use empty placeholder edges,
exclude truth InChI/bonds from model inputs and keep stable qids through batching. Instrument the
trusted producer to export raw decoded SMILES with invalid slots directly; do not infer qids from
shuffled test order or load arbitrary pickles in this comparison CLI. Check output invariance to
truth-bond substitution as an adapter boundary test. Native metric object computation must be outside
inference inputs. No from-scratch adapter training or runtime parity has been measured here.

A full clean DiffMS recipe requires: allowed-corpus graph preprocessing + identity exclusion audit,
fingerprint-conditioned decoder pretraining, allowed spectral MIST pretraining, end-to-end finetuning,
production inference adapter, decoder parity and cost measurement. This is substantive work, not
loading an existing weight file. Pursue that comparator after preparation and resource estimates;
FRIGID-style local refinement and measured-posterior conditioning can proceed intellectually and in
code without spending the saturated GPU on another unchanged baseline.

## Completed clean input milestone

`src/casmi/denovo/diffms_inputs.py` builds formula-only fixed nodes and empty edge tensors with the
pinned atom-channel order; unsupported formulas remain explicit records. Ordinary hydrogen count
is retained as metadata and excluded from nodes, matching RDKit GraphFeaturizer without AddHs.
Explicit-H mode is rejected as a different trained representation. The native downproject_4096
interface checks encoder 4096 -> decoder 2048 conditions, five edge channels, fixed-node denoising
and the pinned revision. Optional `pyg_batch` builds upstream-compatible Data/Batch objects in the
isolated clean runtime, rejects tampered nodes or labelled bonds, accepts projected finite spectral
conditions and supplies stable qids; no truth structure argument or target fingerprint exists.

Eleven CPU adapter tests check inventories against RDKit for same-formula constitutional isomers,
implicit-H parity, unsupported atoms, config mismatches, contaminated edge rejection and spectral
interface shape/finite checks. Ten comparator tests include native InChI vs harmonized stereo
frequency ranking and end-to-end CLI/Parquet/TensorBoard behavior. All 21 passed. Torch-geometric
conversion and upstream sample_batch runtime parity remain unmeasured; the current CASMI environment
does not gain that dependency. No model inference or GPU was used.
