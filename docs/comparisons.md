# External comparisons

Source review: 2026-10-09. No matched MetFrag or GLACIER benchmark is recorded.

## MetFrag

"Learned MetFrag" names our [fragment-aware inverse cross scorer](../src/casmi/models/inverse/fragments.py).
It is learned compatibility over candidate-specific matches, not an implementation of MetFrag.

| | Our v3_frag | MetFrag |
|---|---|---|
| Support | Connected subsets, ≤2 boundary cuts, ±2 H | Configurable fragmentation tree; default depth 2 |
| Assignments | Minimum-cut/shift matches; tied atom masks unioned | Explicit fragment assignments |
| Score | Learned peak/graph attention and fragment/complement states | FragmenterScore; optional metadata, reference and statistical scores |
| Training | Spectrum–structure pairs and decoys | Basic fragment score requires no neural corpus; statistical scores are separate |

Our enumeration cap is 8192 with lower-cut fallback. Tree depth and boundary-cut count are different.
MetFrag offers local candidate files and learned peak/loss annotation scores.
[CLI](https://ipb-halle.github.io/MetFrag/projects/metfragcl/),
[paper](https://doi.org/10.1186/s13321-016-0115-9).

**Benchmark:** same local candidates, spectra, ion modes and permitted priors. Bind preprocessing,
aggregation and failures; MetFrag adds absolute/relative tolerances, while ours takes their maximum.
Compare fragment-only MetFrag, our cross score, retrieval+cross, and marginal gain after common fusion.
Report MRR/top-1, supported fraction, complementary rescues and cost, including distant/generated rivals.

**Prediction:** learned intensity/context may help in represented regimes; explicit assignments/support
may give MetFrag different errors under shift. Standalone and fused ordering are both unknown.

## GLACIER

| | Our forward-v2 | GLACIER v2 |
|---|---|---|
| Backbone | Graph transformer | Graphormer |
| Support | Enumerated ≤3-cut subsets; cap/fallback | Learned breakpoint detector |
| Fragment interactions | Formula pooling, per-fragment head | Fragment-to-atom and fragment-set attention |
| Ions | ±3 H, 0–2 waters, proton/adduct carrier | ±6 H, charge-retention/migration channels |
| Objective | Weighted peak density, Gaussian mass error + noise | Binned spectral distance; optional contrastive finetuning |

GLACIER reports MassSpecGym Top-1: mass challenge 69.69%/69.95%, formula challenge 48.49%/49.88%
without/with contrastive finetuning, ≤256 candidates. [Methods/Table 1](https://arxiv.org/html/2606.29161v2).
These do not compare with our full-system CASMI MRR. Relative accuracy and speed here are unknown.

**Benchmark:** separate architecture from pretraining effects. Train on the same eligible data with
matched selection/exposure; compare simulation, fixed-pool isomer ranking, added fusion evidence and
end-to-end T4 cost. Audit any external initializer against [data rules](../AGENTS.md).

**Bet:** test learned support selection and fragment interactions. Extra support can create false
explanations; GLACIER's detector alone does not establish a rearrangement/process model.
[Our score semantics](data_model.md#5-forward-model-can-this-structure-produce-these-peaks).

## Forward/inverse coupling

Already implemented: separate-score fusion, shared-encoder multitask models, One's split heads,
Seven's list posterior. [Historical comparisons](history/README.md#selected-evidence-relevant-to-model-design)
show some inverse transfer but weaker tested joint pipelines. A useful refactor must improve evidence
or proposal support beyond the strong separate pipeline. [Current hypothesis](research.md#r1-coupled-inference-and-generation).
