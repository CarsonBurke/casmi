# CASMI weight and overfitting analysis

Date: 2026-11-07. Status: completed diagnostic audit; no model change adopted.

The strongest weight-level findings are a repeated near-1-Da mass representation,
a compact fragment-code dictionary, and a forward readout organized around
candidate-relative peak evidence. Saved training records show late deterioration
of forward EMA validation likelihood despite improving online training loss.
Inverse ranking trajectories are mixed and do not support a blanket overfitting
verdict. Recursive generalization is not established by the available artifacts.

These findings identify specific mechanisms and tests. They do not identify a
proven cause of leaderboard errors or justify a surgical weight edit.

## Scope and evidence

This is the standalone text version of the [dark visual report](../../reports/weight-reading-2026-11-07.html).
The [portable evidence JSON](../../reports/weight-reading-2026-11-07-evidence.json)
contains numeric excerpts, complete scalar telemetry, checkpoint/tree hashes,
matrix controls, endpoint comparisons and review receipts.

The audit inventoried 665 saved tensors, examined substantial raw numeric slices,
and parsed 15 LightGBM files containing 600 trees each. All floating tensors in the
four primary neural artifacts were finite. There was no training, model execution,
activation collection, weight edit or new ranking evaluation.

Weight-first hypotheses were [recorded before semantic checking](weight-reading-predictions-2026-11-07.md).
The main reader had read project overview documentation, so the study was not fully
blind. A separate weight-only reader avoided implementation, configs, prior results
and old analyses. Another reviewer checked coordinate meanings in the frozen W1
source after predictions were recorded. Existing November 3 weight analyses were
located but not opened. Training logs were examined after the user extended the
request to overfitting and recursive generalization.

The [protocol](weight-reading-protocol-2026-11-07.md) preserves that order and its
later scope amendment. Measurements and corrections are also recorded in
[ABLATIONS](../experiments/2026-11-07_legacy_weight-first-checkpoint-reading.md).

## Audited checkpoints

W1 was the best recorded submitted system at the audit date. `v3_mined8x` was a
selected research inverse, not a newly adopted submitted system. Pending forward-v4
work had no efficacy result and was not substituted for the incumbent.

| Role | Repository path | Saved weights / update | Floating coordinates |
|---|---|---|---:|
| Research inverse | `runs/inverse/v3_mined8x/best.pt` | EMA / 6156 | 37,969,738 |
| Submitted inverse | `runs/inverse/v3_frag/best.pt` | EMA / 5130 | 37,969,738 |
| Submitted forward | `runs/forward/v2/best.pt` | EMA / 5180 | 6,614,544 |
| Submitted forward readout | `data/models/readout_fwd_v2_g.pt` | Five folds; update not recorded | 6,890 |

SHA-256, in the same order:

```text
7073e34b02752e7879197e69b5ceb42f781b1afd2fb8af49e65b5d6231a611f9
844936b437742a5db9aa3fc191ade000964e5b0de919f25af34a3d274da803f7
e8a7d6f43cea866c33f735410274ab9a4eeb45ce1d763ea49ad31e02c0171a74
5c4078a7f3bb976f5a50e01949706ab6823e2aed56fb6ba678901efae5badec5
```

The [W1 manifest](../../data/kaggle/casmi-overlay-v10-guided/casmi-overlay.json)
binds the submitted components. Semantic checks used
`data/kaggle/casmi-overlay-v10-guided/src/casmi/`, not the changing live model source.
The old checkpoints lack complete training-source and common-initializer hashes.
Matching names/shapes supports the research inverse's coordinate interpretation,
but does not prove byte-identical historical producers. Differences between the two
inverse checkpoints are endpoint differences, not measured training updates.

Unless stated otherwise, weight numbers below refer to `v3_mined8x`, forward `v2`,
and the submitted five-fold readout.

## Inverse mass representation

`spec.peak_in.0.weight` has shape 384×258. Four 64-column input-energy profiles have
correlations .898–.985. Their recurring maximum is index 30: columns 30/94/158/222
have norms 3.1563/2.9782/3.1064/2.9269. The conditioning map repeats the maximum at
columns 30/94, with norms 5.6901/5.7547.

The independently verified banks are sine/cosine encodings of peak m/z, neutral
loss and precursor mass. Index 30 has an analytic period of 1.00113 Da on the
.001–2000-Da grid.

| Frequency index | Period, Da | Peak-mass energy | Neutral-loss energy | Precursor energy |
|---:|---:|---:|---:|---:|
| 30 | 1.00113 | 8.03% | 9.65% | 9.50% |
| 11 | .01259447 | 5.66% | 6.19% | 5.99% |
| 27 | .50169691 | 5.22% | 4.70% | 5.67% |
| 13 | .01996239 | 4.90% | 3.38% | 1.25% |
| 20 | .10007532 | 4.41% | 2.77% | 7.69% |

Energy means squared first-layer weight norm within the corresponding Fourier
bank, not feature contribution on actual spectra. The same indexed scales are
selected without copying their representation directions: mean matching-column
cosines are .0168 between banks 0/1, .0035 between 0/2, and .0011 between 2/3.

Interpretation: a shared nominal-mass/mass-defect representation is plausible.
Systematic mass calibration or rounding could affect it. However, many other
periods retain energy; the weights do not establish exact-mass aliasing or deficient
resolution. The incumbent inverse has a similar profile, but shared training context
prevents treating it as an independent replication.

Semantic reference: staged `inverse/model.py:110,157,168`.

## Fragment evidence and annotation channels

### Compact code dictionary

`cross.frag_in.weight`, 41×256, has 58.54% of squared weight energy in its leading
singular direction and 93.66% in its first four. Participation rank is 2.357 and
energy-entropy rank 3.476. Centering reachable rows leaves the concentration; it
is not explained by reserved zeros or a shared offset alone. The row mean accounts
for only 6.90% of raw energy.

Codes combine cut count, hydrogen shift −2…+2 and two ion-delta slots. Slot 0 is
protonation/deprotonation; slot 1 is the adduct carrier and can be physically
redundant with slot 0. The leading component distinguishes combinations rather than
just cut complexity: row 13 projects to −3.018 and row 30 to +3.130. Component sign
is arbitrary and is not a final preference.

The initial hypothesis of a broadly ordinal support/penalty axis was too simple.
A compact categorical evidence dictionary is better supported. Continuous fragment
states and later attention still carry information, so the dictionary's low rank
does not establish a whole-model bottleneck on ambiguous isomers.

Rows 31–40 are exactly zero in both inverses. They encode three-cut matches, while
the selected recipe requests at most two cuts and initializes this embedding at
zero. They are unreachable reserve rows, not failed learning.

Semantic references: staged `inverse/fragments.py:193`, `inverse/annotate.py:65`,
`inverse/model.py:363`.

### Mass-error channel

Column 69 of `cross.ann_in.weight`, 256×70, has norm 9.3488, versus 3.9133 for the
next-largest column. It holds 21.04% of matrix weight energy, distributed across
many output coordinates rather than one enormous scalar.

This column receives signed mass error. Stored annotations use 0.1-ppm units and
are divided by 100: the input is error_ppm/10. Its column norm per ppm is therefore
.9349, not 9.3488. This is a substantial mass-consistency channel, but raw weight
energy does not establish a harmful shortcut without input scale, covariance and
downstream effects. A matched calibration intervention is the discriminating test.

Semantic references: staged `inverse/annotate.py:118`, `inverse/model.py:293`.

## Forward readout and candidate-list dependence

The readout's middle matrix `h.2.weight` is 32×32. Across all five folds, the final
score vector places 96.40–98.62% of its squared norm along that matrix's leading
left singular direction. Input column 2 has the largest first-layer column norm
and largest absolute coefficient in a score-oriented linear-composition proxy in
every fold.

| Fold | Middle-matrix leading energy | Score-vector energy along that direction | Input-2 norm | Likelihood coefficient a |
|---:|---:|---:|---:|---:|
| 0 | 73.56% | 98.62% | 2.251 | 1.1490 |
| 1 | 73.62% | 97.75% | 2.223 | 1.1380 |
| 2 | 55.85% | 97.18% | 2.434 | 1.1203 |
| 3 | 66.69% | 98.24% | 2.308 | 1.1534 |
| 4 | 71.51% | 96.40% | 2.270 | 1.2043 |

Input 2 is `tanh((candidate peak density − best candidate peak density)/8)`, using
gate-free log-density relative to uniform. It is 0 for the best supported candidate
at a peak and approaches −1 for poor support; unsupported peaks receive −1.

The other inputs are two absolute-density transforms, candidate support fraction,
relative peak mass, neutral-loss mass, relative intensity and an isotope flag.
The head has two GELUs and a separate likelihood residual; peak contributions use
normalized square-root intensity. Linear weight products favor increasing input 2
in every fold, but omit both GELUs and are not input gradients or monotonicity proofs.

This is a consistently learned candidate-relative evidence direction. Adding a
candidate can change the best density and support fraction for every existing
candidate. A nonlinear readout can therefore change their ordering under list
expansion. The relative transform also compresses large deficits: −24 log units
maps to about −.995. Absolute density and the likelihood residual retain other
information. Neither a candidate-list attack nor saturation-driven ranking failure
was measured in this audit.

Semantic references: staged `forward/readout.py:67,111,138,190`.

## Forward fragment and formula computation

### Shared fragment propensity and ion contrasts

`item_out.weight`, 42×128, has 44.68% of squared energy in its mean row. Raw
participation rank is 4.394; after row-centering it is 13.673, with energy-entropy
rank 19.939 and 35 directions needed for 99% of centered energy.

The common component is not generally a harmless softmax gauge. Logits are capped
per fragment, same-formula fragments are pooled, and normalization spans all valid
formula/item entries in a spectrum. A common shift across one fragment's ion slots
can change its abundance relative to other fragments. Removing this component could
delete useful fragment propensity.

The four forward pooling queries are distinct: norms .790–.860, off-diagonal
cosines −.107…+.204, participation rank 3.753/4. This rejects identical query-vector
collapse, not identical attention behavior on actual atom states.

Semantic reference: staged `forward/model.py:480`.

### Counts and presence

The 32 formula columns encode 16 `log1p(count)` fields followed by 16 presence
indicators, ordered C,H,N,O,P,S,F,Cl,Br,I,Si,B,Se,Na,K,As. The initial prediction
that the halves represented fragment/complement composition was falsified.

Paired column cosines are:

```text
C −.449  H −.522  N −.618  O −.674  P +.223  S −.812  F −.781  Cl −.813
Br +.401 I +.717 Si +.937 B +.956 Se +.777 Na −.134 K +.002 As +.755
```

The map can represent an element's first appearance separately from further copies.
For example, coordinate 0 has sulfur-count/presence coefficients about +.928/−.484:
its isolated sulfur contribution is about +.159 for one S and +.535 for two S.
This is local affine computation, not an identified sulfur detector.

If an element only occurs with counts 0/1, `log1p(count) = log(2) × presence`;
the two weights are not separately identifiable on those inputs. Small Na/K columns
do not establish failures on that chemistry without occurrence and alternate-path
evidence.

Semantic reference: staged `forward/model.py:357`.

### Measurement calibration

| Domain | Sigma, ppm | Negative offset, ppm | Positive offset, ppm |
|---|---:|---:|---:|
| timstof | 9.5287 | −.8653 | +1.5096 |
| qtof | 10.6598 | −1.3002 | −.6690 |
| orbitrap | 1.7794 | −1.5491 | −.4799 |
| itft | 2.1439 | −.3789 | −.0298 |
| iontrap, qqq, unknown, other | 4.0000 each | 0 each | 0 each |

Absolute sigma is .000275975 Da. The variance is
`(sigma_ppm × mz × 1e−6)^2 + sigma_abs^2`. These are learned density widths, not
independent instrument-error measurements. Broader widths might reflect noise,
heterogeneous supervision or imperfect ion hypotheses.

The four exact-default domains are excluded by the high-resolution recipe. Their
unchanged calibration is not a demonstrated competition-domain failure.

Semantic references: staged `forward/model.py:505`, `data/domains.py:7`.

## Capacity and numerical constraints

| Research inverse component | Floating coordinates | Share |
|---|---:|---:|
| Fingerprint path | 19,407,104 | 51.11% |
| Spectrum path | 11,307,392 | 29.78% |
| Molecular graph | 4,754,888 | 12.52% |
| Cross path | 2,368,769 | 6.24% |
| Molecular output projection | 131,584 | .35% |
| Retrieval scale | 1 | <.01% |

Parameter allocation does not establish predictive contribution or runtime cost.

| Weight map | Participation rank | Energy-entropy rank | Directions for 90% / 99% energy |
|---|---:|---:|---:|
| Spectrum output | 82.746 | 109.171 | 91 / 165 |
| Molecule output | 74.170 | 98.149 | 83 / 148 |
| Spectrum-transpose × molecule | 39.806 | 58.672 | 53 / 92 |

These are linear weight geometries, not activation ranks or retrieval-capacity
bounds. Preceding nonlinear states, normalization, covariance and output biases
matter. Spectrum/molecule output bias norms are .702/.981.

The seven 256-column blocks of the forward fragment MLP have squared weight
energies `[193.775,213.887,182.725,162.498,35.620,12.753,134.893]`. Without input
covariance, weaker blocks cannot be called ignored evidence.

No complete floating tensor is zero. Inverse top-ten MLP norm-product fractions
are about 1.2–1.4% for spectrum blocks and 2.1–2.3% for graph/cross blocks; the
largest 12 cross-score coefficients hold 10.15% of that row's energy. These checks
do not identify a single-coordinate obstruction or rule out harmful distributed
circuits. Q/K normalization also prevents interpreting raw head norms as attention
temperatures.

Between the two inverse endpoints, graph-distance/bond-bias cosines are .99819/.99775,
peak-input cosine .57107, annotation-input cosine .38983, and second fingerprint-map
cosine .21445. Missing common-initializer binding prevents interpreting these as
the updates responsible for improved performance.

## Submitted ranker trees

Direct text parsing covered all 15 fold files in:

```text
data/models/ranker_v3_frag_hn_nosid
data/models/ranker_v3_frag_hn_nosid_g
data/models/ranker_v3frag_g_s2
```

| Name-based family | Ordinary stage 1 split gain | Guided stage 1 | Stage 2 |
|---|---:|---:|---:|
| Inverse | 47.74% | 46.44% | 8.75% |
| Forward | 0% | 0% | 60.25% |
| Database priors | 30.60% | 28.17% | 13.89% |
| Analogs | 16.14% | 14.48% | 10.04% |
| Generation provenance | 3.66% | 8.89% | 5.71% |
| Remaining families | 1.86% | 2.02% | 1.36% |

Readout aliases account for 54.53% of stage-2 training split gain:
`fwd_readout_pct` 27.17%, `fwd_readout` 23.06%, `fwd_readout_gap` 3.96%.
Every stage-2 first root splits on `fwd_readout_pct`, with thresholds .8523–.9165.
Every guided-stage-1 first root uses `xe_max_gap`.

Database and route variables are substantial routing inputs. Guided-stage-1
examples: `np_likeness` 9.39%, `log_pc_synonyms` 6.85%, `guided_routes` 4.39%,
`guided_kind` 2.08%. These motivate novelty, database-composition and route tests.
Training gain is not causal importance; correlated aliases can exchange attribution,
thresholds are path-conditional, and first roots do not summarize whole ensembles.
Hashes, grouping rules and raw first-tree leaf/threshold arrays are in the JSON.

## Overfitting evidence from saved telemetry

All scalar tags are retained: 36/36 for v3_frag, 72/72 for mined8x, 41/41 for
forward. Each run has one event file and no repeated scalar steps. Each inverse has
seven validation and 71 training records; forward has 43 and 63. These counts are
telemetry records, not population sizes.

Inverse MRR below is historical **untruncated midrank RR averaged over spectra**,
not expected-tie RR@25 or deployment MRR. Ordinary and hard-decoy panels are distinct
candidate protocols. Flat `val_mrr` and regrouped `/inv` alias joint scoring when
the cross head exists; regrouped tags without `raw_` denote EMA.

| Run / exact tag | Reference value @ update | Final value @ update | Change |
|---|---:|---:|---:|
| forward `train/nll_per_spectrum` | .601670 @ 5100 | .556529 @ 6300 | −.045141 |
| forward `val/ema_val_ll` | −1.373019 @ 5180 | −1.388463 @ 6364 | −.015444 |
| forward `val/val_ll`, raw maximum | −1.388943 @ 5032 | −1.402040 @ 6364 | −.013097 |
| forward `val/val_ll`, EMA selection step | −1.406531 @ 5180 | −1.402040 @ 6364 | +.004491 |
| v3_frag `val/ema_val_mrr` | .760536 @ 5130 | .758232 @ 7182 | −.002304 |
| v3_frag `val/val_mrr` | .747185 @ 5130 | .755293 @ 7182 | +.008109 |
| mined8x `mrr_val_hard/inv` | .691899 @ 6156 | .686522 @ 7182 | −.005376 |
| mined8x `raw_mrr_val_hard/inv` | .684609 @ 6156 | .684074 @ 7182 | −.000535 |

**Strongest signal: late forward EMA density overfitting.** Online training NLL
improves while selected EMA validation LL deteriorates. Sampling and selection
uncertainty are unquantified. Raw validation is a noisy plateau: comparing its
favorable maximum to the final point overstates evidence of a sustained raw decline.
EMA explained intensity changes only .641274→.640010 over updates 5180–6364.
No forward ranking trajectory is saved. Neither exact-example memorization nor
poorer ranking follows from these likelihood records. Training loss is an online
raw-model batch statistic, not an EMA training-set evaluation; no numerical
train–validation gap is computed.

**Inverse behavior is narrower.** v3_frag raw joint ranking improves after EMA
selection. Raw cross MRR declines only in the last interval, .766205@6156→.763181@7182,
while train cross CE improves .151311@6100→.123910@7100. Mined8x raw hard cross MRR
improves .691709→.695909 over 6156–7182. Several raw retrieval ranks improve too.
Rising CE with improving ranks is compatible with confidence/margin changes, not
proof that useful chemistry is being overwritten.

Earlier ABLATIONS overfitting verdicts for v2 recipes and `v3_hard8_e180w03` must not
be transferred to these checkpoints. Exact tag points, event/config hashes and all
gradient/noise/logit/measurement telemetry are in the evidence JSON. Historical
producer bytes, per-query errors and evaluation population sizes are not fully
recoverable from scalar events.

### Within-run endpoint weights

Best/final EMA comparisons require equal saved configs and baseline-specific EMA
tensor order/count/shape checks: 243 floating tensors per inverse and 140 forward.
Do not generalize that serialization mapping to centered forward architectures with
averaged floating buffers.

| Run | Best→final updates | Selected group relative Frobenius drift |
|---|---|---|
| v3_frag | 5130→7182 | spectrum 18.66%; fingerprint 7.16%; graph 16.49%; cross 23.01% |
| mined8x | 6156→7182 | spectrum 6.17%; fingerprint 2.31%; graph 5.47%; cross 7.32% |
| forward v2 | 5180→6364 | graph 10.59%; conditions 4.37%; other heads 11.02% |

Forward absolute mass width narrows about 2.01%; most ppm widths change little.
Updates are distributed, with no demonstrated catastrophic width collapse or group
identified as the cause of dev drift. These comparisons span different intervals;
parameter drift is not activation drift or a percentage of performance loss.

## Recursive generalization

Both requested articles were read in full:
[Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)
and [Neural Networks Are Already Clean](https://already-clean.goodfire.com/).
The first motivates direct weight inspection with behavioral checks; the second
proposes temporal branching through related responses as an explanation for some
apparently mixed neurons. Neither establishes a CASMI mechanism.

**CASMI status: not established.** Each audited run retains only best.pt and
last.pt, with no dense checkpoint sequence or native-neuron response history in the
inspected artifacts. Two parameter endpoints cannot show the order of semantic
branching. Shared frequency scales, compact fragment codes and relative-evidence
routing are concrete reusable mechanisms to investigate, not observed developmental
histories. The sulfur count/presence example is static composition, not branching.

A discriminating test would follow fixed native FFN units through same-run
checkpoints, using strong positive and negative preactivations, upstream inputs and
downstream readers on chemistry-matched examples. Predict the next related cases and
near misses before inspecting the next checkpoint; use identity-disjoint molecules
and acquisition controls. An endpoint SVD or top-example list does not settle the
temporal claim. Overfitting and branching remain separate questions.

## Red team and review corrections

| Initial explanation or concern | Check and disposition |
|---|---|
| Zero fragment rows imply unlearned chemistry | Rejected: unreachable three-cut reserves |
| Formula halves encode fragment/complement | Falsified: count/presence fields |
| Common forward output is a removable gauge | Rejected: can control relative fragment propensity |
| Low raw output rank establishes ion collapse | Not established: much richer centered spectrum; activation distribution unknown |
| Annotation-column energy establishes a shortcut | Not established: units correction and covariance/downstream effects required |
| Near-1-Da preference establishes aliasing | Not established: other scales and evidence paths remain |
| Readout is effectively a rank-one linear model | Rejected: two GELUs and likelihood residual remain |
| Similar head norms prove healthy attention | Rejected: Q/K normalization and state distributions matter |
| Selected-to-final raw forward drop proves sustained decline | Qualified: favorable-maximum selection; full raw trace is noisy |
| Telemetry reader retained all scalar tags | Initial mismatch accepted and fixed: filtering removed; all 149 tags now retained |

Independent weight-only and semantic red teams completed. Fresh sub-review reproduced
key tensor calculations, independently decoded events, checked hashes/endpoint
arithmetic and reviewed the expanded claims. No material quantitative or semantic
defect remained. Dark rendering, five SVGs, the 665-entry filter and lazy numeric
expansion were checked in a background browser. No causal intervention or new outer
ranking test was performed.

## Next tests in priority order

1. **Candidate-list dependence.** Freeze queries/checkpoints and existing scored
   candidates; add/remove controlled distractors while retaining truth. Recompute
   readout only. Measure existing-candidate pairwise reversals, support fractions,
   relative-density saturation and present-truth expected-tie RR@25. Keep all-query
   and present-truth denominators separate.
2. **Calibration sensitivity.** Apply matched plausible ppm shifts with consistent
   formula reannotation. Compare full response against an annotation-69-only
   diagnostic intervention. Measure same-formula margins and rescues/losses.
3. **Shared propensity versus ion contrasts.** Measure activation-weighted shared
   and centered item-output contributions. Perturb separately while preserving cap
   and global normalization; inspect likelihood and same-formula ranking.
4. **Fragment ambiguity.** Measure occurrence-weighted code geometry and final
   margins by matched-code family, retaining continuous fragment-state paths in
   controls. Separate sparse supervision from representation insufficiency.
5. **Capacity allocation.** Measure branch covariance/contribution before proposing
   a full capacity-reallocation contrast. Parameter count and raw norm are not
   latency or ranking bottleneck measurements.

These are discriminating proposals, not completed experiments or adoption decisions.
Future model experiments require the [validation contract](../validation.md), frozen
query/identity and candidate hashes, checkpoint/source/selection bindings and mlq
admission. Fixed-pool ranking, retrieval recall and full-chain MRR answer different
questions.

## Reproduction and numerical definitions

Run from the repository root. Static tensor calculations use at most two CPU
threads; none of these scripts constructs or executes a CASMI model.

```bash
.venv/bin/python scripts/weight_reading.py --out data/tmp/weight_reading_20261107 \
  runs/inverse/v3_mined8x/best.pt runs/inverse/v3_frag/best.pt \
  runs/forward/v2/best.pt data/models/readout_fwd_v2_g.pt
.venv/bin/python scripts/weight_reading_controls.py
.venv/bin/python scripts/weight_reading_trees.py
.venv/bin/python scripts/weight_reading_training.py
.venv/bin/python scripts/weight_reading_endpoints.py
uv run --no-project --with matplotlib python scripts/render_weight_reading.py
```

Full per-tensor statistics: `data/tmp/weight_reading_20261107/tensor_audit.json`.
Other raw outputs there: `independent_controls.json`, `tree_controls.json`,
`training_controls.json`, `endpoint_controls.json`. Portable outputs and standalone
SVGs live beside the HTML report in `reports/`.

For singular values s and p = s²/sum(s²):

- Stable rank = sum(s²)/max(s²).
- Participation rank = sum(s²)²/sum(s⁴).
- Energy-entropy rank = exp(−sum(p log p)).

These are weight-energy measures, not algebraic or activation ranks. Principal
quoted small-matrix controls use float64; float32 inventory summaries can differ
in last digits. The report retains artifact hashes and the falsified predictions
so future analysis can test mechanisms without inheriting an unsupported story.
