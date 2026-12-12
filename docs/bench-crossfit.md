# Held-panel calibration and scaffold-fold evidence

## Recommended first design

Fit each component once under the joint series guard, score both held
arms on the same signed served roster, then cross-fit the calibration
and readout over held chemical families. Both arms are out of sample
for each component whose complete fit, selection and teacher lineage
passes the guard. This directly tests overconfidence from component
memorization. Add training-query cross-fitting when a downstream
learner needs these scores on its own training bags.

| Design | Leased GPU-h | What the comparison supports |
|---|---:|---|
| One fit per component and nested held-panel fusion | About 5–13 from scratch, or 5–14 carrying the full clean W1 donor refit | Paired comparisons and fusion on spectra and families excluded from all base components. Learning and model selection use the held protocol below. |
| Five-fold OOF on 2,000 training donors | About 16–34 including the same held reads | Calibrates a stack on training-roster rows with out-of-sample scores for every channel. Donor selection and external transfer still need independent confirmation. |
| Dense OOF for every measured bag | About 400–1,560 before external or deployment scoring | Produces out-of-sample features for training-roster consumers at corpus scale. Current dense F and paired writer work dominates the cost. |

Previous end-to-end prices from scratch were 35–40 GPU-min inverse, 23–26 F,
21–32 kin2 plus omni, and 88–114 c2 including cleanup of its
synthetic lineage with the same clean F. This is about 2.8–3.6
GPU-h for the four components. The full W1 reference also includes
legacy donor features and LightGBM fits, bringing model work to
3.2–4.4 GPU-h with omni and c2. Credit existing checkpoints only
after their guard and teacher receipts match the study. The common
held read is roughly 2–8 GPU-h from the two complete known-formula
rosters, before adjusting for native formula hypotheses and admitted
writes. The nested scalar mixer uses CPU. Allow .2–.9 GPU-h for
one nested peak-head family on cached raw densities or a fixed
window of training negatives. Count actual cells before admitting it.

### GPU admission and the one-hour target

The current rates do not support the one-hour target. This table
distinguishes charged time from extrapolated resident work and scoped
operation floors. Matrix floors assume the 5090's theoretical 209.5
TFLOP/s for dense BF16. They omit other mandatory operations, host
transfers, checkpoint writes and selection. Use actual usable bandwidth,
mandatory operator counts and scratch size to complete the floor for
each proposal. Admit a new lease only after a real CPU run through final
output and agreement on its measured gap. The inverse fit is held.

| Work | Current price | Scoped floor and remaining work |
|---|---|---|
| Inverse fit, 6,769 updates | 19.23 resident min at 170.46 ms/update after the final-query SDPA change. The 35–40 leased-min estimate predates production profiling of the sealed recipe. | Useful matrices take at least 4.14 min. Current padded matrices take at least 5.53 min. Bucket graph and peak lengths and price exact input transfer (81.65 MB/update today), graph setup and result writes. Trace the remaining reductions and materialized gradients. Peak allocated 14.05 GB, single lease. |
| Forward fit, up to 8,160 updates | About 8.3 resident min at 61 ms/update. Closest completed legacy schedule was 22.8 leased min for 6,364 updates. Same-shape AOT reuse hits 12/12 and still takes about 21–23 s at startup. | Main matrices take at least 2.04 min for the full schedule. Representative pinned transfer and pair/fragment kernels take 5.6 and 2.5–3 ms/update. Reduce variable-shape padding and preserve cache keys across slices. The measured FiLM hoist has no gain. Allocated peak varied from 10.45 to 17.60 GB across profiles. |
| KIN2 and full Omni fits | Legacy price 21–32 leased min combined. At 16,400 KIN2 and 2,822 Omni updates, recent 30.55 and 82.30 ms controls imply 12.2 resident min. Full Omni cold setup measured 768 s. | KIN2's representative main matrix floor is 4.47 ms/update, or 1.22 min at 16,400 updates. A separate padded-shape census estimates 8.11 ms for KIN2 and 10.90 ms for one Omni epoch, or 2.22 and .51 min respectively. Cross-slice cache persistence must preserve native results. Reuse static graph and fragment inputs. Price the fit with the additional Zenodo veto because the archived KIN2 parent is exposed by formula. |
| Writer fits, ws0 → c0 → c2 | 18,000 native updates. Archived fits used about 52 leased min, of which 38.70 min elapsed during updates and 3.95 min were loader waits within those windows. | The current padded shapes require at least 19.42 min for the counted dense projections, attention and NorMuon matrices. With d=512 and eight decoder blocks there are 58.72M projection FLOPs per decoder token before cross-memory K/V and attention. Eliminate masked memory and token padding, and use the single valid memory slot for formula-only attention. Reuse warm programs across slices and preserve the three loss groups. |
| Regenerate writer synthetic rows with clean F | Full legacy generation was 32.72 leased min, 8.77 GPU min across 8.38M usable drawings. Scaling to the current planned 1.814M-row union gives about 7.1 leased and 1.9 GPU min before fixed costs and condition deduplication. | At most 3.629M condition draws on the schedule union before the final scaffold mask and slot deduplication. Count exact supported drawing-plus-condition and fragment slots. Keep static graph and fragment packs across branches, then generate only reachable conditions with the terminal clean F. Used conditions and templates must be embargo-clean. |
| Held inverse read | On the 36.520M known-formula proxy, about 5.8 resident min at the native pack's 105k drawing–scan pairs/s. The complete served path additionally evaluates predicted formulas and guided drawings. Base reads in the two native first-128 runs scored 6.98M and 6.81M pairs in 131.5 and 76.0 leased s. | The sampled base profile's 22.81 TFLOP per 68,555 cells gives a roughly 58 s matrix floor on the proxy at the same shape mix. 18.42 TFLOP is genuinely cross-pair work in that profile. Reuse model-specific projected candidates and spectra, retaining peak/atom interactions and witness features. Price native base and guided lists separately. |
| Held F and optional F peak read | First-128 native Enveda used 134.95 leased s on 274,795 F cells, 103.65 s in the model and 9.62 leased s in peak readout. The 7.082M known-formula cap-500 proxy is about 58 leased min at the first rate or 16 min at the older donor rate. Both reflect their native shape mix. | The pilot counts 96.45 TFLOP in padded graph/fragment projections plus 7.28 TFLOP in pair projections. They require at least .50 s at peak BF16, with attention, pooling, FP32 logits, peak matching and mandatory data movement additional. Run the fragment projection once per drawing and emission once per exact condition. The proxy contains 5.517M conditions and 7.082M scan likelihoods. Price full-arm fragment and peak-match counts and optional readout separately. |
| Held KIN2/Omni read | The archived KIN2 first-128 Enveda cut scored 63,961 candidate–bag rows in 161.0 leased s. Its 124.4 s graph setup dwarfed 4.77 s arithmetic. An older 808,591-row read spent 40.41 s in arithmetic. | Reuse static graph and fragment encodings within each checkpoint and shared scan evidence within each bag. Reuse identical emission only with the same condition and model. Candidate/scan emission matching and full Omni readout are still required. Count actual per-cell fragments and observed edges for both arms, including the added readout shapes. The two timings do not price a complete full Omni read. |
| Held c2 conditional, prior and optional writes | Native first-128 Enveda used 52.50 + 12.93 leased s for shortlist and written-row teachers, plus 48.71 s for 512-draw generation. Teacher and sampler scale to about 34 and 25 min at the same per-bag rates across both arms. | The pilot teacher has 376.32 TFLOP of useful decoder linears plus 10.8 TFLOP of shared cross K/V projections, down from 86.4 TFLOP when repeated. The sampler has 159 TFLOP of useful token linears over 2.709M live row-steps. These projections take at least 1.85 s and .76 s for the two pilot phases. Count unique hypotheses, spellings and tokens. Preserve generation draws and restore archived token tables only when every bag, drawing and weight binding agrees. |
| Nested scalar and peak readout | Scalar is CPU-only. The peak fit and read previously allowed .2–.9 GPU-h as an unvalidated range. | Freeze the exact cached peak arrays, negatives and fold roles. Count unique peak-edge cells and reuse the raw emission across folds. Fit small CPU calibration first. A learned peak head needs separate fit, read and resident bandwidth prices. |

Optional clean W1 donor-ranker reconstruction adds a 41.916M-pair
inverse base read, about 6.7 resident min at 105k pairs/s with a 66.6 s
sampled matrix floor. Its guided inverse, F shortlist and optional peak
head also need their own signed denominators. Both LightGBM fits and
masked reference features use CPU. Charge shared raw outputs once
across the stack and the baseline when model, data and scope match.

The signed blind work census joined the native acquisition arrays to
the known-formula roster by `molecule_id`. Both arms cover 7.632M
disjoint physical drawings and 23,873 scans. The full formula windows
yield 36.520M drawing–scan cells and 30.986M drawing–condition cells.
The cap-500 proxy has 1.379M drawings, 7.082M scan cells and 5.517M
condition cells. Its inputs give zero exact repeat conditions on Enveda
and 47% reuse on NP. The keys use the model's float32 precursor and
full finite collision-energy vector, adduct, library, domain and
polarity. Treat the collision-energy vector as conservative because F
reads summaries. Copies of predicted formula lists, written candidates,
and bags with their own peak matches require a separate native census.
The lead admitted the expanded-guard inverse fit as the first dependency.
The revised prepared shape has 6,727 updates and its fresh fit uses the
final-query shortcut only during training. Held reads wait for replay
qualification. The other model and read prices still need admission.
[Blind census](../data/tmp/bench_20261120/series-work-v1.json) ·
[GpuFast profiles](../data/tmp/gpufast_20261120) ·
[Native pilot phase costs](../data/tmp/bench_20261120/incumbent/enveda-series/00000-00128/phase-costs.json) ·
[Zenodo model audit](../data/tmp/bench_20261120/zenodo-audit/receipt.json)

### Nested evaluation and precision

The two signed membership tables have 2,000 unique keys, scaffolds
and formulas each, with zero exact overlap between arms. The current
within-arm maps contain 2,000 Enveda and 1,975 NP clusters. Build a
joint family map from verified cross-arm copy and similarity links.
Freeze the component recipes and candidate orders before exposing
fusion labels. Use five outer folds of these families and four inner
folds for small choices such as penalty or calibration width.

If a learned peak readout feeds the fusion, obtain its outer-training
predictions by inner cross-fitting. Fit the outer readout on all of
that outer-training complement and evaluate it and the learned fusion
on the matching outer held families once. Pool the paired predictions
for uncertainty within each arm. Also read one-arm-to-the-other
transfer. Independent scalar sources can enter directly because their
weights were trained outside both arms.

About 2,327 outer-training and 1,862 inner-training families are
available after reservation and joint closure.
Use nested learning curves at 200, 400, 800, 1,600 and all available
families, matched across scorer variants. Start with a regularized
few-weight evidence mixer and a separate population prior. Compare
the fitted gain, fold-to-fold dispersion and proper calibration loss.
Each bag contributes one truth and clustered inference counts families,
even when a roster has thousands of drawings. The existing unweighted MDE is .016–.019 RR
per arm at paired SD .25–.30. Obscurity weighting reduces effective
clusters to 77.8 Enveda and 804.9 NP, with MDE .079–.095 and .025–.030.
Report the broad unweighted result and these sparse strata separately.
The current arms consist of catalogue-present truths. Formula and
roster misses can be measured, while an absent-truth gate needs genuine
absent examples and a C1 transport claim needs independent references.
[Cluster and precision receipt](../data/bench/series-guard/weights-v3/report.json)

### Confirmation and when to buy training OOF

The random holdback reserves 900 closed families, 450 per arm.
They cover 450 Enveda and 512 NP bags. The remaining 2,909 families
provide five development folds. All families represented by either
native first-128 pilot stay in development. Historical dc2 evaluated
an existing exposed checkpoint on both arms before reservation.
Families are ineligible for confirmation if they enter training, fitting,
weighting or selection of a shipping variant, or if their per-family
outcomes are read by the researchers making those choices. The
evaluator alone opens sealed membership and releases confirmation
aggregates. The ideal family-weighted MDE is .023–.028 pooled at paired
SD .25–.30. With uniform bag weights, the per-arm MDE is .033–.040 on
Enveda and .039–.047 on NP, whose 512 bags have 318 effective families.
This holdback measures adaptive fit within the same collection design.
[Role freeze](data.md#candidate-scorer-bench)

The signed external Zenodo confirmation has 110 keys, 109 formulas
and 450 spectra with median 18 peaks. Its keys and formulas are
disjoint from both arms, and 107 keys are catalogue present. Ideal
MDE is about .067–.081 at this size. The guarded inverse and F inputs
pass the separate embargo. The archived F, c2 and KIN2/Omni families
have same-formula exposure in fit or teacher roles. Keep Zenodo as an
independent low-peak check for clean replacements. [Role audit](../data/tmp/bench_20261120/zenodo-audit/receipt.json)
A larger independent confirmation can be built from the WFSR and
Tübingen standards collections. The earlier census found 1,170
eligible catalogue keys across about 1,064 formula groups before
final copy review. They use Orbitrap acquisitions and need their own
whole-source and copy guard. The previous key and formula projection
removed 148,368 nominal W1 spectra, so currently signed checkpoints
would need new exposure qualification. The MetaSci timsTOF candidate
still needs stock and energy provenance. [External membership](../data/splits/panel_enveda_ext_frozen.parquet) ·
[Whole-collection census](bench.md#independent-cross-domain-arm)

Training-query OOF is required when training a donor-roster stage-two
ranker, a feature-based gate, or a distillation target that learns from
frozen component scores on those same training rows. It is also the
right sample for estimating what those components get wrong away from
their fit chemistry. The raw-spectrum/graph discriminative judge,
chemistry-based roster construction, and c2's own differentiable
likelihood or ranking objective can train without a corpus of
external model scores. A panel-only mixer and an analysis of the two
held arms can reuse the single clean fit. Start there and buy OOF on
the exact training rows consumed by the first score-dependent learner.

### Two-fold writer outputs for training rosters

The current signed roster contains 307,509 training bags under the
original series guard. This is the price denominator before rebuilding
the training bags for the whole-source overlay. Freeze two disjoint
physical family folds, including aliases and acquisition copies. The
writer fit for one fold emits the other fold's bag outputs. Its train,
selection, acquisition templates, synthetic teacher and structure-prior
roles need the same exclusion. A full-training c2 has already used both
halves. A half-trained checkpoint can seed a later full-data deployment
fit after the two sets of OOF writes are frozen, if the deployment
recipe permits that initialization. That reverses the dependency and
preserves the held write provenance. The unchanged from-scratch full
recipe can share static packs, program caches and certified fold-safe
teachers or priors. [Signed roster](../data/roster/v1/manifest.json)

| Work | Exact or measured anchor | Price before fold-specific exclusions and hardware qualification |
|---|---|---|
| Two writer fits with full 12k → 3k → 3k schedules | 36,000 updates, 38.84 min counted padded matrices, attention and NorMuon floor | 69.5 min resident excluding loader, about 104 min at archived leased rates |
| Two writer fits with half schedules | 18,000 updates total, 19.42 min for the same counted floor | About 34.8 min resident and 55–70 leased min, with unmeasured writer quality |
| Synthetic targets for both fits | The signed full guarded preparation requests 3.096M distinct drawing/condition cells. The legacy 16.76M-condition build used 526 GPU-s inside synchronized scoring and selection and 1,963 leased s. | At the full guarded cohort size per fold, about 3.2 active and 12.1 leased min for both. Recount exact cells under each fold before use. Add fold-safe F fits unless a verified teacher already excludes both recipients. |
| OOF writes at one 512-draw hypothesis per bag | 157.445M sampled trajectories. The native 128-bag replay had 2.709M live token steps, 159 useful TFLOP, 27.772 device s and 48.712 leased s. | .506 GPU-h for useful decoder token projections alone at peak BF16. Around 18.53 device and 32.51 leased GPU-h at pilot rates. Multiply by the actual total eligible hypotheses per bag. |

Preserving both writer schedules yields 1.15 GPU-h for the counted
fit and generation arithmetic alone, before synthetic targets, F,
additional kernels, transfers, data staging and writes. The half schedule
brings those scoped terms to .83 GPU-h. For inference, batch independent
conditions across queries and fold-safe bags, reuse each checkpoint's
condition memory projections, and compact completed token rows while
preserving a reproducible random stream per bag. Compare equal 512-draw
budgets through the final physical-key write. Archive raw decoded output
first and normalize keys on CPU through the shared cache. The single
128-bag calibration does not estimate the cost of parsing novel draws
from the entire projected fold population. Report device and CPU time
separately on the actual workload.

Publish the OOF combination under `data/roster/v1/writes/<name>/` with
`rows.parquet`, `exposure.parquet` and `writer.json`. Every row needs the
global roster `qid`, fold-specific checkpoint and physical writing key.
Bind the recipient fold, query scan IDs, inferred formula hypotheses,
sampling policy and candidate deduplication in the receipt. Keep the
legacy served writer's in-sample exports available under their own name.

The proposed placement experiment uses 20,000–40,000 training bags
stratified by series familiarity and formula-pool width. Use the halves
with 6,000 → 1,500 → 1,500 updates and draw 64–128 trajectories for each
eligible hypothesis. At one hypothesis per bag this is 1.28–5.12M
trajectories. The useful decoder projection floor is .25–.99 GPU-min.
At the old per-trajectory rates after resizing the request, the range
is 9.0–36.2 device and 15.9–63.4 leased GPU-min. These are scaling
estimates. The current single-query workspace rounds draws to its
512-row width and would still cost 127–254 leased GPU-min at the
pilot per-bag rate. Expose the actual draw width, batch independent
queries, and compact finished rows before buying a benchmark. The
half fits plus resized decode price at about 71–133 leased GPU-min
before synthesis, F, or CPU postprocessing. [Writer sampling source](../src/casmi/models/aligned/serve.py)

On paired recipient bags and the same formula hypotheses and draw
budget, compare each fold writer with archived served c2. Report truth
reach, valid and distinct admitted keys, and the number and rank of
write negatives under a fold-safe scorer. Break these out by series
familiarity and pool size. A fold writer that systematically loses
competitive write negatives in a target stratum would give a weak
placement exercise, even if its aggregate truth reach is adequate.
The decision to fit and sample these cohorts waits for the
`rows_not_pubchem` board result.

### Single fit with a common recipient holdback

The approved design to price freezes the 20,000–40,000 prospective
recipient bags together. A single clean F and writer fit use the
complement of those families and the existing held panel guards.
The same weights can serve the two held arms and write negatives
for every reserved training bag. The added write scope therefore
requires one fit per component in total. Neither currently prepared
population certifies this additional recipient exclusion. The
prospective census must count scan and graph losses after adjoining
exact identities, specific scaffold and direct measured Morgan
neighbours, and registered physical copies, by source and role.
The 7–13% bag fraction alone gives no estimate of fit collateral.

The blind nested census measured that collateral under exact keys,
registered acquisition-copy components, specific scaffolds and
direct measured Morgan ≥ .70. The 20k cohort removes 382,255 F fit
scans (23.13%) and 375,038 measured c2 fit scans (23.20%). At 40k,
those removals reach 587,047 (35.53%) and 575,868 (35.62%). The
20k selection's 16,857 identity/copy centres add 22,074 direct
Morgan neighbours and another 28,736 specific-scaffold owners.
The original fit populations keep their guard and the larger cohort
strictly contains the smaller exclusion. [Signed recipient census](../data/tmp/bench_20261120/oof-recipients/receipt.json)

A 768-scan processed-copy probe found four additional different-owner
references in both active fit pools. The exact registered counts are
lower bounds for processed closure. Extrapolated full recipient-scan
processed passes cost .103 and .171 CPU-h at the two cohort sizes.
Extending the pass to every held chemical owner costs .362 and
.479 CPU-h respectively. The larger passes remain open.

At the current source anchors, the full writer schedule costs about
52 leased min, guarded F 23–26, synthetic targets for one comparable
cohort 14–28, and resized writes 16–63. That is **105–169 leased
GPU-min** for the joint F/writer fit and write work, of which the
writes are the incremental GPU cost versus a comparably clean
single fit. The counted projection and optimizer terms take at least
about 22 GPU-min including the resized writes. The new fit population
and sampler shape still need a measured price. Use one fold-free
recipient receipt and preserve the active guards throughout fit,
selection, reference features, F synthetic supervision and acquisition
template selection.

Use the common fit's early checkpoints for a compute learning curve.
To isolate the data effect if it is material, freeze the held writes
first. Compare equal-update continuations from that checkpoint, one
remaining on the guarded complement and the other adding the eligible
recipient data for deployment. Use the normal held development folds
and retain aggregate confirmation for the final frozen choice. This
checks the value of the extra data at matched updates. Acquisition and
score uncertainty on a smaller sampled series remains visible in the
stratified retained population. The board decision still gates work
beyond the blind cohort census.

## Corpus-scale option

The end state is one frozen five-fold partition of measured training
data, with out-of-fold candidate scores from inverse, F, c2 and omni
and a fusion trained on those scores. Whole, independently selected
collections remain outside the partition for development and confirmation.
The goal is a comparison that transfers across collections. The interim
guard-clean W1 refit measures one pair of held panels under the same
training guard and prices the path to reusable cross-fitting.
The critic's c2 audit reports prior-corrected AUC of .989 in-sample
and .827 on held-out lists.
[c2 exposure read](../data/tmp/critic_20261120/abl/omni2.md) ·
[Measurement critique](../data/tmp/critic_20261120/critique.md) ·
[Current panel protocol](bench.md)

## Shared partition and evidence

1. Group same normalized metric keys, identical spectra and registered
   cross-source copy groups. Keep each group and its stereo-free scaffold
   family in one fold. Use a heavy-atom identity for acyclic structures.
   Balance scan load, libraries, instruments, polarity, NP-like chemistry
   and scaffold-group counts without reference to model scores. Report
   each largest group, per-fold fit and recipient sizes, and unsupported
   domains. Apply the registered measured-neighbour threshold across
   each recipient boundary. A cross-scaffold neighbour can stay in its
   own fold as a recipient while being removed from the other fold's fit.
2. Bind every role by the same release-level fold receipt. Train and select
   each model on its fit complement. Apply the holdout to positive spectra,
   candidate-negative identities, readout targets, writer prior exposure,
   simulated supervision, initialization and teacher weights. Select
   checkpoints inside the fit complement or use a prespecified stopping
   schedule. Read every recipient with its complement's model. Keep the
   two existing series panels and the separate confirmation embargo out
   of all five folds' training inputs.
3. Score identical blinded candidate sets, with physical drawing IDs
   and normalized keys. Bind the new shared served roster's formula
   hypotheses, declared reference scope and admitted writes. A complete
   known-formula read diagnoses ranking conditional on formula coverage.
   In an end-to-end read, record truth recall after formula selection,
   catalogue retrieval and writing. Missing truth and unsupported model
   rows are retained as explicit outcomes.
4. Fit the forward peak readout and catalogue combiner on OOF base
   scores. Use a separate fold prediction for each recipient whenever
   the learned readout or ranker becomes the next estimator's input.
   Fit the population prior as separate calibration. Train fusion only
   on out-of-fold channel scores from the same physical candidate rows.
   Standard cross-fitting supplies training inputs for deployment and
   subsequent evaluation on independent panels. A donor score used to
   judge the complete fitted stack requires nested outer-fold exclusion
   or a separately reserved confirmation set. Other folds' feature
   producers otherwise had access to the outer recipient's chemistry.
   Five outer folds yield ten distinct leave-two-fold-out complements
   if the role masks are symmetric. The inner models can share each
   complement. Their 60% fit sizes add about 1.5 times the five outer
   fits' data work. Strict nested scoring adds four feature reads per
   donor. External confirmation avoids paying for these inner fits and
   reads in routine component selection.

Each score receipt should identify the fold assignment, record-role
masks, model checkpoint and lineage, candidate identity and order, bag
acquisitions, formula scope, and reference view. New held acquisitions
join by `molecule_id` within an arm. The catalogue evaluation binds
`(panel qid, isomer_row)` and stores physical order before collapse to the
benchmark metric key. Keep a reference-only role for a C1 transfer
assay using demonstrated independent acquisitions of the same molecule,
excluded from model fit and selection. Measure that assay separately
from cold structures and from genuine catalogue-absent truths.

## Validation populations

Keep the full-peak Enveda timsTOF acquisition arm and the NP chemistry
arm as separate results. Add whole standards deposits selected by stock,
lab and acquisition provenance before checking catalogue membership
or NP annotations. Include obscure synthetic compounds, natural
products, and actual catalogue-absent targets. Verify structure,
acquisition linkage, transport copies and native CE before scoring.
Use a receiver collection and a sealed confirmation collection with
distinct acquisition paths. Report all three truth-support strata and
the coverage lost before ranking. Private board chemistry and acquisition
are unknown. The visible Enveda rehearsal supplies acquisition support,
and the public board can inform a few prespecified population parameters.
[Visible rehearsal audit](../data/tmp/hidden_20261120/RESULT.md)

## GPU budget

Five independent fits are the default quote. Budget one initial held
fold before enabling the other four. Share immutable graph, fingerprint,
fragment, scan, formula-window and canonical spelling stores and the
physical partition. Keep a compiled cache per stable model and batch
shape. A paired warm start may reuse an anchor fit on the complement
of two folds, then add the other fold's input on each branch. Each
checkpoint still excludes its recipient. Test paired warm-start training
against an independently fitted fold before crediting any savings.
An all-data checkpoint would carry recipient exposure. The c2 fold also
requires fold-safe F for synthetic examples and fold-safe condition and
template sources. Simulating only the deterministic training requests
can save work once the full request stream is bound.

| Component | Five-fold fit estimate, leased GPU-h | Measured work reference |
|---|---:|---|
| Inverse | 2.3–3.0 | 170.46 ms per resident update with the mathematically equivalent final-query change. About 27,100 updates if five fits retain the same epochs on 80% complements. The resident floor is about 1.28 GPU-h. |
| F-v2 | 1.0–1.7 | 60.58–61.17 ms per resident update and roughly .55 GPU-h at five times 80% of the planned 8,160 updates. Allow host startup and validation. |
| kin2 plus omni | 1.7–2.6 | The archived 16,400 kin2 updates at 38 ms plus one 2,822-update omni epoch at 108 ms. The 80%-scaled resident reference is about 1.0 GPU-h. |
| c2 | 7.3–9.5 | Five 50–65 GPU-min writer chains and 38–49 GPU-min synthetic rebuilds using the already fitted F complement. The archive retained 18,000 writer updates per fit. |
| **Independent fits** | **12–17** | Readout, scoring and deployment refits are separate. Reprice once the actual per-fold halo and acquisition counts are known. |

The released high-resolution census after the joint series and Zenodo
veto contains **252,260 owners, 404,694 owner–collection–instrument–polarity
bags and 1,835,762 scans**. Capping each bag at nine scans leaves
1,583,024 scans. The complete known-formula roster has **1.728B
representative bag/drawing rows** and **6.665B candidate–scan pairs**
under that cap. Native neutral-mass windows would carry 14.876B pairs
before edits in this count. The known-formula figures omit predicted
formula expansion and inserted drawings. They are a workload estimate,
with native candidate identities and peak batches still to be qualified.
[Census and signed inputs](../data/tmp/bench_20261120/oof-plan/census.json)

| OOF scoring work | Dense census estimate, GPU-h | Rate anchor |
|---|---:|---|
| Inverse on complete formula lists | 25–40 | GpuFast's warm 106k pairs/s gives a 17.5 GPU-h resident floor. The released staged Enveda base read leased 53k pairs/s. |
| F-v2 scores and densities | 245–910 | The historical 3.374M-pair read used 451 leased s. The frozen Enveda pilot used 135 leased s for 274.8k pairs. Both include batch overhead. |
| c2 teacher scores | 45–405 | The high-throughput archived conditional read used 126 s per 1.38M bag/drawing pairs. The pilot's capped paired q/q_prior read took 52.50 s for 62,605 drawings. |
| Writer proposals and rereads | 27–55 | The pilot used 27.77 native and 48.71 leased s for 128 bags at 512 trajectories per bag, plus a 15,690-row generated reread. |
| Omni channel | 25–70 | Kin2 read 808,591 W1 cells in 40.4 s after setup and the held pilot read 63,961 in 4.77 s. Warm rates are 50–75 microseconds per cell. This is a proxy until the chosen richer omni scorer is measured. |
| Peak readout | 20–60 | Scaling the older 68.8 GPU-s donor readout at 3.374M shortlisted pairs gives about 38 GPU-h. Peak and candidate widths must be remeasured for the dense fold bags. |

These scenarios put an unoptimized dense all-channel read at roughly
**400–1,560 GPU-h including independent fits and peak readout**, before
CPU-only stack work, full deployment refits and independent evaluation.
Current broad-F and paired-writer throughput dominate the range. Lifted
GPU budgets, fallback support and GPU-memory ceilings require measured
input batches. A single float32 scalar over the complete formula census
occupies 6.9 GB. Keep stable physical row offsets and reduce readout
features as native density blocks arrive.

### First instrumented cross-fit

1. Freeze all groups and nominate about 2,000 donor bags across the five
   folds, selected independently of catalogue membership. Keep source,
   chemistry and scan-count coverage explicit. At census means this is
   about 33M pairs and 8.5M drawings. Count the nominated roster exactly
   before GPU admission. Train inverse first and make its own OOF score
   table and low-dimensional calibration. Budget **2.4–3.2 GPU-h**
   including five inverse fits and the initial donor read.
2. Add F and OOF readout on those same rows. The incremental fit and
   dense donor read estimate is **2.2–6.2 GPU-h**. Price omni separately
   at **1.8–3.0 GPU-h** for its own fit and read with the same folds.
   The c2 input and read path is **7.7–11.8 GPU-h** using shared fold F.
   All four channels on this first donor roster are about **14–25
   GPU-h** before independent panel reads. Allow **.1–.4 GPU-h**
   for the first OOF peak readout and bound CPU LightGBM memory by
   reading candidate features in blocks.
3. Retain the full partition for eventual dense OOF issuance. Increase
   donor coverage once calibration, measure overlap, and the signed
   expected improvement justify it. Cost a standalone channel first.
   The lower bound includes one model evaluation per required
   candidate–bag or candidate–scan interaction with that fold's weights.
   Cache learned spectra and structure encodings separately within each
   fold and verify equality when reusing condition-dependent fragments
   or density work. Count exact duplicate instrument/adduct/CE
   computations before claiming reuse. Bind a paired raw-output sample,
   the analytic floor and native CUDA high-water marks before every
   costly expansion.

The first cross-fit can test whether OOF calibration survives independent
collections. Select components on the guard-clean arms and report
paired cluster intervals, class support and coverage. The dense read
becomes practical only if the measured reuse and paired-score benefit
justify its cost. The paired independent comparisons do not require
five model reads per panel member. A fixed label-independent fold
routing or a matched train-only full-cohort fit provides a one-pass
external measurement. Price final fold ensembling and full-data
checkpoint refits separately.
The two existing full truth-formula arms total 36.52M physical pairs
and 7.63M physical drawings. A single four-channel read at the table's
rates is roughly **2–8 GPU-h**, with formula expansion and additional
confirmation collections priced from their own roster counts.
