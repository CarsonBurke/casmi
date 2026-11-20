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

One-fit cost from scratch is 35–40 GPU-min inverse, 23–26 F,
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

About 3,180 outer-training and 2,540 inner-training clusters are
available before reserving confirmation and closing cross-arm groups.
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

Reserve 800–1,000 families across the two arms before further score
inspection. Exclude every family represented in previous masked or
clean pilot predictions. A 1,000-family confirmation reserve has
ideal MDE .022–.027 at paired SD .25–.30, or .031–.038 on 500
families in one arm. Three thousand remaining families leave about
2,400 outer-training and 1,920 inner-training groups before closure.
This holdback protects against repeated selection within the same
collection design.

The signed external Zenodo confirmation has 110 keys, 109 formulas
and 450 spectra with median 18 peaks. Its keys and formulas are
disjoint from both arms, and 107 keys are catalogue present. Ideal
MDE is about .067–.081 at this size. Verify the separate embargo for
every component and reserve it as a low-peak check for large effects.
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
