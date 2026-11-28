---
date: 2026-11-28
line: ranker-union
arm: incumbent-plus
status: completed
result: "W1 .63065 vs .63792 (−.00727 [−.01189,−.00283]), chemistry .80374 vs .80782 (−.00408 [−.00919,.00142]). H1 +.00408 [−.00865,.01574]; historical NP500 +.00851 [−.00228,.01999]. Close this release arm."
topics: ranker-gbdt, shortlist, forward-model, retrieval-recall, shortcut-leakage, eval-protocol
parent: 2026-11-28_ranker-union_incumbent-shelf-replay.md
scratch: data/tmp/ranker_union_20261128/incumbent-plus/
---

## 2026-11-28: incumbent-plus (ranker-union)

Extend the historical Stage2-v5.3 capped-prior input shelf with issued
V7 candidates, then fit the exact historical LightGBM recipe on its
original five family folds. Preserve the incumbent's RAG, writer,
and capped PubChem features on witnessed old drawings. Add Physics
v5, V7 likelihood/rank, blind formula posterior and source flags.
Reuse exact stored scores only when their query and drawing match.
Unavailable engine evidence stays missing. Recompute query-relative
features against the issued slate. Give the model only label-free
candidate context. The W1 truth supplies the training target and
catalogue C3 veto prescribed by the evaluation. Preserve independently
issued generated rows. H2 stays sealed.

Freeze three comparisons before fitting. The verified archive is the
primary control, with plain .63792 and chemistry-weighted .80782 on
the 1,713 W1 donor-disjoint qids. The old shelf with the additional
channels measures covered-row ranking. The extended shelf with the
same channels measures the full intervention. Break the paired gain
into newly proposed truth, lost truth, and ranking where both shelves
contain truth. Report MRR@25 by evidence class, the .16/.45/.39
class weights, and the approved chemistry weights. Use 5,000 paired
family resamples. Use the same stock-source control on H1 and NP500
using a predictor fit on all historical W1 training folds. Keep the
two release artifacts separate from the W1 OOF diagnostic.

Predict the full intervention gains .003–.012 plain W1 MRR and
.004–.018 chemistry-weighted MRR, predominantly C2. The added
V7 lanes retain only three truth keys absent from the historical
incumbent shelf within the already scored append menus, so most
gain must come from ordering or better coverage of old candidates.
Predict at most .004 W1 loss from shifted normalization or missing
old channels. We expect a larger H1 proposal contribution than W1.
NP500 same-slate improvement is uncertain given the native guard.

Produce the raw Physics arm on the exact same assignments. Use the
NP500 candidate-null measurement to choose whether to carry the null
feature through both W1 training and external inference. An NP500-only
offset is a diagnostic and cannot stand in for matched training. Read
the official raw SwapGuard permutation with cap .090, fixed-drawing
rho with cap .12, and the shuffled-spectrum control before any
release recommendation. Source flags have the same gates as scores.

The verified fit processed 853,685 historical rows and 119 fields
in 907.67 CPU-s and saw 6.10 GiB anonymous. The blind W1 append
contains 244,542 rows, of which 50,114 share old metric keys. For
the signed shelf build expect 15–120 CPU-s from two acquisition/feature
scans and exact drawing joins (10 CPU-s and 1.0 GiB floor), 2–4 GiB
anonymous, four CPUs, 5.5 GiB host and 160 wall seconds. Each
five-fold fit needs at least five scans of roughly one million rows,
and should stay within 850–1300 CPU-s including the native compiled
tree loop, 6–7.8 GiB anonymous, four CPUs, 9 GiB host and 410 wall
seconds. Queue each arm via cpujob. Confirm final declarations once
the feature matrix width and expected old/new coverage are sealed.
No GPU work for the W1 fit. Record separate costs for missing held
score issuance before submission. This experiment runs alongside
the independent V4-wide set ranker work.

[Exact incumbent replay and component reads](2026-11-28_ranker-union_incumbent-shelf-replay.md).

### 2026-11-28 · Freeze the native likelihood channel

NP500 fixed-drawing blend MRR fell from .45889 to .31690 after
subtracting the candidate null, while rho rose from .13843 to .49161.
Physics alone showed the same direction. This fit uses the raw
Physics-v5 feature with query-relative scaling and percentiles. Bind
formula ordinals to the blind served picker. Measure both right and
wrong evidence for the complete future held arm before reading the
new model's gate.
[Candidate null result](2026-11-28_ranker-union_native-candidate-null.md).

### 2026-11-28 · Exact W1 shelf and first held projections

CPU 28989 sealed 1,048,113 physical drawings across the 1,713 signed
queries. The 853,685 incumbent drawings are unchanged and include
384 legal generated/guided C3 truth drawings. The 194,428 new
drawings add distinct qid and metric keys. They carry native spectra
scores on exact drawings and an explicit zero `in_k128` flag. Native
physics and V7 evidence projects to 19,799 historical literal
drawings. The blind formula posterior is available on 19,363
old and 191,301 new drawings. Where a new nominee shares only
a metric key, the source membership and literal score witness are
recorded separately. The build used 27.32 CPU-s at 2.83 GiB
anonymous, with 5.23 GiB peak including cache.

For the first held comparison, build the unmodified historical H1
K128 and NP500 Kin2 K64 policies and their incumbent-first union
with the blind new offers. Use the literal archive-to-native
drawings and the existing strict stock Physics tapes. Keep the
old controls' evidence exactly. The historical NP500 candidate
tables were made under the known formula. Their union is a
transfer diagnostic with historical formula-conditioned support.
The new Top3 branch uses the blind formula posterior. A release
must repeat the exact served slate, using no reference formula.

Expect H1 19,703 old draws plus 16,593 new candidate keys, with
truth support increasing 126 to 141 among 154. Expect NP500 24,787
old draws plus 39,357 new keys, with support increasing 475 to
490 among 500 under this historical diagnostic. Preserve literal
coverage per producer. Expect 20–65 CPU-s total for these cached
held shelf projections, 12 CPU-s floor for historical panel
loading, under 3 GiB anonymous, 5 GiB host, four CPUs and 120
wall seconds. The old and extended all-W1 fits use the same
historical hyperparameters and W1 spread floors. Two fits expect
180–480 CPU-s, a roughly 165 CPU-s tree-work floor, 6–8 GiB
peak anonymous, four CPUs, 9 GiB host and 200 wall seconds total.
Price the independent fixed wrong-spectrum scores separately
before running their native scorers.

The frozen truth rosters have no exact target overlaps with W1
for H1 and NP500. H1 also has zero matching family IDs. NP500
has 352 matching family IDs among its 500 queries. Report its
complete panel and paired 148-query family-disjoint projection.
The read needs at most two predictions per drawing and paired
resamples on 654 owners. Budget 5–25 CPU-s per panel, a 3 CPU-s
floor, 1.3 GiB anonymous, two CPUs and a 2.5 GiB cap.

[Signed W1 shelf](../../data/tmp/ranker_union_20261128/incumbent-plus/w1-shelf/manifest.json).

### 2026-11-28 · Paired fit commands

Run the old shelf first, then the extended shelf. Both read the same
sealed input and use raw Physics with the same fit-only floor policy.

```sh
union_root=data/tmp/ranker_union_20261128/incumbent-plus
union_shelf_sha=542a9466d83895f2264238f3532d0b553b81203822ae9197a9e86186630bd812
for arm in old extended; do
    scripts/host/cpujob --mem 9G --threads 4 --time-limit 410s \
        --name "ranker-union-incumbent-plus-$arm" -- \
        ../../.venv/bin/python -m scripts.specworld.fit_union_incumbent_plus fit \
        --shelf "$union_root/w1-shelf" --shelf-sha "$union_shelf_sha" \
        --variant "$arm" --out "$union_root/oof-$arm"
done
```

The paired read uses `--old` and `--extended` against these exact
bundles and writes `incumbent-plus/paired/`. The read does not fit
trees. Forecast 5–20 CPU-s from three signed score and owner input
scans (3 CPU-s floor), 1.1 GiB peak anonymous, two CPUs, 2.5 GiB
host cap and 70 wall seconds.

CPU 28997 stopped during shelf admission before fitting. It used
the later curated membership columns to infer the historical route
and incorrectly flagged 157 legal generated drawings. The repaired
admission checks the historical PubChem, COCONUT, LOTUS, and library
route flags, and requires exact equality to the sealed 384 generated
or guided truth drawings. CPU 28998 retries the unchanged old-shelf
fit. The admission change does not change the score matrix.

CPU 28998 finished the five folds in 258 wall seconds at 6.11 GiB
anonymous, then the new metric reader rejected 323 blank-key
historical rival drawings across 216 owners. The archive's layout
groups these into one off-target entry per query. Keep the drawing
keys unchanged for fit and use a noncolliding evaluation-only alias
for that group. The preflight reproduces all 1,713 baseline RR values
exactly with this rule. H1 and NP500 have no blank rows. Persist raw
drawing scores before running the metric projection.

CPU 29000 sealed H1 36,296 drawings and NP500 64,144. Both preserve
all historical and added candidate counts predicted above. The
H1 and NP500 native tapes have 1,339 and 10,312 literal original
drawing matches, respectively. All original drawings carry their
signed stock Physics and Forward evidence. NP500 bridges 497 local
bag ordinals by `qid` and exact ordered 3,569 raw scan references.
The build used 25.90 CPU-s at 2.60 GiB anonymous.

### 2026-11-28 · Keep the held control distinct from the served gate

NP500's independent archive fits and score tapes used candidate
pools conditioned on the truth formula. The signed first-legacy
formula is unavailable for NP500. Reproducing the blind legacy path
from the 3,569 raw scans would be a new preparation and serving
run, with about 33,850 formula lanes, 2.31M candidate pairs, and
14.55M candidate and scan terms before library or guided retrieval.
Use the controlled known-formula archive only to measure transfer
on its stated shortlist and never as a raw serving gate.

For the fixed-drawing guard, the legacy and V7 union needs fresh
context-dependent E2E, TreeCross, and Writer values. Physical donor
replay of complete blind outputs can be exact for an independent
raw permutation and shuffle after establishing that acquisitions
and analogues follow the donor. A fixed recipient shortlist still
needs all required reader values on its donated raw spectrum.
The existing dual-T4 capacity receipt is a fixed 204,728-row
Stage 2 run, with 2,172.11 s cold wall. The incumbent-plus timing
will require its exact serving features, fresh proposal, routing,
tail and submission, on the 400-query physical T4 panel.
[Physical capacity replay](2026-11-28_kaggle_wide-slate-runtime.md).

### 2026-11-28 · Bind the matched external predictors

After the signed paired W1 read, fit two diagnostic predictors on
all 1,713 W1 owners. The control uses original rows and features.
The extended model uses additional rows and the new feature suffix.
Keep the original 300-round recipe and augmentation on both. The
reported spread floors come from W1 only. Before external scoring,
validate the shared feature version, model hash and feature ordinals,
and verify bit-exact reload on a complete owner. A diagnostic bundle
is marked ineligible for release. Run both all-W1 fits serially in
one 4-core, 9 GiB, 200-second admitted job, as budgeted above.

```sh
union_root=data/tmp/ranker_union_20261128/incumbent-plus
union_shelf_sha=542a9466d83895f2264238f3532d0b553b81203822ae9197a9e86186630bd812
for arm in control extended; do
    ../../.venv/bin/python -m scripts.specworld.fit_union_incumbent_plus export \
        --shelf "$union_root/w1-shelf" --shelf-sha "$union_shelf_sha" \
        --paired "$union_root/paired" --variant "$arm" --out "$union_root/predictor-$arm"
done
```

Read H1 from shelf manifest
`1ba5a282ffde3d8b7378a00db3b2b663efeec937b93ce7741b7247c5c662fd6b`
and NP500 from
`7d6600e6abf22a038d0a07e8b2c5361a23e01737ebf6e759f14f86304e753b62`
with `scripts.specworld.read_union_incumbent_transfer`. Score old
rows after filtering the extended shelf, so their percentiles and
query geometry follow the old policy. Verify both panels contain
zero W1 training exact targets. Run the reads serially through one
2-core, 2.5 GiB, 100-second job after both diagnostic models seal.

### 2026-11-28 · Paired W1 result

CPU 29002 scored the old shelf plus the new features in 904.28
CPU-s at 6.15 GiB anonymous. CPU 29003 scored the extended shelf in
978.14 CPU-s at 7.68 GiB anonymous. Both had five exact archived
family splits and the same 129-feature recipe. CPU 29004 read the
paired report in 8.85 CPU-s at 1.18 GiB anonymous.

| W1 MRR@25 | Historical incumbent | Old shelf plus new scores | Extended shelf and new scores | Extended minus incumbent, 95% CI |
| --- | ---: | ---: | ---: | ---: |
| Plain | .63792 | .63377 | .63065 | −.00727 [−.01189,−.00283] |
| Board class mix | .64052 | .63729 | .63366 | −.00686 [−.01285,−.00110] |
| Chemistry weighting | .80782 | .80927 | .80374 | −.00408 [−.00919,.00142] |

On the old shelf the chemistry change is +.00145 [−.00510,.00963].
Relative to the old shelf with the same new features, extension
changes chemistry-weighted MRR by −.00553 [−.01312,.00038]. The
extension reaches 1,277 truths against 1,274, all three extra in C2.
All three rank below 25. Proposal MRR is zero and the measured MRR
loss is on shared truths. Plain C1 change is −.00543 [−.03423,.02021],
C2 −.01361 [−.02069,−.00712], and C3 +.00034 [−.00533,.00605].

Native availability alone scores .01973 plain and .02689 under
chemistry weighting. V7 source membership alone scores .01845
and .02665. The ranked comparison describes the whole intervention.
It does not attribute the loss to a specific fitted feature. The
intact historical benchmark is the reference for both fits.

Removing all 194,428 appended keys after scoring preserves all
1,713 reciprocal ranks exactly. The three added truths have 445,
448 and 462 strictly higher scoring keys. The change in ranking
comes from the learned scores on incumbent candidates under the
new fit and feature geometry. New rows did not directly displace
ranked truths in those fixed logits.

[Paired W1 receipt](../../data/tmp/ranker_union_20261128/incumbent-plus/paired/manifest.json).
[Fixed-logit reslice](../../data/tmp/ranker_union_20261128/incumbent-plus/w1-fixed-score-reslice.json).

### 2026-11-28 · Matched transfer and disposition

CPU 29005 sealed both all-W1 predictors with bit-exact reload on
their complete owner fixture. The queue reported 6.2 GiB peak anon.
CPU 29006 then scored the supports below. Both held reads together
used 1.57 scoped CPU-s and reached .77 GiB anonymous.

| Panel | All-W1 control MRR@25 | Extended MRR@25 | Paired change, 95% CI | Recall | Proposal MRR change | Shared ranking MRR change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H1, 154 | .52220 | .52628 | +.00408 [−.00865,.01574] | 126→141 | +.00043 | +.00365 |
| NP500 historical formula, 500 | .78269 | .79119 | +.00851 [−.00228,.01999] | 475→490 | +.00080 | +.00771 |
| NP500 W1-family-disjoint, 148 | .78493 | .79118 | +.00625 [−.01726,.03149] | 141→143 | +.00042 | +.00583 |

The all-W1 comparator and extended cohorts use identical W1
targets and no exact held target overlap. The historical NP500
control used a known-formula proposal shelf. The wider branch
provides much more support on H1 and NP500, with little realized
MRR from those extra truths. Both full transfer intervals span
zero. W1 plain and class-weighted MRR fell. In this fit the
catalogue intervention did not produce a reproducible gain.

Close this release arm. No blind incumbent-plus SwapGuard or
end-to-end T4 measurement was taken. The fixed native control
above is a separate gate read. The C3 coverage result and the
strict Writer V5 handoff are tracked separately. H2 stayed sealed.

[H1 transfer](../../data/tmp/ranker_union_20261128/incumbent-plus/h1-read/manifest.json) ·
[NP500 transfer](../../data/tmp/ranker_union_20261128/incumbent-plus/np500-read/manifest.json) ·
[C3 reach and ordering](2026-11-28_ranker-union_c3-reach-vs-order.md).
