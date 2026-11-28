---
date: 2026-11-28
line: ranker-union
arm: reduced-legacy-v7-physics
status: stopped
result: "H1 legacy K128→union recall .81818→.91558 (+.09740 [.04667,.15287]); W1 chemistry .82605→.87013 (+.04408 [.02510,.06811]). Fixed Physics ordering nearly flat vs Physics on old support. Legacy Stage 1 retired from the training tape."
topics: neural-ranker, inverse, shortlist, retrieval-recall, shortcut-leakage, eval-protocol
parent: 2026-11-28_ranker-union_producer-crossfit.md
scratch: data/tmp/ranker_union_20261128/reduced-legacy-v7-physics/
---

## 2026-11-28: reduced-legacy-v7-physics (ranker-union)

Qualify a set ranker over legacy Stage 1 and substructure-v7
candidates, with Physics-v5 on the exact chosen drawing. Legacy,
V7, and Physics must issue on each signed V4 held fold from fresh
complement fits. Keep the same served blind formula policy across
fit and held where possible. Include source ranks and membership,
V7 likelihood, and native Physics-v5. Each query uses exact metric
keys, query-relative evidence and listwise attention. Fit to the
independent selection plateau. Reserve E2E for a later test with
qualified ancestry and throughput. H2 stays sealed.

Freeze the first right-side held projection from existing input
receipts. H1 uses legacy K128 and V7 K128 on the first archived
blind legacy formula. W1 uses the archived legacy K128 order on
the same 1,713 donor-disjoint queries and first-legacy-formula V7
K128. Preserve the catalogue C3 mask and independently witnessed
generated offers. Carry per-source ranks from signed sources.
When two drawings share a metric key, retain one deterministic
drawing and reuse numerical evidence only through its literal
witness. Mark unsupported channels missing. Keep the full query
denominator and distinguish historical source ordering from
issued active-v7 and v7-fix release outputs. This projection
cannot supply V4 legacy train examples.

Predict that H1 catalogue recall reproduces .91558 vs .81818
on its identical K128 control, with the W1 proposal gain much
smaller after C3 masking. The learned ranker should improve on
V7 source order on shared H1 proposals. Predict that any W1
chemistry gain will be smaller than its ordinary MRR gain and
may remain indistinguishable from zero. Read proposal and ranking
separately. Exact external comparisons require a plateau-qualified
four-fold model and same-query release controls. Evaluate
SwapGuard against .090 perm and .12 rho plus the raw shuffle.

For the held projection, use four cached source and drawing
receipts, with at most 455,000 input rows across both panels.
Expect 8–35 CPU-s (4 CPU-s read/merge floor), 1.0–1.7 GiB peak
anonymous, two CPUs, 2.5 GiB cap and 85 wall seconds. Measure
candidate/scorer geometry before admitting any new legacy GPU
replay or ranker fit. The older window census estimated 15.16B
drawing/scan positions before library or guided roles. That
number is a geometry proxy and the archived 92.5 GPU-hour
projection is specific to the old scorer path.

### 2026-11-28 · Fixed-score held control before the fit

Score the exact signed held union by its existing Physics-v5
likelihood alone. Compare with Physics restricted to the original
legacy keys and with the original archived ordering on those keys.
Use all 154 H1 and 1,713 donor-disjoint W1 queries, including misses.
Report ordinary, board-class and chemistry-weighted W1 scores, with
5,000 paired family resamples and proposal and ranking terms.
Predict some positive proposal MRR on H1 and weaker W1 transfer.
This control measures the input evidence and gives a target for the
eventual learned fit. Use only the signed new held projection and
existing board weights. Budget 4–18 CPU-s with 2 CPU-s I/O/score floor,
under 1.2 GiB anonymous, two CPUs, 2 GiB cap and 65 wall seconds.

### 2026-11-28 · Exact held projection and fixed Physics result

CPU 29015 stopped at the W1 receipt because the expected hash was
transcribed incorrectly. CPU 29016 verified the original file's
unchanged hash and sealed both panels. There are 32,176 H1 and
392,045 W1 union keys. The shared legacy/V7 keys number 1,350 and
19,394, with exact literal winners on 1,299 and 19,021. W1 retains
all 301 independently generated C3 truth offers on this K128
archive. The projection used 1.64 scoped CPU-s and 1.06 GiB anon.

| Held recall | Archived legacy K128 | Union | Paired change, 95% CI |
| --- | ---: | ---: | ---: |
| H1 | .81818 | .91558 | +.09740 [.04667,.15287] |
| W1 donor-disjoint | .69060 | .71629 | +.02569 [.01864,.03330] |
| W1 board class mix | .71185 | .74314 | +.03129 [.02039,.04428] |
| W1 chemistry-weighted | .82605 | .87013 | +.04408 [.02510,.06811] |

CPU 29017 used 1.70 scoped CPU-s and .83 GiB anon. Raw Physics
on H1 gives .17935 MRR on the union against .18006 on the old
shelf, paired delta −.00071 [−.00440,.00295]. The proposal term
is +.00159 and shared ranking −.00230. The archived H1 order
scores .16450. On W1 chemistry Physics gives .21046 against
.21021 on the old shelf, paired delta +.00025 [−.00145,.00214].
The proposal term is +.00186 and shared ranking −.00161. Its
archived legacy order scores .39043. The W1 plain and board-class
union Physics MRR values are .28521 and .27115.

Physics on the V7-only K128 H1 drawings scores .50376. On the
1,299 exact H1 drawing overlaps, the two Physics tapes have a
.00784 median absolute log-likelihood difference and .999999
correlation. Restricting the union to the same first formula
yields .17938 with 138 truths. The competing legacy drawings
within that formula are sufficient to erase the apparent advantage
of the V7-only score. This is a same-physics fixed-source read.
It motivates training against actual union rivals.

Fresh V7 and Physics-v5 checkpoints exist on all four V4
complements. The signed first-formula legacy archive and these
held spectra supply no admissible fresh legacy training slate.
No set ranker was fitted. The existing V7-only nomination can be
reused when that source qualifies. H2 stayed sealed.

[Held receipt](../../data/tmp/ranker_union_20261128/reduced-legacy-v7-physics/held-right/manifest.json) ·
[Fixed Physics read](../../data/tmp/ranker_union_20261128/reduced-legacy-v7-physics/fixed-physics-read.json) ·
[First-formula control](../../data/tmp/ranker_union_20261128/reduced-legacy-v7-physics/h1-formula-diagnostic.json).

### 2026-11-28 · Retire the legacy training dependency

The lead retired legacy Stage 1 from the training tape because
there is no admissible complement fit. The frozen paired
comparison remains a reference for a future fixed serving merge.
The replacement formula producer uses raw acquisition evidence,
signed V4 family/copy routes and independent held scoring.
[Observed formula selector](2026-11-28_ranker-union_isotope-lattice-selector.md).
