---
date: 2026-11-27
line: specworld
arm: judge-v2
status: planned
result: "Exact-key confidence with Morgan auxiliary weight zero passes 42 focused tests. Joint fit and head-level SwapGuard await signed generator rollouts."
topics: neural-ranker, training-recipe, shortcut-leakage, eval-protocol
---

## 2026-11-27 · Rollout structural confidence

[Judge v1](2026-11-27_specworld_judge-v1.md) kept injected generated roles
out of V4 fit. Its matched native NP500 MRR fell from .320595 to .209857
when archived generated candidates joined the rank order. Its perm MRR
was .064878, with .464969 median rho. Stage A had the same rho as the full
judge. The [rollout-confidence idea](../ideas/rollout-confidence-head.md)
proposes dense supervision on the current generator's own mistakes.

Use one joint V4 bag of nominated DB candidates and detached samples
from the trained Module 4 generator. Supervise two contextual readouts
with squared loss, Morgan r2/2048 Tanimoto against the exact truth drawing
and exact evaluation-key probability. Keep the targets distinct. A
Tanimoto collision can be an exact-key miss. Use the existing truth-deleted
joint softmax and IsoDiff wrong-spectrum penalty. Matched wrong spectra
also target zero on both confidence channels. The sampled structures and
target vectors carry no gradients.

Compare spectrum-only exact logits with those same logits plus one unit
of predicted Tanimoto, on identical candidate slots. Measure conditional
calibration by source, W1 disjoint, NP500 right and perm, and all 154 native
H1 bags. Directional prediction is higher MRR among reachable generated
truths and fewer generated decoys ahead of matched DB truths. A head
that shrinks under perm can still leave the inherited exact-logit ordering
intact. Use perm MRR <= .095 and median rho <= .15 to decide whether
either score qualifies. Hold the blend weight fixed before any held read.

The confidence projection adds two dot products per candidate. At
B4, K72, d256 that is about .15 million multiply-adds for both head outputs in one
forward, before the two masked reductions. Fingerprint supervision is
one packed Morgan intersection per candidate and matched truth. The
minimum excludes the upstream sampled generation and joint physics
path. Profile those on the actual signed V4 rollouts before committing
a fit budget. H2 remains sealed.

### 2026-11-27 · Target correction before fit

The lead's [centrality probe](../../data/tmp/tanimoto_proxy_20261127/) reports
MRR@25 .616 versus .412 for the incumbent on truth-present DB top-50 lists
after restricting to the truth formula. Median within-query Spearman between
spectrum-free centrality and Morgan similarity to truth among rivals was .77.
This is a shortcut diagnostic on those selected lists. It does not measure
v2 on the NP500 permutation panel.

The locked v2 candidate score is `spec_logits + pred_exact_match`. Keep
Morgan fidelity auxiliary and target the signed residual from each structure's
mean Morgan Tanimoto to the other candidates. The candidate-only mean is
computed once on each registered slate and once on the DB-truth-deleted
view. This keeps the target baseline aligned with the candidates visible
to the judge. A singleton has centrality zero. Both channels are supervised
on the issued DB or generated roles, and matched wrong spectra target zero
exact confidence and zero excess similarity. Raw Morgan similarity can be
reconstructed by adding slate centrality for calibration diagnostics. It
has no role in the locked score. Check SwapGuard on the combined score and
each learned head. Neither residualization nor null supervision establishes
the numerical gate by construction.

For K72, preparing a slate computes 2,556 triangular Morgan intersections
across 32 uint64 words each. The same pair weights produce both centrality
views. The preparer uses the existing exact-drawing Morgan cache; new
rollout structures can fill that cache once outside training. No fit or
held read used the superseded raw-Tanimoto blend.

### 2026-11-27 · Implementation and input status

CPU job 28069 passed 33 tests covering v1 compatibility, confidence masking,
truth deletion, the two target views, rollout provenance, and paired
SwapGuard scoring. The signed fit path checks the exact candidate slots
against the issued generator attempts and checks that wrong-spectrum
measured roles differ by scan, owner, and metric key. H1 uses all 154
native bags.

The upstream shared-model fit (28068) has started. The bound Module 4
checkpoint, issued rollout ledger and joint V4 provider are pending. No
v2 fit, paired delta, confidence calibration read or held SwapGuard result
is available. H2 stayed sealed.

### 2026-11-27 · Direct IsoDiff and rank-covariance objectives

The v1 native diagnostics put median maximum IsoDiff at .004–.011 against
a Stage A span of 1.88–4.07. Add unit-weight logistic loss on the surviving
exact truths against false finalists with eligible same-formula IsoDiff
edges. Average across edges per usable bag. The original squared null loss
on wrong-spectrum pair logits still applies. Record finalist truth coverage
alongside median maximum IsoDiff contribution and the paired Stage A
comparison. A truth below the finalist cutoff supplies no direct pair gradient.

Add unit-weight squared rank covariance on matched finite slots. The right
ordering uses detached exact midranks, including ties. The wrong ordering
uses smooth pairwise ranks with a detached score scale. The penalty uses the
locked spectrum-plus-exact-confidence score and updates the wrong-spectrum
branch. Keep the perm MRR ceiling at .095 and tighten the v2 median rho
ceiling to .12. An unchanged v1 score retains its .15 ceiling.

The direct objective reduces B × T² edges. The soft ranks need B × K² score
comparisons, 41,472 at B8 K72, or about 162 KiB per float32 pair array. Reuse
the two scored spectrum views and perform no additional trunk or physics
pass. CPU job 28078 passed 41 tests, including gradient direction at zero
IsoDiff, formula and truth-deletion masks, exact ties, slot permutations,
wrong-only rank gradients and held diagnostic coverage.

The upstream Physics v2 fit and held jobs (28038 and 28039) completed with
perm MRR .08138 and median rho .22694 on 425 usable queries. This measures
Physics v2 alone. The signed Module 4 checkpoint, issued rollout ledger and
joint V4 provider are still needed for the Judge v2 fit and held read.

### 2026-11-27 · Exact confidence only

The [follow-up probe](../../data/tmp/tanimoto_proxy_20261127/probe3.py)
reports a median within-slate OLS slope of 1.92 for raw Morgan Tanimoto on
centrality and median Spearman .51 after unit subtraction. These are
target-level statistics on truth-present same-formula top-50 slates.
The unit subtraction leaves a substantial spectrum-free association.

Set `tanimoto_residual_weight` to zero. The default signed fit trains one
confidence projection with the exact metric-key label already in each
signed DB or generated role. The NP500 perm read reports exact confidence
independently of the locked score blend. Wrong-spectrum null supervision,
direct IsoDiff loss and the .095 perm MRR and .12 median rho caps remain in
the signed protocol. CPU job 28085 passed 42 focused tests, including a
head-only shuffled-gate failure and the exact fit path without Morgan
targets. Joint fit and held results still await signed generator rollouts.

### 2026-11-27 · Signed Physics v3 and whole-graph rollout provider

The joint provider freezes the signed Physics v3 release and computes its
cut and cascade representation once for each fit tile. Right and shuffled
views use equal numbers of matched acquisitions per fit query and mask all
shuffled donor keys. The issued generator tape and training-query roster are
both bound to its checkpoint. Duplicate held generated keys are removed
against the union of the NP500 right and shuffled DB slates. W1 retains all
1,713 disjoint queries with proposals on the signed parent-absent subset.
H1 retains all 154 native bags.

The two NP500 lanes have all 500 query IDs in common and no physical scan
overlap. Both disable analogs and reuse the issued proposals sampled on the
right spectra. This measures dependence on spectrum conditional on the
nominated slate. The separate analog-enabled evaluator currently lacks
shuffled donors and cannot substitute for this guard. Its right donor join
also mixes K128 bag IDs with table qids and addresses a different store
from the donor receipt.

Before admitting the full fit, profile 25 updates on the signed joint path
and measure the last 20. At B4 K72 A64 F1024, the analytic minimum is one
molecule/cascade encode for 288 roles, two physical likelihood and judge
views, and one judge backward. One BF16 fragment-state array is 144 MiB per
such tile. The fit profile uses a 4-CPU grant with a predicted 5–6 GiB
process-anon peak and 6–9 GiB VRAM. Budget 3–13 GPU seconds for the 25
updates excluding cold compilation. The CPU plan preparation reads the
signed arrays and packs at most one graph for each unique issued SMILES.
Budget up to four CPU minutes and 5–6 GiB resident before measuring. Both
stages stop before publishing a model if receipts or role coverage fail.

The integration passed 62 tests at the combined main and Physics v3 ABI
(job 28133). Native preflight 28136 opened the live V4 stores with 240,400
measured owners and 259,757 eligible matched scans, assembled a three-cut
fit tile with aligned peak features and opened all four held rosters.
It took 9 wall seconds and peaked at 1.32 GB anon. The maximum scan counts
were 7 for W1, 106 in each NP500 lane and 28 for H1. These verify input
coverage and layout. Job 28107 was cancelled before it started. The signed
generator tape and the Physics v3 held release remain pending for joint
profiling and fit.

### 2026-11-27 · Whole-graph v1 tape preflight

Sampler 28157's [receipt](../../data/tmp/specworld_generator_20261127/read/generator-rollout-receipt.json)
passed Judge schema, checkpoint, ledger and training-roster digest checks
against the signed V4 corpus in CPU job 28203. The tape covers 4,096 fit
queries with 107 issued rows and one exact key, and 512 calibration queries
with 18 issued rows and zero exact keys. It has six issued NP500 draws
and nine W1 draws. The sampler ran without a signed DB slate. This tape
was used for ABI preflight only. It did not enter a Judge fit or held read.
