---
date: 2026-11-25
line: bayes-posterior
arm: board-safe-catalogue-prior
status: completed
result: "Weighted bounded prior gains +.05464 strict W1 and +.04336 NP500, harms W1 NP nonmembers −.01379 [−.02053,−.00806] and loses to matched LightGBM .34452 vs .62921. Aggressive H1 .59299 vs .50158 incurs −.21634 on W1 NP nonmembers."
topics: catalogue-prior, popularity, board-probes, dev-panels, eval-protocol
code: src/casmi/absent/posterior.py, scripts/bayes_posterior/prior_read.py
scratch: data/tmp/bayes_posterior_20261125/prior/
---

## 2026-11-25 · Freeze the spectral tape and fit a bounded separate prior

The [board popularity probe](2026-11-24_lead_board-member-advantage-from-nopop.md)
prices all 28 archive features at .016 on one paired board read, with
a different safety overlay and wide underlying shift uncertainty. W1
nonmembers and NP500 constrain transfer. H1 is a stress test for
popularity skew. The [strict slate protocol](2026-11-24_iso-unified_held-slate.md)
binds family-OOF e-m1:mk@300 plus writer +2q on W1 and actual released
stage 2 e-m1:mk@300 scores on the corresponding primary H1 K128 slate.
Use both matched comparators. NP500 has matched Kin2 and no licensed
feature-compatible e-m1 archive. Carry this missing comparison through
the read. No full compatible Stage 3 and released LightGBM score pair
exists for series-held-out clean-z. Its older truth-inserted verifier
cannot become a live standalone benchmark. Stage 3 V3 has no complete
paired tape at registration.

Freeze the no-RAG comparative Stage 3 V2 score and its corrected
NP500 permutation admission. Keep the same physical slates, queries,
acquisitions and metric keys across all primary comparisons. Guard W1
with the same ten exact copy-linked exclusions used by the W1 beam read.
Verify H1 and NP500 primary-row and held-score provenance separately.
Consider only neutral and positive prior weight. Use two statically
available catalogue features: saturating log1p PubChem synonyms
(1 minus exp of negative log1p count divided by log 10), and whether
COCONUT or LOTUS contains the candidate. Absent metadata contributes
zero. No query classification, truth metadata, reference ownership
counts, or generated-source feature enters the prior. Report feature
coverage by panel. As a fixed popularity-skew diagnostic, also score
the historical aggressive raw addition of 4 times log1p synonyms.

Fit the spectral scale and two separate prior coefficients on eligible
W1 training queries. Use family-OOF fits for W1. Give .50 of conditional
list likelihood weight to NP nonmembers, .25 to public nonmembers and
.25 to members in those pools. The weights are fixed before scores.
Use .05 ridge and nonnegative coefficients with at most 1 total nat
of candidate log-prior spread. The base model score stays archived
and unchanged. Before applying one frozen W1 fit to H1 and NP500,
remove any W1 fit families joined to either held panel by exact metric
key, observed formula, nonempty stereo-free Murcko scaffold or Morgan
radius-2 Tanimoto ≥ .7. Use the shared structure cache. Candidate prior
features never read the training family guard. H1 labels never fit a
coefficient or select a perturbation.

Report all-query expected-tie MRR@25, paired family 95% intervals,
W1 NP/public nonmembers and members, and a stated pool-weighted
nonmember transfer diagnostic (.75 NP nonmember, .11 public nonmember,
.14 e180). Record absolute standalone gaps against matched baselines
and separate the empty comparator cells. The generated tape tests
a separate shortlist change. First read the catalogue prior alone on
the same unchanged candidate slate. Adding the beam must pass its own
recognition/retention gate.

**Prediction and decision.** Bounded prior improves W1 MRR at most
+.06 and H1 at most +.12, with likely ≤.01 movement on NP500. The
aggressive control will exploit H1 skew and need not preserve nonmember
or NP500 ranks. Promote the prior only with positive full-W1 paired
lower interval, W1 NP nonmember and NP500 lower bounds above −.01,
and no point loss over .003 on either of those two panels. A standalone
win requires paired comparison on identical candidates and a positive
lower interval against the relevant released LightGBM comparator.
An H1 point gain alone never selects the model.

**CPU budget.** Signed tape loading 7–20 CPU-s, including one measured
DB digest and projected NP500 catalogue row groups. The exact cross-panel
guard uses ~3,400 cached structure rows and one bounded neighbor
comparison, additional 1–20 CPU-s with cache/JIT variance. Fit five
W1 fold models and one transfer model on at most 351,632 projected
candidate rows. Pack once and share array buffers. Rank realized score
vectors only. Analytic floor 5 CPU-s total and .55 GiB anon. Forecast
12–55 CPU-s and 1.0–1.8 GiB peak anon. Use two CPUs, 3.5 GiB cap,
150 s limit through cpujob with CUDA hidden. Focused tests use 3–12
CPU-s, floor 2, .45–.70 GiB anon, floor .32, and no GPU.

CPU 26008 passed seven focused fixtures. Job 26009 reached publication
after all three signed tape joins, calibration fits and rank calculations.
It stopped before committing the final receipt because per-panel input
roles were nested objects. Flatten role names with panel prefixes and
repeat the same unchanged protocol under the original cap. The first
attempt used 13 lease-s and 1.17 GiB peak anon. Its unsigned intermediate
outputs do not enter the read.

### Matched standalone result

CPU 26010 used 12 lease-s, 6.44 in-scope CPU-s and 1.26 GiB peak anon.
The cross-panel guard vetoes 541 W1 owners by family expansion, including
324 direct scaffold matches and 59 fingerprint neighbors. No W1 truth
shares its exact key or formula with either transfer panel. The transfer
model uses 2,201 guarded W1 fit queries, 1,013 of which are scoreable
truths in its three weighted cells. Its spectral inverse temperature is
.53949, with .18755 synonyms and .81245 NP registry nats.

| Panel | N | Pure spectral | Bounded prior | Aggressive popularity | Matched reference |
| --- | ---: | ---: | ---: | ---: | ---: |
| W1 strict | 2,740 | .28988 | .34522 | .41629 | .62921 LightGBM +2q |
| W1 NP nonmember | 97 | .30002 | .28612 | .08369 | .69892 LightGBM +2q |
| W1 public nonmember | 599 | .22054 | .21187 | .08948 | .47346 LightGBM +2q |
| H1 primary | 154 | .16672 | .18073 | .59299 | .50158 released LightGBM |
| NP500 primary | 500 | .59685 | .64020 | .75003 | .60023 Kin2 |

W1 uses 2,098 supported truths on the strict denominator and exact
expected ties. The bounded prior's family-OOF overall change is
+.05534 [+.04813,+.06280]. NP nonmember change is −.01390
[−.02062,−.00809] and public nonmember is −.00867 [−.01644,−.00247].
Under the preregistered nonmember pool mix, it moves .30022 to
.28954, CI for change [−.01570,−.00605]. The paired W1 standalone
gap versus LightGBM is −.28400 [−.29952,−.26638]. Matching raw
LightGBM without writer +2q gives .61708 on the same slate.

The aggressive H1 standalone gain over LightGBM is +.09141
[+.03543,+.14877]. Its W1 NP nonmember change is −.21634
[−.28424,−.15952]. On NP500, the bounded change is +.04335
[+.03126,+.05631]. NP500 has 127 candidate rows without measured
synonym counts, treated as neutral by the frozen rule. Scoring
support and probability semantics are unchanged for the base
spectral tape. Kin2 is the only matched spectral comparator supplied
on NP500. The archived W1 comparator also retains its historical
upstream guided-pool dependency.

**Decision.** Keep the catalogue prior neutral for this recipe.
A one-nat bounded prior with nonmember-weighted training still
fails the W1 nonmember gate. The H1 and NP500 gains coexist with
poor W1 nonmember transfer. This CPU study uses no missing-layer
imputation on clean-z, no Stage 3 V3 tape and no board submission.

[Signed prior read](../../data/tmp/bayes_posterior_20261125/prior/read.json)

### Population-weighted temperature and rank-gauge reread

Review found the first spectral temperature fit used all eligible
queries uniformly. Apply the same preregistered three cell weights to
the spectral scale as used to fit the two prior coefficients. Also
express the additive prior in the unchanged raw spectral units by
dividing it by the positive inverse temperature. This preserves the
canonical spectral tie tolerance whenever the prior is zero. Retain
the first signed read and repeat the identical panels, coefficients,
budget, holdouts and decision gates. Forecast 5–15 CPU-s, floor 5,
and 1.1–1.5 GiB peak anon, 2.5 GiB cap, two CPUs, 100 s, zero GPU.

CPU 26025 used 14 lease-s, 6.88 in-scope CPU-s and 1.22 GiB peak
anon. The weighted raw-gauge fit moves strict W1 .28988 to
.34452, change +.05464 [+.04758,+.06195]. NP nonmember change
is −.01379 [−.02053,−.00806] and public nonmember is −.00865
[−.01636,−.00242]. The matched W1 LightGBM gap is −.28469
[−.30031,−.26696]. H1 remains .18073 and NP500 is .64021
(Δ+.04336 [+.03126,+.05631]). The transfer spectral inverse
temperature is .54116 with .18810 synonym and .81190 NP
registry coefficients. The safety and standalone verdicts hold.

[Weighted read](../../data/tmp/bayes_posterior_20261125/prior-weighted/read.json)
