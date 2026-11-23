---
date: 2026-11-21
line: librival
arm: acquisition-matched-continuous-reference-lr-pre
status: legacy
result: pre-registration only: acquisition-matched continuous reference LR replacing LIB in S2o-nbL; predicts LR - LIB fused all rows NP C2 .000 to +.020, pub C2 +.000 to +.018; C1 gate lower bound >= -.015; read in librival matched-ranker record
topics: library-matching, neural-ranker, ranker-gbdt
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 28153 at b2b89c7b
---
### 2026-11-21 · librival: acquisition-matched continuous reference LR · pre-registration

**Estimand.** Conditional odds of a query and independently acquired reference coming from the same canonical
identity versus measured different identities with the same formula. Use libmatch train_v2 as the bounded
opportunity index, add the current CLEAN_SERIES owner/key/scan guard to its original holdouts, and require
cross-collection, same-adduct, mirror-disjoint pairs. In each exact matched contrast, anchor the same query scan
and match the reference collection, instrument domain, collision-energy comparability, precision and broad
peak-count bin. Select the reference by acquisition metadata before computing similarities. Give both hypotheses
equal total weight in each contrast, with anchors weighted equally. The contrast population is relative to the
available measured isomers in train_v2, which samples from the catalogue of measured structures. It does not
identify the density for all unmeasured isomers or guarantee transfer to the shortlist's strongest false rivals.

Fit one low-capacity logistic tree ensemble on full and fragment entropy, matched fragment coverage in each
direction, shared-fragment square-root intensity cosine and shared peak count, conditioned on acquisition.
Formula hash buckets 2–9 fit a fixed 300-round recipe, bucket 1 estimates one logit temperature, and bucket 0
is a locked internal read. Unsupported acquisition bins (fewer than 12 training formulas at a pooled instrument
× energy × precision condition) provide neutral evidence. At candidate level, average Bayes factors over
reference collections within each query scan, then across scans. This is a normalized mixture of pair evidence,
with equal metadata-selected weights and no multiplication across correlated scans. A candidate whose every
opportunity is unsupported is scored as missing. We will check both likelihood discrimination and calibrated
false-positive tails. No labels from bench or xpanel fit the new reference model.

**Endpoint.** Three independent formula-fold OOF readout fits on one guarded training row mask. LIB is
S2o-nbL with its original library features, masked removes the LIB family, and LR replaces LIB with the
candidate-level continuous LR. The rest of S2o-nbL and the late +2q fusion are shared. Fit on np/pub only as in
the incumbent. Exclude held query scans/owners/keys, held candidate keys from both labels and feature
aggregates, and confirmation keys and formulas. Evaluate on the complete archived W1 stage-2 shortlist
without re-cutting. Upstream and shared-reference features are inherited from the archived recipe, and are
exposed. The new fit and spectral reader eligibility use HELD_EXCLUDE.

Report expected tie RR@25 (canonical key), all and known shortlist rows, raw and +2q, per pool/class.
The C1 promotion gate requires LR − LIB ≥ 0 separately on NP and pub for fused all rows, with both paired
95% lower bounds ≥ −.015. Assess supported-truth C1 as a diagnostic, preserving the same full-query
denominator. Pub C2 obscurity uses the assigned truth's absolute literature bins (0/missing, 1–5, >5, absent
from shortlist separately) and within-pool-class annotated thirds. Pub C3 predominantly has no catalogue
literature value. For that class, split by the existing nearest-library coverage `nn_lib` bins and report truth
reach separately. Both splits are evaluation-only. Read NP board-matched development when its roster and
guard are signed. Never choose a board mix from these results.

**Predictions.** At least 1,000 independent training formulas survive, and matched identity-vs-isomer weighted
error falls at least .02 versus raw fragment entropy on locked formulas, with weighted Brier < .20 and an
LR > 10 assigned to fewer than 5% of the weighted held isomers. LR − LIB on fused all rows: NP C2 .000
to +.020, pub C2 +.000 to +.018, e180 C2 within ±.010. Pub C2 lower literature third gains more than upper
if better reference discrimination offsets popularity where it matters. Every pub C3 coverage-bin delta
is within ±.015; a larger improvement in low-coverage C3 would warrant checking whether it comes solely
from moving referenced rivals off the head. The high retention of C1 truth utility in LIB makes the gate
hard: anticipate NP C1 −.020 to +.010, pub C1 −.010 to +.030. Effects near zero are comparable to refit noise.

**Price.** CPU only. Guarded opportunity selector estimate ≤50 CPU-s and .9 GiB peak anon, an initial
count over selected CSR segments with no materialized spectra, plus a second pass that fills only matched
pair rows. The minimum is two scans of candidate/ref CSR regions accessible after eligibility, and roughly
the loaded compact numeric metadata and CSR (~.25 GiB). Count-selected physical pairs size the learner
before it starts. Read spectral pairs from the signed library store in ascending physical scan order.
Three LightGBM ranker arms are 1,050–1,200 CPU-s each at five one-thread folds, sequentially in separate
agents.slice scopes. Peak anon estimate 4 GiB each, historical 3.5 GiB. The lower work budget is about
980 CPU-s for five 600-round histogram fits plus 70 CPU-s for guard, feature construction and OOF scoring.
Floor is about 2 GiB for the prepared fold bins and float32 feature matrix; monitor actual anon and RSS.
Cap 4.5 GiB subject to live host availability. The paired reader is about 15 CPU-s and 1.5 GiB anon.
Zero GPU throughout.

**Learner price after the metadata count.** Count pass took 4.64 CPU-s, .319 GiB peak anonymous and
.500 GiB process RSS. It found 54,506 same-identity and 204,812 isomer opportunities for fit/calibration/read,
and 36,997 bench scoring opportunities. Cap selector materialization at 2 GiB, projected under 15 CPU-s.
Price likelihood learning and scoring at 80 CPU-s, ≤1.2 GiB peak anonymous (2.5 GiB scope cap). Maximum
296,315 unique scan-pair alignments. The minimum is one sorted gather of the union of referenced physical
scans and one feature evaluation per unique pair, followed by 300 histogram rounds on the fit fold only.
Budget ~25 CPU-s pair alignment and overhead, ~40 CPU-s fit and predictions, ~15 CPU-s imports,
Numba compilation and table operations. Estimate ~.25 GiB compact peak arrays and .08 GiB feature/data
bins at peak before runtime and joins. Measure actual selected peak bytes and cgroup I/O separately.

**Independent near-isomer confirmation, registered before read.** Use the existing held libmatch xpanel v1, with
both reference identities in the family guard. Within each query scan and reference collection, require the
same instrument, precision, CE category and peak bin on both hypotheses. Reuse the fitted LR and
fragment entropy on exactly the same matched opportunities. Audit actual fitting opportunity keys, physical
rows and mirror groups against the entire frozen confirmation panel before scoring. Average collection-level
errors within query/rival pairs, then rivals within acquisition, then acquisitions within query key. Pair
0/½/1 errors and bootstrap by query metric key. Predict exact matching retains 25–65% of panel query/rival
entries; ≥75% of matched entries retain supported acquisition. Predict common-supported fragment entropy
error .13–.30 and LR lowers the error by .00–.04. CPU only, 10–25 CPU-s and .65 GiB anon peak. Minimum is
one read of each touched selected spectrum and one spectral evaluation per pair; expect <30 MiB of
selected numeric metadata and peak buffers, and no refit or GPU.

**Fit-time scan-guard amendment.** A metadata-only audit of the matched ranker fit mask found 15 of
16,156 eligible LR opportunity rows from a held physical scan or its mirror, affecting six (query, key)
pairs. Eleven opportunity rows use held physical scans and four use mirrors. Rerender LR values for
affected query/key pairs after dropping those reference opportunities, using frozen weights and only
the originally selected surviving rows. Bind this copy to LR training and the original score table to
evaluation. The candidate row mask, other feature values and eligibility remain identical across arms.
Predict negligible RR effect versus uncorrected treatment because fewer than 0.1% of eligible
opportunities are removed. The correction performs no fit. About 6 CPU-s, .65 GiB peak anonymous,
minimum one pass over the signed guard and compact opportunity table plus scoring the touched pairs.

