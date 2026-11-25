---
date: 2026-11-25
line: w1-autopsy
arm: family-refits
status: running
result: unknown
topics: ranker-gbdt, eval-protocol, catalogue-prior, shortcut-leakage
code: scripts/w1_autopsy/arms.py, scripts/w1_autopsy/refit.py
scratch: data/tmp/w1_autopsy_20261125/
---

## 2026-11-25 · Refits on exact released feature subsets

The [older TreeSHAP study](2026-11-21_ranker_why-lightgbm-wins-by-feature-family-the-evidence.md)
attributed a fitted base e-m1 score. The [released popularity cut](2026-11-22_kaggle_the-e-m1-mk-300-release-on-the-lean-path-and-its.md)
already provides the exact full-model drop of the 28-column popularity
family. Read it and the 45-column noprov archive wherever their
trained feature selectors and family-fold receipts coincide exactly.
The common evaluation is the fixed W1 K128 support and copy-screened
population from the [cell read](2026-11-25_w1-autopsy_cell-gap.md).

Use seven disjoint column families from the actual 184-column booster
headers. They are the 18 direct exact-reference scores and transforms,
25 neighboring-structure spectral analogs, 42 Omni, 36 inverse, 18
independent forward, 28 historical popularity/catalogue, and 17
remaining structure, generation and slate columns. Resolve masks from
the archived feature headers and validate the entire partition. Keep
all feature-relative transforms with their source column. Report two
overlapping Omni subcontrasts. LL includes the native likelihood and
per-acquisition summaries. R includes r_cell and r_list. To isolate
either subfamily's removal, also remove omni_total and its transforms
because the total conveys both channels. DreaMS and Spec2FP are absent
from both historical learners. Writer +2q remains outside these fits.

Fit each family alone and leave it out of each base wherever it is
present. Reuse the same standalone fit for both bases when columns
match. Reuse full, nopop and noprov exact archives after verification.
For each distinct new selector, use exactly 300 CPU LightGBM rounds,
the historical all-pool family fold assignment (verified against the
fit digest), identical training/cleared-copy row roles, original
LambdaRank parameters and mean-one weights. Ranking sees the exact
same 128-wide scored physical rows. Training remains the historical
list recipe. The broader query copy screen is common to all
evaluation comparisons. The learned combiner is family-OOF on its
own labels. This comparison does not turn the upstream Stage 1 and
readout history into a nested cross-fit.

Archive validation first predicts the archived round-300 booster on
the frozen K128 rows and reproduces archived OOF. A complete 300-round
five-fold parity control compares the projected-matrix refit and
round-300 archive on the same frozen rows before the broad runs.
Fit no hyperparameters by held outcomes. One narrow family fit and
one wide drop fit measure real CPU and memory. The only score export
is the observed K128 row vector, not a full-parent score ladder.
Build one bounded fold matrix per active worker from the existing
mmap stores, selecting both rows and columns at once. Record exact
fold hashes, fit rows, peaks and OOF path. An arm with no applicable
columns receives no standalone model.

**Prediction.** Forward and structural/slate features are likely to
have larger independent drop effects than library on nonmembers.
A signed library-only rescue should concentrate in exact-reference
eligible C1 cells. Relative contributions are conditional on the full
model and need not add. The raw part of the nonmember gap should still
be substantial after removing popularity and greater than any single
spectral family marginal.

**CPU admission.** Historical nopop took 807 CPU-s (including a parent
score ladder) and 2.88 GiB anon. Expected narrow ranks need 70–400
CPU-s (floor 55); wide ranks 460–850 CPU-s (floor 425), from five
binned rounds over the native scan and 300 boosting updates each.
Predicted peaks .8–2.7 GiB (floor .55 for the native matrices and
worker lease). Initial parity/wide use four CPUs, 4 GiB host and
420 s attempts. A narrow lane uses three CPUs, 2.8 GiB and 240 s.
Zero GPU for all. Record first complete outcomes and tighten
subsequent declarations before admitting the remainder. A full
same-recipe run serves as the capacity control, never a short fit.
Focused fixtures cost under 12 CPU-s and .6 GiB anon, floors 3 CPU-s
and .35 GiB, two CPUs, 1.5 GiB cap, zero GPU.

### First schedulable arms

The authenticated plan has 24 distinct numeric selectors plus the
three archive selectors. Prove the archive's full recipe by one
complete five-fold parity fit, measure one broad nopop neighbor
drop and one narrow forward-only fit. The refit runner projects
one fold at a time and applies the full CPU grant within each fold.
From the original single-fold throughput and multithread overhead,
allow 700 s for the parity and wide arms and 360 s for narrow,
while retaining the four/three CPU and 4/2.8 GiB declarations.
This raises the time cap for serial fold construction and
parallel per-fold boosting without changing the training schedule.
The plan uses the sealed original candidate ordinals from CPU 26040.

[Input and selector plan](../../data/tmp/w1_autopsy_20261125/stage/plan.json)

The exact aggregate reuses the signed per-query baseline, verifies
each subset receipt and exports the common cell and family summaries.
Estimate 6–55 CPU-s for the full rank aggregation (floor 3) and
.65–1.5 GiB anon (floor .45), two CPUs, 2.8 GiB cap and 110 s.
Focused report fixtures use the original test cap and verify that
the crossed cells reconstruct the overall gap and standalone
strength is distinct from a removal effect.

Verify the three reused archive outputs against direct CPU prediction
from their five actual boosters at round 300 on the signed K128
ordinals before accepting the final family removals. This prediction-only
cross-check uses 1,054,896 ordered rows, 300 iterations and no new
fits. Estimate 4–35 CPU-s (floor 3), .7–1.2 GiB anon (floor .45),
two CPUs, 2 GiB host and 80 s.

### Reproduce the archived training thread count

Jobs 26054 and 26059 passed the five targeted tests and the
prediction-only archive check. The threaded fit 26046 matched the
stored fold-0 scores but failed fold 1 at max absolute .035933
after 95 lease-s. The original boosters declare one training thread
per fold. The initial forward-only cost pilot 26044 used 401.08
in-scope CPU-s and 1.03 GiB anon with three training threads.
Keep its receipt for cost and rerun the arm under the matched
setting. The wider pilot 26045 finished before cancellation and serves only as a cost reference.

Match one LightGBM training thread per fold. Build the binned sets
and instantiate each booster serially, then run independent
single-thread folds concurrently, using at most five granted CPUs.
This matches the original solver aggregation. Each active outcome
still requires all five folds and 300 rounds. Repeat the full
parity fit before admitting the suite. Use five CPUs for the
parity/wide job, 4.5 GiB cap with 2.5–3.3 GiB expected anon
(floor 1.25 for shared input, constructed bins and solver work)
and 460 s attempt. Expected 645–1,000 CPU-s (floor 425).
A fresh narrow forward fit uses the same one-thread solver,
five CPUs, 2.7 GiB cap, 250 s and 190–470 CPU-s (floor 140).
No GPU.

The host wrapper rejected all three five-CPU declarations before
starting any workload. Its current per-job limit is four. Run four
independent single-thread folds at once and start the fifth as a
slot frees. Keep the memory and time limits above. The optimizer
thread count stays one and the total compute forecast is unchanged.

Both complete single-thread subset pilots (26064, 26066) can be
read while the fifth parity fold completes. Use the same report
code in partial mode to check score lineage and the two exact
interventions against all archived controls. Forecast 4–15 CPU-s,
floor 2, .60–.95 GiB anon, floor .45, 1.7 GiB cap, two CPUs
and a 70 s limit. Only the complete required suite decides
the family ordering.

CPU 26073 stopped before ranking because the initial one-thread
runner recorded its four-worker grant as the predictor parameter.
Its exact source digest verifies that each booster was invoked
with a single thread; the fit vectors are unchanged. Accept only
that specific source digest for the original one-thread pilots.
Publish explicit solver-thread metadata for future arms and repeat
the same partial rank read under its original budget.

### Full refit admission

CPU 26065 reproduces all 351,632 round-300 candidate scores
bit for bit. It used 781.26 CPU-s and 3.56 GiB peak anon.
CPU 26059 also reproduces all three archived predictions exactly.
The matched forward-only fit used 237.39 CPU-s and 1.36 GiB
peak anon, and the matched nopop neighbor drop used 633.25 CPU-s
and 2.82 GiB peak anon. The signed partial reader 26075 verified
both score vectors. Forward-only ranks .34748 versus .28994
V2 no-RAG overall and .26830 versus .30002 on NP nonmembers.
Removing neighborhood analog features from nopop costs .01895
[.01205,.02601] overall and .07314 [.01971,.12346] on NP
nonmembers. These are two measured interventions in the frozen
suite and do not select additional subsets.

Submit all 22 remaining unique 300-round selectors, max four
CPUs per job and one thread per fold. For at most 42 columns,
forecast 165–400 CPU-s (floor 125), expected 1.25–2.05 GiB
anon (floor .70), cap 2.8 GiB and 250 s. For 114–172
columns, forecast 530–840 CPU-s (floor 400) and 2.6–3.6
GiB anon (floor 1.3), cap 4.5 GiB and 480 s. These limits
follow the full real fit pilots. Wide and narrow leases
share the same bounded scheduler. No experiment uses CUDA.

### 2026-11-25 · Bind the broader donor audit in the final read

Keep every produced refit on the original signed W1 plan.
Attach the independent donor-identity and optional V3 read
only after exact equality of the physical candidates, old query
ledger and old per-query ranks. Report both the 2,017 authorized
exact-channel-free and 1,713 fully candidate-key-disjoint cohorts.
The extra column checks and scope use the previous aggregate
admission. The reranking interventions condition on the fixed
four-reader nomination union of Kin2, S1-P joint, neighbor
analog and exact library. They measure a family's role in
the combiner after nomination. This does not certify all
historical data exposed to those upstream producers.
