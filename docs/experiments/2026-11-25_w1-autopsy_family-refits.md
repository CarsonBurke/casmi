---
date: 2026-11-25
line: w1-autopsy
arm: family-refits
status: completed
result: "24 exact family-OOF K128 refits. Dropping no-pop structure/slate costs .07451 W1 and .13151 NP nonmember. Neighbor analog costs .01895 and .07314. Forward-only .34748 W1, inverse drop gains .05726 on NP nonmembers, and exact-library only .63959 C1."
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

The measured Omni columns come from Omni-Kin2. The six raw
inverse scores come from the released `v3_frag` tape under
each acquisition's own token. S1-P supplies a nomination
signal and is distinct from that fitted inverse family. The
historical `anb_mk` neighbor tape suppresses each candidate's
own metric key. Its available library still includes related
owners under historical W1 roles. Exact-library withholding,
the newer neural donor guard and the nomination guard have
different ancestry. The family intervals use the same 2,144
components on the strict panel as the archived LightGBM
training family partition, up to relabeling.

[Released inverse inputs](2026-11-22_inverse2_s1-p-through-stage-2-pre-registration.md) ·
[Metric-key analog release](2026-11-21_omni-full_s2o-nbl-mk-release-fit-shipped-for-kaggle-s-port.md)

The first aggregate, CPU 26117, stopped before reading the fits
because it tried to compare the superseded derived `rag_eligible`
flag by name. Require equality of every immutable column and
old rank, and audit exposure with the replacement key join.
Repeat within the same aggregate budget. All 24 subset fits
and the parity fit completed. Some follower processes exhausted
mlq's 16 subscription slots, but the daemon and individual
signed receipts confirm each of the 22 later jobs succeeded.

### 2026-11-25 · Matched family-OOF results

`e-m1:mk@300` scores .61713 and its 28-column no-pop refit
scores .57438 on 2,736 common W1 bags. A drop is the base
MRR@25 minus the score after refitting without the named
family. Positive numbers are useful conditional evidence on
this shortlist. The standalone refit is shared between bases
where the inputs coincide. The popularity family is absent
from the no-pop base, so it has no no-pop intervention.

| Inputs | Columns | Standalone W1 | Full drop W1 | No-pop drop W1, paired 95% CI | Standalone NP nonmember | Full drop NP nonmember | No-pop drop NP nonmember |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Exact library | 18 | .05846 | +.00815 | +.00482 [−.00036,+.01013] | .02236 | +.00837 | −.00990 |
| Neighbor analog | 25 | .28659 | +.01213 | +.01895 [+.01205,+.02601] | .42374 | +.04855 | +.07314 |
| Omni-Kin2 | 42 | .33962 | +.00916 | +.01429 [+.00664,+.02186] | .27928 | +.02075 | +.02203 |
| Historical inverse | 36 | .23835 | +.01237 | +.01049 [+.00334,+.01810] | .09335 | −.00139 | −.05726 |
| Independent forward | 18 | .34748 | +.01626 | +.01380 [+.00710,+.02030] | .26830 | +.02638 | +.01843 |
| Popularity/catalogue | 28 | .27176 | +.04275 | — | .11906 | +.02926 | — |
| Structure/slate | 17 | .24219 | +.02529 | +.07451 [+.06362,+.08584] | .47524 | +.13591 | +.13151 |
| Omni likelihood | 24 | .29335 | +.00436 | +.00390 [−.00144,+.00916] | .17178 | −.01534 | +.01392 |
| Omni comparative R | 12 | .31907 | +.01130 | +.00639 [+.00018,+.01303] | .21899 | +.01889 | +.01183 |

Both subfamily removals also remove six total-score aliases.
All removal effects are conditional. Overlap and relearned
feature interactions prevent adding the effects. This holds
even for disjoint column families. DreaMS and Spec2FP have
no direct input columns in either archived ranker. Writer +2q
is an external overlay and adds .01244 overall and .03640 on
NP nonmembers above the raw full ranker.

| Cell | N | Highest standalone read | Leading no-pop drop effects |
| --- | ---: | --- | --- |
| Public member C2/sk=F | 615 | Structure/slate .31176, neighbor .29443 | Structure/slate .13167, neighbor .03308, inverse .02631, forward .01603 |
| Enveda C2/sk=F | 536 | Omni .74323, forward .73054, R .72342 | Structure/slate .04064, Omni .01212, R .00672 |
| Public nonmember C3 | 580 | Forward .24905, Omni .23946 | Structure/slate .04433, neighbor .03099, inverse .02886, forward .02395 |
| NP nonmember C3 | 97 | Structure/slate .47524, neighbor .42374 | Structure/slate .13151, neighbor .07314, inverse −.05726 |
| C1 across pools | 175 | Structure/slate .70606, exact library .63959 | Structure/slate .08098, forward .02241, exact library .01499 |

On NP nonmembers the no-pop neighbor cost has paired interval
[+.01971,+.12346]. Removing the historical inverse helps by
.05726 [+.01608,+.09895]. The same removal costs .02886
[+.01567,+.04399] on public nonmember C3. The public-member
C2/sk=F cell also loses .10772 when dropping popularity from
the full ranker. On all C3, the popularity cut changes MRR by
+.00136 [−.00925,+.01090]. The broad W1 popularity lift is
concentrated in historically favorable cells.

The 17-column structure/slate family mixes route, library and
generation provenance with mass and formula-list geometry.
The no-pop baseline contains all 17. Dropping them yields the
archived .49987 noprov overall, .50175 on NP nonmembers and
.47496 on the 1,713 donor-key-disjoint bags. The last number
still leads V2 R4 by .18564. This isolates an incumbent input
advantage but does not identify which of the 17 signals would
transfer or which can enter a pure-spectral head.

CPU 26120 verified all 24 score tapes and the unchanged W1
identity and V2 score rank ledger. It took 4.76 in-scope CPU-s,
10 lease-s, and .84 GiB sampled anon. The 24 valid refits used
14,524.81 CPU-s total and peaked at 3.38 GiB anon per lease.
Including the complete parity fit, the totals were 15,306.07
CPU-s and 3.56 GiB. No GPU was used for the autopsy.

[Full cell and family ledger](../../data/tmp/w1_autopsy_20261125/family/read.json) ·
[Exact 300-round archive parity](../../data/tmp/w1_autopsy_20261125/archive-check.json)

### 2026-11-25 · Stage 3 evidence priorities

1. **Qualify the new Flash analog path and the neighbor summaries it omits.**
   The original R25 sidecar chooses the roster with Flash-Entropy
   and writes measured cosine/modified-cosine values. Mainline
   `e862e160` now adds the raw entropy, Flash × Tanimoto, entropy⁴
   weights and normalized aggregate with literal self-key exclusion.
   Prioritize that already-staged arm. Hold the aligned prefix fixed,
   compare R4 to R25 at matched feature settings, then disable Flash
   at fixed R25 to measure the increment on identity-disjoint W1,
   NP500 and clean z. The target cells are public C2/sk=F and
   public/NP nonmember C3. If the learned Flash projection leaves
   the ANB gap, compare an explicit max(Flash × Tanimoto), top-1/top-5
   Flash-ranked shape and query donor-confidence summary. Validate
   the live producer, which cannot yet emit native signed Flash
   evidence for the enabled head.
   The V3 R4 diagnostic already gained .03461 on 1,713
   donor-key-disjoint bags, leaving .20644 to no-pop. Its
   permutation failure leaves clean training and readout
   admission as separate conditions for the Flash arm.
   [V4 Flash input and serving scope](2026-11-25_iso-rag_v4-flash-analog-readout.md)

2. **Read independent fragment intensity and actual competitor density.**
   The forward family has the strongest broad spectral standalone
   read, .34748. Keep current Stage 3 fragment coverage and peak
   comparison, and test a guarded independent forward channel with
   per-acquisition density, explained intensity, and loser margin.
   Preserve its spectrum-relative comparison over the frozen
   full shortlist or a measured bounded approximation. The archived
   forward `readout` receives this density information. Guarded
   cuts-only readouts or a matched spectral teacher can test it
   without inheriting the archived model’s exposure. Enveda C2
   gives the clearest current signal, with .73054 forward-only
   versus .57476 V2 no-RAG.
   [Guarded independent forward comparison](2026-11-24_simdata_matched-forward-read.md)

3. **Test explicit native Omni V4 R separately from the trunk upgrade.**
   The Stage 3 extractor uses structure, query, kinetic emission
   and per-scan LL. It has its own comparative head. It does not
   consume the pretrained native `r_cell` or `r_list` scores by
   loading the Omni backbone. Read guarded V4 LL and R separately
   on identical candidates and add the native R terms as a centered
   or distilled signal only if they lift the largest Enveda gap
   and pass the permuted-proposal gate. R alone beats the LL-group
   refit .31907 vs .29335 W1 and .72342 vs .67352 in Enveda C2/sk=F.
   The archive includes historical exposure, so a literal Kin2
   score or parameter transplant has no strict-panel admission.
   [Native R audit](2026-11-25_omni-np_kin2-gap.md)

4. **Make exact-reference evidence a separate C1 test.**
   On C1, exact-library-only .63959 substantially exceeds V2 R4
   .43488 and diagnostic V3 R4 .51647. Retrieve independent
   references by candidate identity within the allowed role
   and read high-resolution full and
   precursor-stripped entropy across compatible scans. V3 reads
   an exact branch on the signed prefix, while R25 widens the
   analog tail without authorizing exact matches there. Hold out
   acquisition copies and read C2/C3 false-reference negatives
   alongside C1 before promoting this channel.
   [Independent C1 reference opportunity](2026-11-24_iso-rag_c1-cross-adduct-opportunity.md)

5. **Require a targeted gain before adding another inverse representation.**
   The six released inverse scores are an independent view that
   the archived Stage 3 head does not read. Their sign reverses
   between public and NP nonmembers. Use only a clean S1-P or
   Spec2FP successor and test disagreement-conditioned gains on
   shared hard rivals, with explicit NP nonmember and permutation
   vetoes. There is no released feature-family ablation for
   DreaMS or Spec2FP.

The deployed ranker has wider shortlist context even at fixed K128.
A separate matched test of count, formula competition and robust
spectral pool statistics can preserve this context without
adding candidate source or popularity to the spectral score.
Keep route and catalogue priors in the separate calibrated decision
layer. W1 cells choose what to test. The archived combiner's
historical exposures and the intervention's fixed nomination
prevent using these deltas as hidden-board gain estimates.

### 2026-11-25 · Historical mask and V3 bridge

Job 25997 published both exact V3 W1 score tapes. Attach their
rank table only after equality with the frozen V2 ledger, and
publish the same family interventions under the 2,740-bag
historical and 2,736-bag broader copy screens. No new fits.
V3 score interpretation follows its checkpoint-specific NP500
permutation verdict and exact-donor role in the
[paired cell result](2026-11-25_w1-autopsy_cell-gap.md).
Forecast 5–25 CPU-s (floor 4) and .8–1.3 GiB anon (floor .6),
two CPUs, 2.8 GiB cap, 110 s and zero GPU. The additional
historical crossed cells reuse all candidate scores already in
memory. The four mask changes should not move a family drop
by more than .003 overall.

CPU 26129 matched all 351,632 physical rows and all old ranks,
then published the 13 crossed cells under each mask. It used
5.89 in-scope CPU-s, 14 lease-s, and .83 GiB sampled anon. The
largest overall drop change across masks is .00050. On the
2,740-bag historical bridge the no-pop drop costs are .07418
structure/slate, .01845 neighbor analog, .01404 Omni, .01351
forward and .01034 inverse. The main ordering is stable.

[Complete both-mask refit and V3 ledger](../../data/tmp/w1_autopsy_20261125/family-complete/read.json)
