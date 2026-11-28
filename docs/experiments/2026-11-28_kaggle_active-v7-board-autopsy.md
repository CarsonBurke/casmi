---
date: 2026-11-28
line: kaggle
arm: active-v7-board-autopsy
status: running
result: '59026911 .509 vs v7-fix .518; forecast mixed an unserved C3 suffix, W1 full shelf and H2 strata with opposite deltas. Visible T4 n=16 delta −.01042 [−.14583,+.12500]; hidden component attribution unidentified. C3 probe misses .004 noise gate. H1 same-nominee E2E +.06661 [+.02067,+.11411]; T4-FP16 combined read timed out in Forward. Native Forward diagnostic queued.'
topics: kaggle-serving, release, eval-protocol, prior-shift
scratch: data/tmp/kaggle_v8_20261128/
---

## 2026-11-28 · Active-v7 public miss

Kaggle 59026911 completed at .509. The v7-fix incumbent (58811858) scored .518. The
forecast was .528 [.518, .538]. Freeze v7-fix as the serving control. The public
contrast changed several components at once and gives one equation for their
effects and interactions. The per-query hidden results and stage receipts are
unavailable.

### Prediction for the H1 serving replay, registered before queueing

Run the immutable package-v7 kernel on the same 154-query competition-format H1
mount used by the archived v7-fix replay. Compare the legacy handoff, new Stage 2
and final C3 output. The archived incumbent H1 job completed the legacy stage
but reached its time limit during writer generation. Include its emitted list
as an additional Stage-2 control. Compare issued MRR@25 with the paired 95%
query-bootstrap interval. H1 is catalogue-present, and its acquisition guard
should route zero C3 queries. Predict a Stage-2 contrast of −.01 with a
plausible range of −.06 to +.04 against the matching handoff. This checks the
served Stage-2 change on H1 and its difference from the archived H1 proxy.

The full H1 path has 1,997 input scans and at most 19,712 rows in the new
Stage 2. The analytic work includes legacy retrieval and scoring, then exactly
one E2E backbone pass with two readouts and one forward, TreeCross and dual-writer
read per row. Predict about 500 GPU-s of scoring and 0.8 CPU-h across the
handoff and new readers. Scale from the 500 s legacy and 411 s new engine
reads on the larger archived evaluation, with extra per-query work from H1's
13 scans/query and cold compilation. Budget 22 min, four CPUs, 10 GiB host
(predicted peak 8 GiB, dominated by the legacy handoff), 19 GiB GPU. Link to
existing immutable assets locally. Preserve engine, shortlist and stage
receipts. H2 stays sealed.

### Why the forecast missed

| Evidence used at release | Scope it measured | Consequence for the forecast |
|---|---|---|
| W1 donor-disjoint .63792, Δ +.02726 [+.01682, +.03728] | Family-OOF ranker on the 853,685-row shelf, with writers scored across the shelf, versus `full_2q`. | Serving runs the exported full-fit booster on up to 128 readable nominees ordered by the **final legacy Stage-2 score**. It moves the tail below them. This changes coverage, feature missingness, and the comparison population for percentile features. |
| H2 .64821, Δ +.00542 [−.0185, +.0277] | The published result compares the shelf booster with legacy Stage 2 on the shared locked shortlist. | The .518 board incumbent also used the frozen C2 slot-fill writer and a different overlay. The H2 comparison had no exact-reference truths and excluded all 100 MultiplexHeavy C3 queries. |
| C3 W1 .69122 and expected public uplift +.004–.010 | The export used a legacy `full_2q` parent and added a 20–50% routing suffix. | The submitted kernel used the legacy 20% prefix on the **new** Stage-2 parent. The exact-ranks archived prefix-only replay on the old parent was .66940, .02182 below the cited number. The published +.0080 offline contrast would yield +.0016–.0024 at 0.2–0.3×, even if the estimand matched. |

On the published H2 strata, the shipped shelf booster lost .01308 on Core207 and
gained .02458 on MultiplexHeavy200. Holding those stratum effects fixed, its
mean delta changes sign at 34.7% MultiplexHeavy weight. The test assigned
49.1%. The pooled H2 point estimate transfers to +.00108–.00163 public,
compared with the forecast's +.005–.008 for Stage 2. The latter range matches
0.2–0.3× the W1 shelf comparison. The H2 report counted 231 top-1 hits versus
233 for legacy Stage 2. Source: the committed
[H2 read](2026-11-27_lead_h1-autopsy-and-h2-freeze.md). H2 inputs remained sealed.

Serving also uses a different two-cut feature. The submitted proposal tape
omits candidate `two_cut_hit` and generates `max_two_cut_hit` from a binary test
of positive Forward explained intensity. The W1 fit used measured two-cut
support. On the local 16-query tape, the shipped booster score reproduced
bit-exactly. All 16 query features were 1. Setting them to missing changed
nine top-25 orders and zero top-1s. The archived H2 harness used the live
binary proxy, so this particular skew only invalidates the W1 serving
comparison.

The same Stage2-v5.3 architecture with archived E2E v10 and v10.2 fits gave
W1 shelf .63646 and .63792, respectively, and H1 .52928 and .52674. The
published standalone H2 v10.2 reader beat legacy Omni by .01984. These are
reader diagnostics. An engine contribution inside the deployed ranker needs a
matched refit on the exact serving nominees. The NP500 .09761 permutation
pass applied to the no-provenance W1 fit, whereas the shipped capped-prior
booster uses catalogue and popularity features. SwapGuard measures spectrum
dependence in its declared arm.

Sources are the [v5.3 record](2026-11-27_gemini_stage2-v5-refit.md), the
[release record](2026-11-27_writer-analog_active-v7-kaggle-bundle.md), and
the [C3 exact-ranks addendum](2026-11-27_writer-analog_s2-native-c3-router-replay.md).

### E2E reader isolation on archived nominees

Against archived legacy Omni on the same 19,703 H1 K128 rows (154 queries),
E2E v10.2 lifted expected-ties metric-key MRR@25 from .16450 to .23765,
+.07316 [+.02294, +.12335] by a 10,000-draw family bootstrap (143 families).
On NP500's fixed K64 tapes (500 queries), it lifted right-spectrum MRR from
.60045 to .63841, +.03796 [+.01133, +.06479]. Its permuted MRR rose from
.09043 to .09939, +.00897 [−.00537, +.02420], below the .100 absolute gate.
This discounts a standalone E2E regression in these regimes. It leaves
combiner effects and transfer open.
[Digest-bound reader receipt](../../data/tmp/kaggle_v8_20261128/standalone_readers.json)

### Issued-answer contrasts

| Contrast | Queries | Issued MRR@25 | Paired delta [95% molecule bootstrap] |
|---|---:|---:|---:|
| Actual Kaggle T4 commits, v7-fix → active-v7 | 16 | .93750 → .92708 | −.01042 [−.14583, +.12500] |
| Local reduced fixture, legacy handoff → v5.3 Stage 2 | 16 | .64740 → .62188 | −.02552 [−.15104, +.08177] |
| Local reduced fixture, v5.3 Stage 2 → 3-engine C3 | 16 | .62188 → .61667 | −.00521 [−.01563, .00000] |

The actual cloud pair used the active-v7 kernel's declared 16 IDs selected
from the hashed visible placeholder, including every ID in both arms. Two
queries gained and two lost. The local fixture had the same IDs but 63 scans
versus 50 on Kaggle. It changed nine top-1s at Stage 2 and zero at C3, with one
C3 reciprocal-rank loss. The Kaggle commit issued seven C3 inserts versus
three locally. These are training-copy diagnostics. The visible log confirms
the full chain finished on its 16-query commit. Hidden scoring can publish an
interim Stage-2 list on a C3 error, and the public status does not expose its
stage receipt.

The historical near-incumbent fit (`.23 ± .16` SE, 10 arms) and paired
public MDE (.03–.07 for historical changes) warrant a wider interval than
[.518, .538] for a simultaneous change of this size. The visible pair alone
has SD .0237 projected to 133 queries under its empirical delta distribution.
That is a scale check, since those queries are training copies.

**Decision.** Keep v7-fix (.518) as the release control. Compare all release
candidates with the exact incumbent before choosing a v8 base. Existing
evidence establishes forecast errors and a local Stage-2 regression signal.
The public miss cannot yet be assigned to E2E, the ranker, C3 or the old
slot-fill writer's removal. A shipped-v7 C3-on/off pair identifies the
insertion effect on the active parent, with the same nominees and parent
scores. A separate matched Stage-2 refit with E2E removed identifies the
reader's effect on that validation population. For the board, neither
counterfactual has an observed hidden score.

`scripts/kaggle/rehearsal_score.py` now binds fixed rosters and inputs,
scores issued order with competition keys, and reports paired intervals.
`docs/validation.md` defines the forecast comparison and mixture read.
The digested T4 comparison is in
[`remote/summary.json`](../../data/tmp/kaggle_v8_20261128/remote/summary.json).

## 2026-11-28 · Probe power and chemistry weighting

The lead set a public paired SD gate of .004 for the Stage-2-only probe. For
a paired contrast with mean Δ and at most a fraction f of queries changed,
E[d²] ≥ Δ²/f. The archived 20%-prefix exact-ranks C3 replay on the legacy
parent gave Δ +.04021 strict and +.05874 donor-disjoint. At most 549 queries
could change in either stratum. At 133 public queries this gives **SD floors
.00696 strict and .00742 disjoint** under those respective mixtures, before
run jitter. These floors describe the archive, and hidden mixture and parent
effects remain unknown. The mismatched visible 16 lack the coverage to
justify a lower floor for the submitted C3. **The probe failed the
authorization gate.** The kernel is staged locally and its publisher passed
the signed 16-row intermediate file check. No Kaggle write was made.

On the same 154 H1 IDs, the frozen reader K128 and a K128 selected by the
archived incumbent's final Stage-2 score share just **13,206/19,703** rows
(67.0%) and differ on 153 IDs. The latter is a production nomination proxy
before the readability join. This shows why rescoring the archived K128
alone cannot reproduce the live stage. See the
[nomination receipt](../../data/tmp/kaggle_v8_20261128/h1_nomination_overlap.json).

The [v6 retrieval record](2026-11-27_specworld_substructure-v6.md) reports
.86457 W1 donor-disjoint recall and .74675 H1. Both its spectrum encoder and
its whole-catalogue scorer receive the query's truth formula in that
experiment. Before using v6 for the next submission, evaluate the shortlist
union on the measured mass-window formulas. Formula selection and
cross-formula allocation within the same K budget are parts of that test.
A union built with the archived truth-formula weights would leak labels.
In an archived selector diagnostic, order each query's formulas by their first readable
legacy nominee. The first formula covers 93.93% of donor-disjoint W1 and 97.40% of H1.
Intersecting that selection with v6's archived true-formula per-formula R@128 gives
union ceilings .89842 and .92208 against legacy .69060 and .81818. Four formulas
raise the W1 ceiling to .91886, with H1 unchanged. These are conditional upper
bounds for that selector and per-formula budget. The single global K cap, production
query inputs and all engine scores remain to be tested.
[Formula selector receipt](../../data/tmp/kaggle_v8_20261128/formula_nomination_ceiling.json)

The new `scripts/kaggle/board_forecast.py` uses the .510 release, the
PubChem-absent mask (.063), and the NP-headed mask (.390) to infer a mixture
over W1's three sources and two archived PubChem-presence strata. It
requires a complete paired rank tape, including misses, and saves the
weight of every W1 query. It reports the historical 0.2–0.3× transfer on
the **unweighted** delta for which the historical slope was fitted. The
probe-weighted mixture is a separate sensitivity calculation. Multiplying
by .25 after weighting would shrink twice if the old slope already
captured much of the composition shift.

On the archived .498→.510 contrast (2,750 queries), dev Δ +.05580 becomes
**+.01385 [.00444, .02959]** under the chemistry-mixture model (median and
90% interval). Historical transfer gives **.5120 [.4883, .5346]**. Direct
transfer under the chemistry mix gives **.5113 [.4935, .5369]**, against
.510 observed. The weighted public paired SD was **.01023** [.00714,
.01372]. These intervals are model-based sensitivity results. The fits
omit the explicit .012 contrast but use .510 and two probes from the
same board, so the exercise is partly in sample. The six cells inherit W1
coverage and C1/C2/C3 composition within each cell. The archive marks
structures with no truth candidate row as PubChem-absent, so the cell is
an archived presence proxy. H2 remained sealed.

[Weighted forecast receipt](../../data/tmp/kaggle_v8_20261128/forecast/forecast.json)

### Correction to the v6 W1 union ceiling

The preceding .89842/.91886 W1 union ceilings use v6's **unmasked**
catalogue, as recorded by `FormulaCatalogue`. Of the 404 new truth
hits, **349 are W1 C3**. The exact catalogue rows for C3 are excluded
under the W1 validation policy. The remaining 55 gains are 4 C1 and
51 C2. Retaining the legacy slate and counting only v6's eligible C1/C2
recoveries changes the conditional W1 union ceilings to **.71454** using
the first nominated formula, **.72096** using four, and **.72271** with
the truth formula (all at the generous per-formula K128 budget). The
H1 bound still describes a catalogue-present evaluation. These are
recall ceilings for the archived v6 scores, preceding any rescoring or
ranker refit.
[Class-stratified receipt](../../data/tmp/kaggle_v8_20261128/c3_masked_retrieval_ceiling.json)

### Frozen-parent Stage-2 replay

The full cold H1 replay spent over 15 minutes before the inverse
scores returned from a 2,295,090-row candidate pool. Most of the job was
legacy CPU featurization. This blocked other GPU work and left insufficient
lease for the new Stage-2 read. Stop job 28494 and use the archived H1
v7-fix Stage-2 dump and full ranked table as a frozen parent. Both arms
now share the legacy pool. The treatment runs the original active-v7
Stage-2 readers and booster on the first 128 legacy Stage-2 nominees and
uses the production shelf merge. H1 has no C3 intervention in this read.

Prediction against the archived Stage-2 list is Δ −.01 [−.06, +.04].
Reuse its 1,997 spectra and metadata. Pack at most 19,703 drawings once,
count one row-acquisition edge tape, and run each served reader once.
Expected 200–350 GPU-s and 0.2 CPU-h, with around 5.5 GiB host and
8–10 GiB VRAM. Admit 7 GiB host, 13.5 GiB GPU, four CPUs and an
11-minute lease. This answers the paired Stage-2 question, with the
legacy generation frozen to the incumbent archive. Run with FP16 T4
kernels on the local 5090.

On the exact frozen 19,703 nominees, the standalone E2E read is
**.23159 versus .16498** for legacy Omni, issued-order Δ **+.06661**
[+.02067, +.11411] (154 molecules, paired 95% bootstrap). The fixed
keys are behind the production ranker selection proxy, with no added
truth rows. This reproduces the E2E gain on both archive geometries.
[Fixed-nominee E2E receipt](../../data/tmp/kaggle_v8_20261128/h1/same_slate/score/summary.json)

The combined frozen-parent replay's 255,562 candidate–spectrum pairs
overran the packed Forward FP16 lease. E2E finished and its score
tape was saved. A follow-up reuses those exact E2E scores, all packed
geometry and spectra, and switches only Forward attention to the
available native FlexAttention backend on the 5090. The dtype and model
are unchanged. This can answer the Stage-2 score question and does not
qualify T4 runtime. Predict 200–430 GPU-s including cold compile and
two writers, .15 CPU-h and 5 GiB host peak, with a 7 GiB host, 13.5 GiB
VRAM and 10-minute lease. It skips if the full packed replay completed.

The cold handoff cancellation had 4.9 GiB peak anon. MLQ 28545 timed
out at the updated 16-minute lease with 3.2 GiB peak anon in MLQ's
outer accounting. Sampled VRAM was 10.9 GiB while packed Forward
was still running. No combined score was emitted. The native
diagnostic is MLQ 28573.

The first native retry, MLQ 28573, stopped before inference because the
replay resolved the archived drawings against its new output directory.
The corrected retry, **28576**, binds the unchanged drawings to the
original pack directory. It is queued on GPU memory admission.
