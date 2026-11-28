---
date: 2026-11-28
line: kaggle
arm: active-v7-board-autopsy
status: running
result: '59026911 .509 vs v7-fix .518; forecast mixed an unserved C3 suffix, W1 full shelf and H2 strata with opposite deltas. Visible T4 n=16 delta −.01042 [−.14583,+.12500]; hidden component attribution unidentified. H1 live replay queued.'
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
