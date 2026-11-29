---
date: 2026-11-29
line: board-anatomy
arm: score-probe-design
status: running
result: Both exact v7-fix probes pass the 400-row visible parity and official metric checks. Preregistered H=.450, S=.476 and reach=.675. Private v1 rehearsals pushed after verified runtime restore. Scored runs await visible replay parity.
topics: board-probes, eval-protocol, kaggle-serving, prior-shift
---

## 2026-11-29: score-probe-design (board-anatomy)


### Forecast registered before sizing the probes

Expect the historical archives to contain scalar credit and
intervention contrasts, with no scored-run covariates. Expect fewer
than four submissions to distinguish a large issued-ordering deficit
from a large issued-reach deficit and test one actionable region.
Predict a 95% half-width above .05 for a one-shot randomized tail
reach estimate on 133 owners. Predict display rounding below one quarter
of that half-width. Require authorized execution and matched release
completion before any score may be interpreted. Design only. No model
fits, submissions or GPU work. Expected <10 CPU-s and <0.25 GiB RSS.

## 2026-11-29 · What the scored archives expose

The contemporaneous v7-fix log and issued CSV bind to the visible
400-ID roster. The scoring rerun has no archived stage receipt.
The kernel attaches the scored input only inside the scoring
executor. The host summary reports timsTOF, about 400 molecules
and a full-cohort median neutral mass of 348 Da, with a maximum
of 1,159 Da. It supplies no row-level features or joint moments for
the nominal 133-owner public slice. The API archive has leaderboard
scores. The probe logs that print counts describe the visible
commits. None supplies the scored joint covariates or a density ratio.

| Existing public read | What it measures |
| --- | --- |
| .510 NP-headed query mask .390 | Credit on the selected query cohort, 76.5% of .510 credit. The prevalence of NP-headed queries remains unknown. |
| .510 non-PubChem row mask .063 | Issued rank credit on rows with that archived membership flag. It gives a lower bound on the share of queries with a scoring row in the set. The .20–.27 absence range uses additional panel and conditional-credit assumptions. |
| .510 library row mask .157 and intensity floor .003 | Issued credit on library-marked rows and on floor-qualified queries, respectively. The mapped C1 share .13–.22 uses the old .151 library-only anchor and modelled dev response. |
| nopop-safe .502 vs v7-fix .518 | Observed −.016 difference with an overlay change. The inferred nonmember shift depends on dev deltas and historical calibration. |
| Old W1 top-1 .417 and ranks 26–50 page .012 | Same-family evidence for old W1. Its top-1 and MRR imply issued R@25 anywhere in [.551, 1]. The page's within-page reciprocal credit depends on order. It cannot bound all deeper reach tightly or serve as a v7-fix control. |
| .510 joint probe model and historical scale | Condition on public outcomes. Any agreement with those same masks or .510 is in sample. The two exact deltas share a release chain and cohort. |

The D1 low-literature mask has a staged archive and archived
visible counts. No numeric public D1 outcome was verified.
There were no ratio fits, overlap estimates or ESS calculations.

[Scored-cohort protocol](2026-11-28_kaggle_board-protocol-cell-panel.md)
· [Probe definitions](2026-11-20_kaggle_board-probes-for-the-hidden-population-cpu-only.md)
· [Joint .510 model](2026-11-21_kaggle_the-np-head-read-and-the-hidden-population-s-joint.md)
· [NOPop comparison](2026-11-24_lead_board-member-advantage-from-nopop.md)
· [D1 record](2026-11-24_kaggle_d1-rows-lowlit-np-board-probe.md)
· [Rank moments](2026-11-28_ideate-system_rank-moment-identification.md)

## 2026-11-29 · Minimum useful probe sequence on v7-fix

Take B as the parent issued MRR@25, H as the fraction at rank 1
and R as the fraction in the issued 25. Issued ordering headroom is
R − B and issued misses contribute 1 − R. With B=.518 the two
are equal at R=.759. This split concerns the scored list.
Deeper and never nominated are both misses at this cutoff.

1. **Head only.** Preserve each final rank-1 key. This reads H
   directly. At n=133 each hit contributes .00752, above .001
   display granularity. Assuming exact cohort size, identical route
   completion and zero credit for vacant slots, rounding of ±.0005
   identifies the hit count. This probe also tightens the existing
   bound to R ≥ H + 2(B − H). Cost one submission.
2. **Randomized tail with head fixed.** Independently and uniformly
   permute slots 2–25 of each exact-parent issued list. Its expected
   score S is H + .1173316 × (R − H). Report R as
   H + (S − H)/.1173316, alongside R − B and 1 − R.
   At tail masses .15, .25 and .40, the conditional permutation
   score SDs are .00360, .00464 and .00587. The corresponding
   approximate 95% reach half-widths are .060, .078 and .098.
   The worst display-rounding contribution to R from the two
   scores is ±.00803. With separately verified zero-credit padding
   at rank 1, shuffling the tail with the head masked reduces the
   rounding bound to ±.00477. Use the fixed-head arm otherwise.
   Cost one submission. Invert the finite-cohort permutation
   distribution over the feasible tail counts for the final interval,
   accounting for score rounding and a measured parent jitter bound.
   The nominal intervals above describe permutation on the fixed
   public cohort. Sampling uncertainty for transfer to other cohorts
   is additional.
3. **Rank 2 in one prespecified region, conditional on the first two
   reads.** Measure the joint hit share p(G, rank 2) by promoting the
   incumbent's second key to first for queries in G and blanking all
   other slots. Use the lowest margin quartile as G, with its
   numeric cutoff frozen from an eligible archived served-scale
   query tape without truth or score access. If the archived margin
   lacks serving parity, freeze a neutral-mass predicate such as
   ≥550 Da instead. A score of .03–.08 would mean .015–.040
   ideal rank-2 promotion headroom in that region, before harm to
   rank-1 truths. These are sensitivity values. Rounding is ±.0005,
   or ±.00025 on that ideal gain. The population-sampling 95%
   half-width on the hit share at n=133 is about .029–.046.
   There is no permutation noise. Cost one submission per region.
   Use a second region only if its measurement would change the
   choice of intervention. For a tested reranker, change only G
   while retaining the parent outside it. That paired score
   difference measures its net effect in G. A blind top-two swap
   specifically measures .5 × [p(G, rank 2) − p(G, rank 1)].

One fully randomized 25-slot submission is the algebraic minimum
to estimate R using B alone. Its mean reward per hit is .1526383.
Around R=.759 its approximate conditional 95% reach half-width
is .196, with rounding ±.00328. The two-probe design gains precision
by retaining the head and identifies three rank bins. If its interval
overlaps .759, the public scores cannot select the dominant global
source of loss. A regional rank-2 probe measures one part of the
ordering loss and is useful only if that part can change the decision.

For a full breakdown across K exhaustive query regions, first obtain
their public masses p(G) from an authorized aggregate. Mask queries
and retain their baseline order to read B(G), their contribution to
B. Then K−1 such masks and B give total regional loss p(G) − B(G).
Splitting each region into ordering and issued misses requires a
separate regional reach moment, for example a uniform permutation
inside G with rankings preserved outside it. Use the global reach
estimate for the last region by subtraction. A page of ranks 26–50
from an explicitly bound wider shelf, uniformly permuted into the
issued slots, estimates reach in that page alone. It contributes
one further submission, with the same .1526383 conversion and
permutation error scaled by the page's hit share. True unreached
mass needs coverage of the whole declared shelf. Predicted class
and formula bins are observable predicates. Masked scores cannot
recover latent true-class or true-chemistry prevalence.

Each authorized probe costs one Kaggle submission and one scored
incumbent rerun. Apply it at final issuance after key deduplication
and every incumbent stage. Budget up to the observed 3.55 T4-h
for the full visible v7-fix commit. Historical narrowed probe commits
cost .58 T4-h on the earlier release, with the full scored rerun
still required. Two full-sized visible commits would cost 7.10 T4-h
and three 10.65; a narrowed v7-fix probe needs its own timing receipt.
Transformation cost is one pass over at most 25 keys per query.
Bind the parent release, public cohort, route completion, mask,
shuffle implementation and frozen seed before the probes.
Check the authorized scorer's treatment of vacant positions,
metric deduplication and any fill keys. If hidden parity cannot be
established, the old .518 is a weaker control. A matched fresh
parent would add one submission and still requires route assurance.
A .002 historical run-jitter sensitivity on S − H would add about
.017 on inferred R, comparable to part of the sampling uncertainty.

No Kaggle action was taken. Independent review checked the moment
identification, rank lattices, rounding and regional interpretation.
Arithmetic used <.1 CPU-s and 21 MiB process RSS in the measured
calculation. H2 stayed sealed and V4 was unexposed.

[Historical probe costs](2026-11-24_kaggle_d1-rows-lowlit-np-board-probe.md)
· [Rerun and precision evidence](2026-11-20_kaggle_the-public-board-as-an-instrument-cpu-only.md)

## 2026-11-29 · Forecast for the approved v7-fix probes

Before launch, forecast **H=.450**, **S=.476**, and **R=.675**.
Plausible forecast ranges are H .38–.50, S .40–.54 and R .55–.85.
The old W1 H=.417 and its broad reach bounds anchor the scale.
I expect v7-fix's improvements to move head credit modestly and the
result to remain closer to an issued-reach deficit. This is a forecast.
The frozen comparison is B=.518 and the decision threshold is
R=.759, with ordering dominating above it. Call the read decisive only
if the conditional 95% interval excludes .759.

Use a fixed seed of `20261129`, a SHA-256 digest of each molecule ID
and a separate NumPy PCG64 Generator for each molecule. Do not
reroll any seed. Estimate R as H + (S − H)/.11733159073972946.
Use the nominal n=133 and verify it against the attainable H lattice.
Condition on the observed head count and invert the distribution of
the sum of the reciprocal rewards of the feasible tail-hit counts.
Include rounding of both displayed scores and provide a separate
sensitivity to .002 parent jitter. Report the estimate, interval
and implied R − .518 and 1 − R. Tail rows with 2–24 candidates fail
the parity gate because the official metric compacts vacancies.
A one-candidate parent row has no tail and is unchanged by the shuffle.

The approved post-processing passes over at most 400 × 25 strings
on the visible output. Forecast <2 CPU-s and <0.25 GiB peak RSS for
the paired transform and scorer fixture. The archived kernel commit
rate is the estimate for each full remote run, 3.55 T4-h visible and
one full scored rerun. No remote run will start until the runtime
mount is verified and the v8 owner confirms both slots are available.

### Frozen runtime restore and visible checks

Both notebook copies preserve the archived v7-fix v1 as an exact
byte prefix (`84cb3b32b77a67454d2513e9467d131e5b350fae46d1b60cf49909aba634c18b`).
Their only code addition is the final CSV transform. All 400
visible heads match byte for byte, and the shuffle preserves all
400 per-query multisets and reproduces byte for byte on repeat.
Both files pass the frozen submission validator. The archived
official metric, executed with its pinned RDKit on two synthetic
queries, gives .5 for one rank-1 hit and one miss, and .75 when
the miss becomes a second-rank hit. The check took .76 CPU-s,
.236 GiB RSS and zero GPU.

The lead approved restoring the exact deleted wheel bundle to
the private slug `casmi-torch-v7fix-frozen`. The release manifest
must match the historical receipt and every payload file must
match its manifest, including all 29 wheels. Use hard links
for local staging and a disk-backed CLI upload archive. Expected
4–8 CPU-s to read and verify the 2.9 GiB once, then 25–100 CPU-s
to archive and stream it, with <.5 GiB process RSS. Admit the ZIP
upload through cpujob, one CPU, 2 GiB, zero GPU. The network
and Kaggle processing delays are separate from the CPU work.

Kaggle's API reported five daily submissions and 28.06 weekly
GPU-h remaining before restore. Preserve two slots and 10 T4-h
for v8. Recheck both before push and submit.

[Visible transform receipt](../../data/tmp/board_anatomy_20261129/visible-receipt.json)
· [Archived host metric](../history/casmi-mean-reciprocal-rank.ipynb)

The nominal cohort size of 133 is an approximation. In particular
the old head score .417 does not lie on its rounded single-hit
lattice. Before seeing either new score, freeze a 120–146 owner
size sensitivity around that nominal count. Use 200,000 fixed-seed
draws from the exact reciprocal-rank rewards for each feasible
tail count to invert central 95% intervals, filtering counts by
the head lattice and the possible range of the .518 parent credit.
Report the envelope and the nominal interval where compatible.
A sensitivity pass allows an extra ±.002 per score for run jitter.
The inversion assumes at most one acceptable tail key per hit
query. Multiple acceptable tail keys would increase expected
shuffled credit per reached query and could inflate inferred reach.

The four surviving cloud input manifests match the historical
receipt by SHA-256. The parent byte prefix and frozen serving
data identities will be rechecked in the staged release before
any push. The v8 owner reserved two slots and 10 GPU-h.

Independent review found that the archived kernel can issue an
interim list when a scoring-stage error occurs. The final append
requires the archived successful ledger sequence
`prior, stage1, guided, stage2` and rejects `fell_back` and
`raised` before touching the CSV. The writer wrapper emits
`fell_back` on writer failure. The visible success and synthetic
writer-failure ledgers both passed their respective appendix checks.
The original .518 scoring-run ledger remains unavailable.

The runtime source inventory matched all 30 payload checksums.
Its private upload is MLQ job 30195, pending the protected v8
gate's admission. The two Kaggle scripts are staged locally.

## 2026-11-29 · Private rehearsals launched

Upload 30195 finished at priority 2 with a 51 MiB anonymous peak.
Kaggle's restored private runtime v1 reproduced the archived manifest
byte for byte and listed all 30 expected payload paths at their
original sizes. The archived notebook also verifies the runtime
payload hashes before installing it.

Kaggle accepted both private notebook commits as version 1.
Pulling them back confirmed byte-identical staged source, the
frozen Docker image and T4 shape, the original competition
attachment and the five verified private inputs. Their source
digests are `5f35db76e37b66e2774190f280df4f4a363cf10f1ddaacd3cd6730d2f247739d`
for head and `96ba1fc0131825e405f7d22056bff0f913b0a65774dcfb84320294228d970198`
for tail. Head was running and tail was queued at the first receipt.
Five daily submissions remained and none of these notebook pushes
used one.

The local `casmi-board-rank-probe-watch.service` waits for each
version's successful visible commit. It verifies all 400 issued
heads and, for the shuffle, each per-query multiset before using a
slot. It rechecks a minimum of three available slots before every
submission, thereby preserving two for v8. It records submission
IDs and the first terminal score pair and reports the frozen read
to the lead. The public scores are pending.

[Private head notebook](https://www.kaggle.com/code/marvintmb/casmi-v7fix-rank-head)
· [Private tail notebook](https://www.kaggle.com/code/marvintmb/casmi-v7fix-rank-tail)
· [Version receipt](../../data/tmp/board_anatomy_20261129/kernels.json)
· [Run monitor](../../data/tmp/board_anatomy_20261129/cloud-watch.log)

### v8 reservation during the rehearsals

The authenticated Kaggle CLI reported 5 submission slots and
27.97 GPU-h remaining with head running and tail queued. The
watcher now checks the daily limit and weekly GPU quota before
each score submission. It reserves two slots and 10 GPU-h for
v8 and budgets 4.5 GPU-h for each new or pending probe score
in case Kaggle charges the scoring rerun. It also budgets the
historical 3.55 GPU-h for any outstanding visible probe commit.
Neither rank probe had used a submission slot at this check.

### Post-upload checksum and import checks

Before scoring, download the authenticated runtime v1 once and
stream every archive member through SHA-256. The minimum is one
remote transfer and one sequential 2.9 GiB hash pass. Expected
5–30 CPU-s for unpacking, hashes and transport overhead,
<.25 GiB process RSS and zero GPU. Use one CPU and a 2 GiB
admission cap. Delete the downloaded ZIP after verification and
retain the per-file digest receipt. Compare the completed
notebooks' frozen runtime receipts with the archived parent
before submitting either probe.

Kaggle metadata confirms `isPrivate: true`. Job 30274 verified
the v1 download's manifest and all 30 payload SHA-256 digests.
The hash process used 4.30 CPU-s and 21 MiB RSS. The admitted
download and check peaked at 60 MiB anonymous memory and used
zero GPU. The downloaded ZIP was removed after verification.

The running head notebook's direct import receipt matches
the original v7-fix across all 29 installed wheels, package pins,
Torch 2.14.1+cu130, CUDA 13.0, driver, import path and both
Tesla T4 devices. The mount slug and elapsed import time vary
between runs. Tail has yet to start. The watcher requires the
post-upload hashes, exact deterministic import fields and
visible CSV parity for each completed arm before submission.

[Post-upload SHA-256 receipt](../../data/tmp/board_anatomy_20261129/remote-runtime-verified.json)
· [Live head import receipt](../../data/tmp/board_anatomy_20261129/runtime-import-head-live.json)

### Runtime limits after launch

Both v1 visible jobs had started when the new runtime rule
arrived. They require a full frozen parent replay to validate
the exact issued order and import receipt. The already-issued
Kaggle runtime limits remain server-side. The watcher logs
status at least every five minutes and stops advancing a
visible run that exceeds 5.325 hours since push, or a score
that remains pending 6.75 hours after submission. Those
windows are 1.5× the 3.55-hour visible observation and the
4.5-hour scoring estimate. They bound local observation and
submission decisions. Kaggle controls termination of the
existing cloud jobs and of hidden scoring reruns.

### Hosted tail parity and approved replay drift

Head v1 was accepted as submission 59099509. Tail v1 preserved all
400 visible rank-1 candidate bytes and all list widths. Its literal
multisets differ on 72/400 queries, with 70 single replacements
and two double replacements. Canonicalizing only the differing
candidates with the competition scorer key leaves 71 single
replacements and one double. The lead approved submitting the
existing tail v1 as issued. The two literal double replacements are
allowed only for that already-reviewed CSV digest
`ab44c052d4cebf263987c49bb3eba1881136c3e062f67acf0b0e8c9f7d990007`.

For the channel and any other replay, require identical rank one,
identical list widths, a symmetric literal multiset difference
of at most two on each query, and changes on at most 25% of queries.
The channel must also mask exactly the selected slots of its own
fresh issued trace. The lead expects less than .003 reach bias
from replay drift if the hidden replacements are predominantly
similarly low-ranked and rarely affect a scoring key. That is
a sensitivity judgment. The visible parity read does not measure
which hidden replacements change recall.
