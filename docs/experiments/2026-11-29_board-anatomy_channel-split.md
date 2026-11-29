---
date: 2026-11-29
line: board-anatomy
arm: channel-split
status: completed
result: Public channel probe 59109045 scored .074 (preregistered forecast .075 [.025,.145]); complementary member credit .444 (85.7% of .518). W1 v2 hyp-only .23681 [.21886,.25373] on 1,952 issued queries.
topics: board-probes, eval-protocol, kaggle-serving, metric-key
---

## 2026-11-29: channel-split (board-anatomy)


### Forecast before live channel scoring

Forecast board hyp-only MRR@25 **.075**, with a working 95% prediction
interval **[.025, .145]**. The older .510 non-PubChem row mask gave
.063. The preliminary exact W1 v2 lane-0 winning-slot join gives
.173 on explicitly generated or written nonmembers before removing
library overlaps and resolving one unjoined hit. W1 class simulation
makes its absolute channel credit unsuitable for direct transfer.
The forecast deliberately allows both a weak transfer and stronger
generation than the .510 read. No public v7-fix mask score enters it.
The historical .518 implies .443 as the complementary point forecast.

Freeze the exact issued slots. A library or catalogue flag takes
precedence over a generated flag. Preserve generated/written slots
without those memberships. Audit any remaining origin before making
an additive channel claim. Direct masks measure credited RR. They
do not recover the share of absent truths, or the recall on those
truths, without separate denominators. Test the official metric on
invalid unique text tokens occupying masked positions.

The hosted visible run uses a 19,170 s limit, 1.5× the archived
3.55 T4-h commit. The full run is required to validate the issued
roster and member flags after writer insertion. The official scorer
fixture gives .5 to a true second-position key after an invalid
dummy and zero to two distinct invalid dummies. Kaggle showed
24.61 GPU-h available before the third push. Protect v8's 10 T4-h
through the scoring submission gate. The visible kernels have no
dependency on any score from each other.

## 2026-11-29 · Issued W1 read and launch gate

Join the census's issued winning key to `slot_fill.parquet` and
`stage2.parquet` on lane, qid and ik14. Include de novo writes,
unguided edits and guided edits outside the catalogue/library flags.
Guided edits are a distinct flag from `generated` in the frozen
parent. On lane 0 (392 W1 queries), the mask is **.23417
[.19676, .27361]**. The five available v2 censuses (lanes 0, 2, 3,
4 and 5) give **.23681 [.21886, .25373]** over 1,952 queries,
paired by the issued truth and bootstrapped by family. Member
credit is .48995 and unclassified credit is zero. The preliminary
.173 did not include guided edits. The board forecast stays
.075 [.025, .145]. At 133 independent owners and mean .075,
bounded per-query RR permits sampling SD up to .0228. The wider
working interval also reflects uncertainty in transport.

The mounted writer is verified by its archived SHA-256. Its
runnable copy applies the mask at final issuance using
`in_pubchem/in_coconut/in_lotus/in_library`, `generated/guided`
and the actual written rows. A fixture with a member edit, a
library row, a nonmember edit, a guided edit and a write verifies
precedence and unchanged positions. The official scorer keeps
invalid nonempty strings in position. Exact additive credit uses
one matching issued key per query and a matched frozen full
score. The subtraction cannot distinguish true global catalogue
absence from missing membership flags.

Kaggle refused the third simultaneous batch GPU session.
`casmi-board-channel-watch.service` holds the bounded push for
the first available slot. It checks both reserve limits, performs
the full 400-query visible slot/import comparison, and submits
after the approved rank pair has its IDs and v8 remains funded.
It records the final score and reports it to the lead. No
third slot has been consumed at this receipt.

[W1 channel receipt](../../data/tmp/board_anatomy_20261129/channel-w1.json)
· [Private probe watcher](../../data/tmp/board_anatomy_20261129/channel-watch.log)

### Seven-lane served trace cross-check

The v8 GPU-issued flags (`981d0f0e81f56a5f814b3c97db9a3b8885b54f91137c4f4cdd9079687850c082`)
join to 2,736 owners on the signed W1 truth ledger. The served
writer's own hyp rule gives .26961 [.25354, .28579]. Adding the
final probe's explicit library flag, guided/nonmember requirement
and literal positions gives .26888 [.25290, .28502]. The whole
served list scores .79579 [.78095, .81062]. These served boosters
are in-sample on W1.

Across held-fold CPU writer replays, the writer hyp rule gives
.24246 [.22818, .25712] on 2,736 owners and .24319 [.22777, .25812]
on the 2,460 marked exact in the joined replay tape. Intervals
are 95% family bootstrap intervals. These are distinct reads from
the five-lane census. The board forecast remains .075 [.025,
.145]. The channel arm still waits for a batch GPU session.

[Seven-lane receipt](../../data/tmp/board_anatomy_20261129/channel-w1-served.json)

### Hosted parity and public submission

The hosted v1 mask matched all 10,000 fresh issued slots exactly
and the 400 query IDs bound to the converted visible roster.
Against archived v7-fix, 326 queries had symmetric literal
multiset distance 0, 68 had distance 2, and six had distance 4.
Rank one was identical on 399/400. The lead approved distance
≤4, changes on ≤25% of queries and ≥398 identical heads. The
single changed head can affect the visible mean by at most
.0025 through that head alone. It does not bound tail effects
or transfer the bound to the hidden cohort.

Import and frozen-runtime checks passed. Kaggle reported three
slots and 17.04 GPU-h before scoring admission. With visible
rehearsals complete, the new arm budgets 4.5 GPU-h if its scoring
rerun is charged, leaving 12.54 GPU-h from that reading. The
charging of other pending hidden reruns is unverified. A fresh
remote lookup found no prior channel write. Kaggle accepted
exactly one channel submission, **59109045**, and left two slots
reserved for v8. Its score is pending.

[Hosted mask parity](../../data/tmp/board_anatomy_20261129/channel-visible.json)
· [Public submission receipt](../../data/tmp/board_anatomy_20261129/channel-submission.json)

## 2026-11-29 · Public score received (`59109045`)

Kaggle submission **59109045** completed with public score **.074**, matching the
preregistered forecast of **.075 [.025, .145]** within .001.

Combined with the completed v7-fix rank probes (`B = .518`, head `59099509 = .440`,
tail `59101443 = .481`, implied top-25 reach `R = .789 [.701, .888]`):
- **Nonmember hypothesis channel credit:** `.074` (14.3% of `.518`, squarely inside
  the `.04–.12` two-channel regime).
- **Complementary member channel credit:** `.518 − .074 = .444` (85.7% of `.518`),
  subject to replay-drift sensitivity (399/400 identical visible heads).
- **Strategic implication:** Both channels contribute materially, and the dominant
  headroom remains within-top-25 ordering (`.271` MRR across 34.9% of queries at
  ranks 2–25) plus cross-channel member-vs-hypothesis calibration (verified locally
  by `v8-unify` Arm 2).
