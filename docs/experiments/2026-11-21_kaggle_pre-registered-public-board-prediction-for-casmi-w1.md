---
date: 2026-11-21
line: kaggle
arm: pre-registered-public-board-prediction-for-casmi-w1
status: legacy
result: pre-registered v5 (S2o-nbL bundle) public board prediction .516, 90% interval .49-.55 (+.006 vs .510); offline posterior-mix +.023 after guard, k .23 to .72; gain on non-member and NP truths, pub members only +.004
topics: kaggle-serving, eval-protocol
parent: 2026-11-20 — Write gate: one distribution over catalogue rows, writes and neither (proposed, predictions)
moved_from: ABLATIONS.md line 24680 at b2b89c7b
---
### 2026-11-21 · kaggle: pre-registered public-board prediction for casmi-w1-writer v5 (S2o-nbL bundle), against .510 · CPU only, written before the commit run's score is visible

`scripts/kaggle/prereg_bundle.py`; outputs `data/tmp/kaggle_20261121/prereg_bundle/` (`prereg.json`, `parts.csv`,
`cells.csv`). Written 21:35 UTC on 2026-11-21. The v5 commit run was still queued; nothing scored.

**Prediction: public .516, 90% interval .49–.55** (Δ against .510: +.006 [−.02, +.04]). The board's paired SD
for this change is .017 (30% of queries touched), so one submission resolves about ±.027. The expected gain sits
inside that noise, as with e180n_fac. Falsifiers: below .49 (the change hurts on the hidden population) or above .55.
Inside the interval, one submission does not discriminate.

**Method** (as in PREREG_e180n_fac, with the current calibration). Offline paired per-query deltas against the exact
.510 replay, read per pool and at the hidden population's posterior mix (e180 .14, pub .43, np .43; np_head
posterior, pub/np split is its prior). These are anchored on the observed .510 through `lb_power`'s transfer fit:
public = k × offline, with k = .23 ± .16 for near-incumbent arms and .72 ± .10 over all 23 arms. That fit replaced
the judge bases, which mis-ranked A3 against W1. The interval draws the offline query SE, the guard correction's
uncertainty, k, the board's paired noise over 133 draws, and .002 run-to-run jitter. The point is the median of the
four bases below.

**Components** (bench v3 dev, 2,750 queries; writer's rebuild `s2o_slotfill/per_query.parquet`). Its W1 release is
identical to the .510 replay on every query.
1. S2o-nbL against stage 2 + 2q (the stage-2 swap, in released lists with .510's INSERT rule):
   - pools: pub +.012, np +.038, e180 +.019;
   - eval-uniform +.017, posterior mix +.024.
   - omni-full's model-level reads at their board mix (stand-in, C3 .198) are smaller: S2o-lm − stage2_q +.007
     [−.001, +.015], S2o-nbL − S2o-lm +.003 [−.003, +.008]. Their sum, about +.010, was never paired directly.
   - The gap between the two (+.007 to +.014) is not explained. Candidates: stage2_q is omni-full's refit, not W1's
     frozen boosters; shortlist RR against released top 25; inserts and metric-key dedup. Both are carried as bases.
2. slot_fill place_v3 on S2o-nbL (read A, panel held out) against the S2o-nbL release:
   - pools: pub +.001, np −.000, e180 +.026;
   - eval-uniform +.0098 (writer's number), posterior mix +.004.
   - It acts almost only on e180 C3 (+.055) and pub C3 (+.002).
3. Unguarded-overstatement correction: −.0047 [−.0093, −.0009] (omni-full, guarded minus shipped S2o-nbL, board mix),
   added as a shift.
- Total offline: posterior mix +.028, then +.023 after the guard (query SE .0055).

| basis | offline Δ | k | public Δ | predicted public |
|---|---|---|---|---|
| release harness, near-incumbent k | +.023 | .23 | +.005 [−.023, +.034] | .515 [.487, .544] |
| release harness, all-arm k | +.023 | .72 | +.017 [−.012, +.045] | .527 [.498, .555] |
| omni-full components (+.010 + .004 − .005) | +.009 | .23 | +.002 | .512 |
| omni-full components | +.009 | .72 | +.007 | .517 |

Median of the four: .516. The pooled draws over the release-harness bases give .521 [.491, .551]. The interval
.49–.55 covers both.

**By stratum** (total Δ, 90% query intervals; truth NP-database membership from the frozen eval lists; release RR,
neither best-of-spellings nor one-representative):

| pool | member | non-member |
|---|---|---|
| pub | +.004 [−.006, +.014] (905) | +.031 [+.013, +.048] (505) |
| np | +.031 [+.006, +.055] (153) | +.048 [+.016, +.080] (96) |
| e180 | — | +.047 [+.036, +.058] (952; swap +.020, slot_fill +.027) |

- Cells: pub C1 −.033 (the stage-2 swap: withholding costs library C1), pub C2 +.010, pub C3 +.027; np C1 +.031,
  np C2 +.030, np C3 +.048; e180 C2 +.030, e180 C3 +.062.
- Reading: the gain is on non-member and NP truths and on e180-like absent truths. Pub member truths, which a
  member-heavy board weights most (np_head .390), move only +.004. That is why the near-incumbent transfer is the
  more likely of the two, and why the point sits low in the interval.
- The visible rehearsal score of the commit run says nothing here: every visible molecule's own reference is its
  top analog (above), and S2o-nbL withholds it.

