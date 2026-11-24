---
date: 2026-10-23
line: legacy
arm: october23-p1-a3-passes-every-gate-against-c-c-and-a2-not
status: legacy
result: A3 (mined8x+env) vs C: headline +.0243 [+.0112,+.0380], judge +.0134 P(>0) .991, e180 +.0002 but a favourable draw (about 50-55% to fail vs C'); exploratory, P1 formally incomplete
topics: training-recipe, dev-panels, eval-protocol
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 5915 at b2b89c7b
---
### October23: P1 A3 (mined8x + env) passes every gate against C; C' and A2 not built; e180 against C' predicted about 50–55 % to fail (exploratory)

Status: A3 against C is complete and decision-exact. A3 against C' (required by R3) is unmeasured, and A2 was never fit;
this is not the confirmatory P1 result. Packet `data/tmp/w2_p1_20261022/`; receipts, scripts and the decision record in
`amend/` (`AMENDMENT.md`).

- Chain (attempt 2, prep mlq 14621 re-attached): inverse 14682 (3.2 GPU-min; parity gate passed, mined8x
  deviations at v3_frag's own re-score level), stage 1 14683, forward 14685 (227,889 missing rows), merge 14686,
  readout 14687. GPU total ≈ 10 min of the 55-min cap; no fallback. R3: the refit readout is not identical
  (median |d| 4.8e-6, max 1.3e-3), so C' is required. Stage 2 14688 built A3's bag8 (63 min wall, 6 h 53 min CPU
  on a host at load ~118; R1's bag of the same shape took 3 h 44 min CPU yesterday). The user cancelled it after A3
  and before A2 and C', to free the queue. Afterwards one bounded job, 14691 (620 s), built C' fit 0 (`fits/Cp`).
- A3 vs C, gate.py's measures with protocol thresholds (both subsets pass): headline +0.0243 [+0.0112, +0.0380];
  pub lower −0.0025 (≥ −0.010); e180 point +0.0002 (≥ −0.005); C1 +0.0009; top-5 share 0.32; without the best
  query +0.0185. Posterior judge (judge.sh recipe; A3's figures do not depend on the other arms predicted):
  +0.0134 [+0.003, +0.027], P(>0) 0.991 (≥ +0.005, ≥ 0.8). Single fits 0.5639 ± 0.0028; bag 0.5649 against C's 0.5406.
- Controls: W1's env bag vs C (env alone): headline +0.0072, judge +0.0005, P 0.565 (fails). A3 vs that env bag
  (mined8x given env): headline +0.0171 [+0.0045, +0.0306], mostly pub C2, and e180 −0.0054. The env prior's
  offline gain largely does not survive the judge; mined8x's does.
- The readout refit acts mostly as noise. C' fit 0 changes every OOF score relative to C fit 0 (median |d| 0.029,
  against 0.036–0.038 between C's own fits) and 240 queries' RR. Its shifts (headline −0.0014, e180 +0.0036) are
  inside C's fit-to-fit spread. Per candidate, its residual correlates 0.41 with C fit 0's, so it is about 60 %
  a fresh draw (reviewer, fit 0 only). Swapping it into C's bag leaves A3 passing (e180 −0.00007).
- e180 decides the outcome, and A3's pass against C there is a favourable draw:
  - C's bag is the low outlier on e180: 0.5495, below every one of its 8 single fits (0.5498–0.5647), both
    half-bags and W1's env bags. A3's bag (0.5498) sits at its fits' mean (0.5480).
  - e180 (1,000 queries, Kish n_eff 176) moves about 0.008 when one heavily weighted query flips between rank 1
    and rank 2, more than the 0.0052 margin.
  - A3's e180 gains over C's bag are near-ties that C's bag happened to lose: 1558 (truth 13.3248 vs 13.3300; C's
    single fits split 4/8), 1142, 2645 and 70.
  - A3's losses are systematic: 318 in all 8 fits, 1877 in 6. In both, mined8x's inverse model reverses the truth
    and a close positional isomer. On 318, mined8x's stage 1 already drops the truth to fourth, and on 1877 the
    loss arises in stage 2. W1's env bag keeps both at rank 1, so the losses are attributed to mined8x, not env.
    That is inferred from one control; a mined8x × env interaction is not ruled out.
- Re-drawing C's bag by a wild bootstrap over its fit residuals (all 256 sign patterns, exact RR), A3 fails e180
  against the fresh bag in 54 % (plug-in variance) to 59 % (flat prior, which overstates the spread for a C' that
  is partly shared) of draws. The best estimate is about 50–55 %, good to roughly ±0.05. Every other check passes
  in all draws.
- Expected A3 − C e180, a prediction and not the gate:
  - Matched single fits: −0.0109 ± 0.0037 (se).
  - Both arms re-drawn: −0.0069. That includes about −0.0016 of noise inflation on A3, so about −0.005 to −0.006.
- An earlier estimate of 15 % (4/4 splits, normal) had about the right spread but was mis-centred. It forced the
  mean to zero, ignoring that C's realised bag sits on the losing side of those near-ties.
- Discovery screens on cached bags (read-only, exploratory, post hoc):
  - Late rank fusion of C's and A3's bags (`amend/fusion.py`; the pure endpoints reproduce C and A3 exactly):
    every mixture is worse than A3, and none recovers e180. At 50/50 vs A3: headline −0.011 [−0.020, −0.002],
    e180 −0.0025. W1's v3_frag bag adds nothing complementary at this level.
  - Whichever arm loses a query, the rival above its truth (`amend/loss_isomers.py`, Morgan-2 Tanimoto to the
    truth) is more similar when A3 is the loser. In e180, median 0.65 with 28 % of rivals ≥ 0.7, against 0.55 and
    14 % when C loses (n 74 / 59). In np, 0.65 and 40 % against 0.51 and 12 % (n 30 / 43). In pub the two are
    equal (0.57 / 0.57). mined8x gains against dissimilar rivals and gives some back on near-isomers.
    Largely selection, not a near-isomer defect: see the next section, which conditions on the pair instead.
    This is directional, with modest counts and no interval.
- Decision (a value-of-information judgement, not a protocol outcome): no further queue work on P1 now.
  - The 7 remaining C' fits (≈ 70 queue-min) would decide the formal gate by a near coin flip, about 45 % pass,
    mostly on C's near-ties rather than on anything about A3.
  - A2 is gated only after an A3 failure, which has not happened formally. Its e180 losses are expected to match
    A3's.
  - P1 stays formally incomplete. A3 is not failed; it is unaccepted, so W1 remains the operative reference. The
    protocol and thresholds are unchanged.
  - If formal completion is wanted later, C' fits 1–7 remain buildable at one bounded job each
    (`amend/cp_chunk.sh K`). Stopping for futility after 4–5 fits would bound the cost.
  Reading, and the next design choice: mined8x (+ env) is the working stage-1 direction. Its gain is
  directionally robust: headline +0.024 in every re-draw, judge P 0.991. Its known weakness is near-isomer
  discrimination, mostly in e180 and np. That is not final validation.
  - Rejected for now: C' bag8 and A2 (little information per queue-minute), fusion with W1's bag (no
    complementarity), and invariant-feature caching.
  - Next: P2 (isomer discrimination) targeted at mined8x's near-isomer losses. A small paired comparison on
    those queries comes before any full bag.
- Efficiency, measured on cached outputs:
  - Per-query RR from the shortlist plus true rows (1.37 M of 41.5 M rows, with the table's lift) equals gate.rr
    on the stored bags bit for bit, about 20× faster.
  - `casmi.rank.shortlist_view` (main `c955e19`, used by s2_sensitivity's per-fit headlines; evaluation only) gives C's fit-0 and bag headlines unchanged (to 1e-16) in 0.1 s instead of 8–10 s. That
    saves about 2.5 min per 8-fit bag, roughly 3 % of its wall time. The frozen packet is unchanged.
  - Invariant-feature caching is ruled out. 129 of 141 features are bit-identical under jitter, but features are
    about 4–11 % of a fit.
  - LightGBM training and host contention dominate. The CPU-time doubling relative to R1 is not explained
    (spin-waiting or SMT contention are hypotheses).

