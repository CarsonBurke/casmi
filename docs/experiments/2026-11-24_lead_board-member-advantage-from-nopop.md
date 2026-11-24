---
date: 2026-11-24
line: lead
arm: board-member-advantage-from-nopop
status: completed
result: "the board priced the 28 popularity/catalogue features at -.016 (nopop-safe .502 vs v7-fix .518) against -.051 predicted by dev's cell deltas at dev's np member share (.61); solving the board mix for the np share that gets the member advantage gives a median near 0 (slope 1: -.14; slope .7: .01), 90% intervals wide ([-3,1.5], the member/non-member delta gap is uncertain), P(share below dev's .61) .88-.94; moderate evidence that the board's np truths behave like dev's np non-members, where provenance doesn't separate truth from rival; one pair, the run-to-run term unpriced"
topics: board-probes, popularity, catalogue-prior, dev-panels
code: inline (this record)
scratch: none
---

## 2026-11-24: what the nopop pair says about the board (lead)

**Question.** Dev says the popularity and catalogue features are worth .059 boardw. The board says .016. Which part
of dev's population does the board resemble?

**Registered before the analysis.** Nothing: this is arithmetic on reads already recorded, done after both board
scores were known. Treat it as a hypothesis generator. The test it proposes is below.

**Inputs.**
- Dev cell deltas, nopop − e-m1:mk@300 (23369, `2026-11-22_kaggle_the-e-m1-mk-300-release...`, +2q, family
  bootstrap 90%):
  - np·member −.083 and np·non −.026 [−.069, +.017];
  - pub·member −.074 and pub·non +.015 [+.001, +.029];
  - e180/C2 −.027 and e180/C3 +.007.
- Board: nopop-safe .502 − v7-fix .518 = −.016. The two runs also differ in their overlay (safe against safe-fix).
- Board mix: np .75, e180 .14, pub .11. Dev-to-board slope: 1 or .7 (model.md §0.2).

**Method.** Hold the e180 and pub cells at their dev composition, and solve for m, the share of the board's np
truths that get the member delta:

    .75·(m·d_member + (1−m)·d_non) + rest = board / slope

Monte Carlo over the dev cell intervals. For np·member, whose interval isn't printed, I assumed ±.04. Board noise
sd is .005 or .010.

**Result.**

| slope | board sd | m median | 90% | P(m < .61, dev's share) |
|---|---|---|---|---|
| 1.0 | .005 | −.14 | [−3.2, 1.5] | .94 |
| 1.0 | .010 | −.14 | [−3.2, 1.5] | .93 |
| 0.7 | .005 | .01 | [−2.5, 1.3] | .92 |
| 0.7 | .010 | .01 | [−2.7, 1.4] | .88 |

- At dev's composition, the cells predict a board delta of −.051. The board gave −.016, about a third of that.
- The interval for m is wide because the gap between the member and non-member deltas (−.057) has its own
  uncertainty. The point estimate and the probability are the useful parts, not the interval.

**Reading.**
- This is moderate evidence (one pair) that the board's np truths get little of the advantage provenance gives
  dev's np members. Two mechanisms fit it, and this pair can't tell them apart:
  1. the hidden np truths are mostly not catalogue members;
  2. they are members, but so are their rivals, so membership doesn't separate them.
- Either way, on the board, provenance does not do the work it does on dev. This agrees with two other reads:
  - v7's dev boardw .767 maps to about .59 on the board (board ≈ .77 × dev), and the board gave .518. That is a
    shortfall of about .07 beyond the usual shrinkage, which is where an overweighted provenance would show. (An
    earlier draft compared noprov's dev .502 with the board's .518 directly. That comparison mixes scales and is
    withdrawn.)
  - the spectral readers' standalone RR is weak (inverse .06-.15, forward .29-.38, analogs .24-.6; dev np, lead
    headroom analysis), against .69 fused.
- So dev's np panel, 61% members, overweights the cells where provenance wins.

**Consequences.**
- Gates that decide what ships also read np·non and the noprov fit, not boardw alone. IsoFormer's gate already
  requires the noprov lift.
- Proposed proxy: **boardw-non**. It is boardw with np reweighted to np·non, and the pub cells to pub·non.
- Test of this record, registered now: the next pair of board submissions that differ in stage 2 or the scorer gets
  both boardw and boardw-non dev reads before submission. Prediction: boardw-non is the closer of the two to the
  board delta, with p = .65.
