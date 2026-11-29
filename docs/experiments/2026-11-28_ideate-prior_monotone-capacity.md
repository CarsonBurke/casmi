---
date: 2026-11-28
line: ideate-prior
arm: monotone-capacity
status: completed
result: "W1 fourfold positive prior envelope +.04104 [.03376,.04943], signed +.05927 [.04884,.07029]. With zero hidden-absence transfer +.03141–.03391 and +.04229–.04669. Twofold positive falls to +.01565–.01697. All are truth-aware ceilings."
topics: catalogue-prior, popularity, dev-panels
---

## 2026-11-28 · Capacity of a query-dependent prior on existing features

The [full versus nopop oracle](2026-11-28_ideate-prior_matched-nopop.md) prices one adaptive blend, and the [individual prior replays](2026-11-28_ideate-prior_fixed-shelf.md) test particular weights. Could a query-dependent positive or sign-changing mixture of several existing candidate cues have much more headroom without learning a new structural prior?

Other directions for this cycle include a marginal catalogue gauge conditioned on the full formula bucket rather than the nominated shelf, a wrong-acquisition feature perturbation on W1 where more spectra exist than on NP500, and an occurrence prior that values unique formula peers within a primary report. Start with the odds envelope because it can eliminate the bounded mixture family at low CPU cost.

On the frozen native W1, H1 and NP500 candidate keys preserve all formula positions. Base odds are inverse within-formula rank. Candidate cues are capped relative raw literature, patent, synonym and CID counts, capped composite percentile, individual curated registry flags, capped sum of curated flags and percentile NP-likeness with missing neutral. NP500 uses the projected registry subset where raw popularity and NP-likeness are unavailable. Add any linear combination whose absolute weights sum to at most one, using a fourfold maximum pairwise odds multiplier. Give every query an independently selected vector. A rival remains strictly above the truth for every nonnegative combination if the log rank gap exceeds ln(4) times the maximum positive cue difference favoring the truth. In the signed-weight version use the maximum absolute cue difference. Count such inevitable higher rivals and allow all other higher candidates to pass the truth simultaneously, an optimistic capacity bound. Recompute it at a twofold odds cap. Use the best outcome among all fixed signed coordinate axes as a truth-aware attainable lower bound. Score changes at frozen formula positions and all owners, ties as before. There is no tuning on supplied labels. This oracle cannot bound a hypothetical learned nonlinear prior that induces a different ordering or imports new evidence.

**Before test.** Expect the fourfold nonnegative envelope at least .02 but below half the .147 same-formula oracle on W1. Expect the scope-adjusted twofold-positive envelope below .02, and the signed fourfold envelope larger than the nonnegative by at least .01. I give 65% each to the first two events and 60% to the last. A positive fourfold upper bound leaves the need for a serving-visible gate that separates net winners from harms. If a capacity bound drops below .02 over the .20–.27 absence sensitivity, close that set of perturbations as a plausible +.02 strategy.

Expected 10–45 scoped CPU-s, floor about 6 s for verified projections and held-row gathers. Peak anon .8–1.6 GiB, floor .4 GiB. Priority 2 with two CPUs and 2.5 GiB cap. No fits, GPU or new weight exposure.

### 2026-11-28 · Read

| Optimistic per-query mixture oracle | W1 [95%] | W1 with zero hidden-absence transfer | H1 | NP500 native |
| --- | ---: | ---: | ---: | ---: |
| Positive, twofold | +.02076 [+.01636,+.02572] | +.01565–.01697 | +.01837 | +.02421 |
| Positive, fourfold | +.04104 [+.03376,+.04943] | +.03141–.03391 | +.05580 | +.03835 |
| Signed, twofold | +.03188 [+.02482,+.04007] | +.02251–.02494 | +.03094 | +.03644 |
| Signed, fourfold | +.05927 [+.04884,+.07029] | +.04229–.04669 | +.08548 | +.05921 |
| Best single signed fourfold cue after seeing truth | +.05135 [+.04207,+.06124] | +.03613–.04007 | +.06274 | +.04849 |

The fourfold positive envelope leaves roughly 21–23% of the original +.14728 W1 class-mix budget after zero-absence transfer. Individual coordinate axes account for most of this mathematical potential. The positive axes give +.03793 before absence and +.02901–.03133 after. A usable selector must distinguish correct swaps from harmful ones using serving-visible evidence. The best frozen W1 correction remains +.01294, with H1 and capped-release reversals. Net +.02 from a fourfold signed single-cue selector requires about half the known-label optimum before any harm. All three forecasts held. Park twofold monotone additions for the +.02 target. The larger signed mixes retain unresolved headroom.

Job 29885 spent 7.18 scoped CPU-s and 1.55 GB anon. No labels used to fit weights. The envelope allows separate maximal adjustments for each rival and can overstate what a shared weight vector achieves.

[Code](../../data/tmp/ideate_prior_20261128/monotone.py) · [Bound read](../../data/tmp/ideate_prior_20261128/monotone.json)
