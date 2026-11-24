---
date: 2026-11-20
line: legacy
arm: t-b-outer-reader-exposure-and-matched-spectrum-controls-cpu
status: legacy
result: T-B outer: swapping in a measured isomer's spectrum drops frag RR@25 .346 -> .118 on 620 targets; direct credit vs isomer .791 [.762,.815], .671 [.608,.738] at Tanimoto >=.7; fitted rival beats unseen +4.44 pp [1.84,7.02]; promotion rule -.00280 RR
topics: library-matching, shortcut-leakage, eval-protocol
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 20832 at b2b89c7b
---
### 2026-11-20 · T-B outer reader, exposure and matched-spectrum controls · CPU audit

Across 620 outer D targets with a measured isomer in the same fold and identical complete candidate roster, replacing the assigned spectrum with the isomer's reduced frozen frag RR@25 from .346 to .118. Direct credit against that isomer was .791 [.762,.815] over 677 pairs (127 formulas), .671 [.608,.738] on 70 Tanimoto ≥.7 pairs, and .764 [.700,.823] on 55 pairs with identical reported library, instrument, collision energy and scan count. The S widening tier gained .041 [.008,.073] over the untrained coverage rule on 253 molecules; correct-vs-exchanged spectra changed whole-bucket RR by only .002 [−.025,.028] on 67 S molecules with donors. P gave −.011 [−.034,.012] versus coverage. These are known-formula, held-out reader tests. [Exchange results, code and predictions](data/tmp/toys_20261119/astra/challenge_blockers/tb_outer/RESULT.md)

The NP whole-bucket comparison retained .455 frag/.644 c2 on identically scored rosters. Of 34 NP and public pairs, three used identical physical scan sets and 12 had disjoint sets. On 65 public molecules with shared W1 shortlist identities, frag/c2 gave .446/.475, versus .370/.490 for the original nine public molecules on that shortlist. A fixed reciprocal-rank blend changed c2 RR by −.059 [−.154,+.049] NP and +.041 [−.014,+.101] public. [Inputs and endpoints](data/tmp/toys_20261119/astra/challenge_blockers/tb_outer/roster/RESULT.md)

In 654 views with fitted and unseen measured D rivals, the fitted rival won .541 [.516,.568] of within-view comparisons, and beat the true query identity 4.44 percentage points more often [1.84,7.02]. Nested fold-1 training produced direct pair-credit changes +.043/+.081/+.042 as one rival became fitted. Only the middle interval excluded zero. Rival median counts 266/11/2 drove part of the raw far/mid/near RR ordering; against one uniform rival per occupied band, frag won .969/.823/.718. Expected-tie top-1 was .237 on the 1,251 outer reads. [Exposure comparisons](data/tmp/toys_20261119/astra/challenge_blockers/tb_outer/membership/RESULT.md) · [Candidate count, ties and token cap](data/tmp/toys_20261119/astra/challenge_blockers/tb_outer/support/RESULT.md)

Requiring known instrument and complete matching eV or NCE metadata kept 30 D pairs across 19 formulas. Assigned-spectrum preference was .767 [.682,.833], with only five near-isomer pairs. Separately, the frozen rule promoting a unique runner-up when it explains ≥5 percentage points more visible token weight made 85 swaps, with ten corrected heads and 17 displaced ones. Whole-panel RR changed −.00280 [−.00708,+.00117]. [Metadata sensitivity](data/tmp/toys_20261119/astra/challenge_blockers/tb_outer/acq.json) · [Promotion rule and outcomes](data/tmp/toys_20261119/astra/challenge_blockers/tb_outer/support/rerank.json)

