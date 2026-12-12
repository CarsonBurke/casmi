---
date: 2026-12-11
line: v34
arm: rank-limits
status: completed
result: "On 190 strict cross-source duels even perfect flips earn .009546 weighted RR. The full reader permits at most .003235 with common monotone calibration and .002605 with one strength."
topics: eval-protocol, neural-ranker, shortlist
---

## 2026-12-11 · How much can calibrated signed evidence earn?

The [old local reader](2026-12-11_discovery_ion-residual.md) offered only .000053 extra weighted RR25 even at the best linear strength on labelled same-channel pairs. [Full V34](2026-12-11_v33_response-transfer.md) now recovers 18/22 opposing-source lost incumbents but spoils 38/130 wins. How much could remain after accounting for confidence? Compute exact empirical bounds on the fixed agenda for the signed neural arms, local reader and raw controls with the common physical exclusion. No tuning or deployment. The simple upper bounds consume the answers, and the agenda already depends on a historical development fit.

Hold every score, pair, owner and slot fixed. For each disjoint challenge compare the Direct advantage and the independent physical vote. First, total credit from flipping only wrong incumbents with labels. Second, repeat restricting to cases where the signed score favors the challenger. Third, require evidence monotonically increasing with the Direct margin, calibrated separately for incumbent source or shared. Finally, allow only one nonnegative coefficient for the signed evidence. Include zero. Measure ordinary, stricter unseen-formula and looser skeleton eligibility, no pooling. Report a within-source and confidence-band permutation stress for primary full and raw Forward. Check aggregate automatic swaps against 36769, compare formulas and vote disagreements. Predict full recovers >.001 by monotone hindsight on cross-source but <.01 even if a perfectly informed chooser took every favorable flip. If so this specific intervention cannot drive .121. A new agenda would have to reach different candidates or change the full ranking.

CPUjob 3G 2 CPUs 55s. Floor one projected query- and vote-level pass (no graphs), 1 CPU-s .25 GiB for imports, expect 3–12 CPU-s (.004 CPU-h) and .6 GiB RSS including grouped scoring, two primary 1024-draw checks. CPU fixtures similar except no data. Zero GPU. Output data/tmp/v34_rank_limits_20261211/report.json. Prior pilots and failed displays do not constitute adaptive approval.

### 2026-12-11 · Measured rank budget

36789 [fixed-agenda bounds](../../data/tmp/v34_rank_limits_20261211/report.json) used 1.308 CPU-s, .725 GiB RSS and .45 GiB anonymous. The strict 190 cross-source challenges touch 185 owners including 63 masked. Label-aware maximum +.009546. Requiring the full reader to favor a challenger leaves .007276, common monotonicity .003235, source-specific monotonicity .003305, one global coefficient .002605. The last chooses seven rescues without damage in hindsight. None of 1,024 grouped shuffles matched it. For 461 strict within-source duels the corresponding perfect ceiling is .005478 and the linear ceiling .000728. Do not sum the two overlapping interventions.

36803 replicated gains and 36817 independently reproduced the 81 monotone bounds via minimum cuts. 36833 found divergent masked and member effects of an unconditional override (+.00563 and −.03130). 37007 tested the invalid-owner and nonboolean-source checks. These ceilings refer to the historical domain placeholder and label-informed choice on this fixed agenda. The [domain-corrected loss](2026-12-11_v34_domain-transfer.md) confirms the poor sign of direct replacement. Even finding the best permissible mapping would leave most of the [same-formula debit](2026-12-11_board_loss-atlas.md) untouched.
