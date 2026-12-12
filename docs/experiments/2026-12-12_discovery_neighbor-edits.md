---
date: 2026-12-12
line: discovery
arm: neighbor-edits
status: completed
result: "41835 repeated K2 edit .25 held −.00074 SE .00069, prospective +.00122 [.00017,.00261], W1 +.00010. On 93 W1 retained slates sharing a teacher error direct .2783 vs .3545 vote."
topics: analogs, library-matching, inverse, eval-protocol
code: scripts/discovery/neighbor_adaptation_edits.py, scripts/discovery/neighbor_adaptation_edit_grade.py
scratch: data/tmp/discovery_neighbor_adaptation_20261212/
---

## 2026-12-12 · Correct only a repeated choice

Records searches neighbor-adaptation, matched edit, edit transfer, mask-offset found [41818](2026-12-12_discovery_neighbor-adaptation.md) raw OOF gradients underperform pure analog support, [41254](2026-12-12_discovery_inverse-edit-v13.md) observed donor-child pairs and [41730](2026-12-12_discovery_mask-offset.md) family-crossed mixed competition prices. New [attempt](../ideas/neighbor-adaptation.md). Condition transfer on sharing both gained and lost chemical groups. Use the stronger [41812/13 physical teacher](2026-12-12_discovery_residual-teacher.md) signed by atom_apprentice.PINS.

Reuse 41804 spectrum-only neighbor lists. Eligible donors remain strictly in the original 61,952. Require one unique intact, unmodified, non-held 41705 row whose true listed position is the same as in 39785, never a withdrawal, generated truth or replicated intervention. Use the highest K2-priced incorrect isomer among the other exposed 14 or up to 8 generated slots. Retrieve the K2, frozen conditional prior and K2 with weak matches suppressed at these exact two choices. The teacher training includes mixed synthetic interventions on separate families. All teacher predictions exclude the receiving family half and validation labels from network training, but earlier menu and upstream features share supervision between halves and the prior can share earlier model sources. This remains a development diagnostic, not independent evaluation. No other roles. Use 41804 signed receiver axes, preserve identical-contact suppression.

For each ordered receiver candidate comparison, form the difference sets of the 41816 rooted graph tokens, retaining newly present and newly absent environments. For each donor, compare its truth-minus-rival set to the receiver's gains, and its rival-minus-truth to the receiver's losses. Take geometric mean Jaccard overlap across the two sides and subtract the orientation-reversed value. If any side is empty it contributes zero. Weight by the matched donor's 41816 kernel weight and binary K2 posterior on the wrong option. Scale by 8/sqrt(1+sum squared weights) as before. Project to per-slot credits by averaging against the frozen recipient softmax, giving zero prior expected credit. Primary .25 anchored intervention. Include matched raw truth vote, prior-only and weak-censored teacher probabilities on identical pairs, no attenuation, equal recipient weights, pure donor margin K(c,t)−K(c,r) without reciprocal constraints, errors-only, correct-only, generated rival only, gain-only and reverse. Compare with the same 496 historical questions and source splits. Unweighted direct mean RR under exact random tie credit. Predict sparse support, <20% W1 candidates seeing any bidirectional correspondence exceeding .3, primary +.001–.006 held and ±.002 W1. Direct vote likely better than hard-error transfer. Ask how often a common edit is actually observed on confident K2 mistakes.

3 CPUs 6 GiB 97s .009 CPU-h 3.5 mapped RSS/1.7 anonymous vs 41816 15.26 CPU-s 3.02 RSS/1.17 plus 41705 authenticated intervention source, 110k unique drawings and at most 13M donor-pair tests. Grade 3 CPUs 6 GiB 82s .006 CPU-h 2.65 RSS/1.2 anonymous vs 41818 15.9s 2.42 RSS/.87. Fixtures one CPU 3G 39s .003 CPU-h/.75 anonymous vs 41814 9s/.61. No GPU or release. Keep signed contrast tape and aggregate metrics only.

### 2026-12-12 · Repeated mistakes are scarce on the relevant choices

41830 three fixtures incl reversal, non-overlap and permutation passed 9s/.69 anonymous. [41832](../../data/tmp/discovery_neighbor_adaptation_20261212/edits.json) 0e24bbcd, 12.11 process CPU-s, 3.00 GiB RSS/1.21 anonymous. 54,319 of 61,952 intact teacher targets retained, 54,235 with a same-formula wrong offer, 16,020 where K2 teacher preferred that offer. 22,498 strongest rivals generated, 1,741 where generated preferred. No unlisted or withdrawn positives used for transfer. Upper coverage counts any pair among 105 per slate with at least .3 geometric mean overlap in either direction after filtering. It need not involve the truth or strongest competitor.

[41835](../../data/tmp/discovery_neighbor_adaptation_20261212/edit_grade.json) d4746104, 14.69 CPU-s, 2.57 GiB RSS/1.06 anonymous. Primary Δ pointwise paired family intervals, FIT-held normal approximation from SE .00069. Direct retained, random tie ordering. Common errors require any qualifying overlap on a neighbor where K2 preferred its wrong option. Vote on identical donor availability. The edit scores average over opponent anchor probabilities, so the direct edit column retains this conditioning.

| Role | Any overlap / all | On teacher error | Primary Δ [95%] | Direct edit | Direct vote | Vote Δ |
|---|---:|---:|---:|---:|---:|---:|
| FIT-held | 1267/4008 | 787 | −.00074 [−.00209,.00061] | .33446 | .63042 | +.01961 |
| History | 148/845 | 83 | +.00089 [.00000,.00258] | .23421 | .32828 | +.00183 |
| W1 | 197/845 | 97 | +.00010 [.00000,.00025] | .23826 | .30106 | −.00053 |
| Prospective | 312/1438 | 178 | +.00122 [.00017,.00261] | .26988 | .45816 | +.00328 |
| H1 | 3/154 | 0 | .00000 [.00000,.00000] | .22874 | .23074 | +.00001 |
| NP500 | 31/500 | 11 | .00000 [.00000,.00000] | .23215 | .20790 | −.00100 |

All simultaneous primary intervals include zero. On 93 W1 retained questions with a comparable error, edit .2783 vs vote .3545, prospective 166 .3288 vs .5141. W1 primary nearly unchanged by prior-only or censored teacher. Uniform opponent direct .24782 W1/.30680 prospective, unattenuated .25496/.30071 and using gained tokens alone .26768/.37014. Against generated rivals among 496 common historical successes edit .34079, vote .43009, chance .31474. Most informative contacts with donor mistakes need not correspond to the actual target or the most important alternative. Existing spectrum-only vote provides a stronger basis for calibrating this candidate information. No promotion.
