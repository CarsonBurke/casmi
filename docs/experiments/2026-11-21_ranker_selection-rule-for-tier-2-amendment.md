---
date: 2026-11-21
line: ranker
arm: selection-rule-for-tier-2-amendment
status: legacy
result: unknown
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 28708 at b2b89c7b
---
### 2026-11-21 · ranker: selection rule for tier 2 · amendment (committed before any tier-2 read)

This replaces "board14w decides, e180 C2 guards" (phase-A amendment). Board14w puts .14 of its weight on e180, so
selecting on it selects on e180. On the lead's rule:
- **Selection.** The arm and its rounds are chosen on **boardw**: np/pub family-fold OOF, + 2q, obscurity-weighted.
- **Confirmation.** Only the winner and the incumbent (`inc`@600) are then read on e180 C2 and board14w. e180 does
  not pick.
- **Selection count.** Phase A and λ 100 looked at e180 for 5 arms × up to 13 rungs. Those reads informed the
  frontier diagnosis, not a pick. Tier 2 adds 12 arms × up to 11 rungs (m1-l2_10 is not rerun, see above). The pick is
  the maximum over about 190 (arm, rounds) cells on boardw, and it is reported with that count beside its interval.
- **Hyperparameters at the new scale.** At mean-1 weights, inherited values tuned at weight-sum 1 carry no
  information. The `l15`/`l63`/`m200` arms re-read leaves and min_data; λ 1 vs 100 is already read (flat).

