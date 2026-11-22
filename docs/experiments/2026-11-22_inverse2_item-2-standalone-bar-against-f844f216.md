---
date: 2026-11-22
line: inverse2
arm: item-2-standalone-bar-against-f844f216
status: planned
result: pre-registration only: item 2 beats f844f216 if np113 own delta >= +.03 with CI excluding 0, np113 qtof >= 0 and e180 517 own >= -.02 (P all three .45); f844f216 levels np113 own .259, qtof .420, e180 own .794; no read in this record
topics: inverse, eval-protocol, domain-token
parent: 2026-11-21: inverse2, fix the inverse model and build its release fit (agent inverse2; brief `docs/briefs/2026-11-21/new-lines.md` "inverse2"; code `scripts/inverse2/`; scratch `data/tmp/inverse2_20261121/`)
---
### Item 2, standalone bar against f844f216 (registered before submit; lead's request)

Reads, as item 1's harness (`scripts/inverse2/domain_summary.py`): joint_mean, catalogued keys as issued (best of
spellings), paired bootstrap 95% (np clustered by scaffold, e180 by query), one-representative bound beside each.
f844f216's levels: np113 own .259, qtof .420; e180 517 own .794, qtof .667. Read at both served columns (own, and
qtof, which serving keeps after the render read).

Item 2 beats f844f216 standalone when all hold:
1. np113 own: delta >= +.03 and its interval excludes 0.
2. np113 qtof: delta >= 0.
3. e180 517 own: delta >= -.02.
P(all three) about .45 (from the registered +.06 [+.01, +.11] and e180 -.01 [-.03, +.01]).
Side prediction (diagnostic, not a bar): the np113 qtof - own gap shrinks from f844f216's +.161 to about +.11
[+.05, +.17]. List rivals are database, mined and generated structures, not random isomers, so the population
prior the token carries earns less under the list loss than under the contrastive one. A gap that does not shrink
says the token prior survives a rival distribution close to serving's, which strengthens the case for S1's fix.

Decision:
- All pass: item 2's checkpoint goes to the integration read (lab.py, f844f216's columns replaced), and the lists
  fine-tune becomes the release recipe's last stage on the S1 winner.
- np passes, e180 below -.02: run the rival-membership shift on item 2 before calling it a shortcut leaving or
  evidence lost (NP-member rivals up and e180-train rivals down is the former); bring it to the lead.
- np fails: f844f216 stays. That is a fact about this fine-tune (0.71 epoch, list composition, selection on
  val_sf_mrr), not about lists: check which rival class still beats the truth (database, generated, mined) and
  whether val list CE moved at all.

