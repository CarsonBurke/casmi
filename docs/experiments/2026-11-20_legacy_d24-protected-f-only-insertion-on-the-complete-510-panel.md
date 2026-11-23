---
date: 2026-11-20
line: legacy
arm: d24-protected-f-only-insertion-on-the-complete-510-panel
status: legacy
result: pre-registration only: F0-only insertion at rank two of first 16 new edit keys, gate +.002 native net RR vs .510; bounds +.006144 best subset, -.025226 if wrong everywhere; read in d25-protected-editing-completed
topics: editsearch-guided, decision-layer-2q
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18400 at b2b89c7b
---
### 2026-11-20 · D24 protected F-only insertion on the complete .510 panel · registered

Single frozen rule on the blind 2,750-query deployment panel. Among the first 16 genuinely new edit identities within the editor's registered generation budget, require complete physical F0 scores for all eligible edits and all existing top-25 representatives. Insert one strictly superior edit at rank two, retain every old identity in its relative order, and otherwise abstain. The primary gate is at least +.002 native net RR@25 versus .510 with lower confidence bound above zero. The existing 138-miss curve contains 24 correct identities among the unconstrained first 16, whose +.012288 judge weight gives at most +.006144 at rank two from this subset. Only the full-panel replay measures damage and gain elsewhere. [Placement contract](data/tmp/toys_20261119/astra/challenge_f0_placement/policy/CONTRACT.md) · [Existing generation curve](data/tmp/denovo_edit_miss_20261120/curve.tsv)

A complete-list feasibility read found 13 further absent C2 truths with .004917 total judge mass and zero absent C1 truths. Even their perfect recovery and perfect placement of all 24 first-16 C3 hits would yield +.008602 gross under this rank-two rule. A wrong insertion on every list costs .025226, with 65.4% of the debit coming from pushing old rank-two truths to rank three. These bounds precede the edit score and prospective draw-cap reads. [Inputs, ranks, weights and arithmetic](data/tmp/toys_20261119/astra/challenge_f0_placement/policy/d24_displacement.json)

