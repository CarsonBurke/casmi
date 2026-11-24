---
date: 2026-11-20
line: legacy
arm: masking-auxiliary-taxonomy-in-the-simulated-c3-deletion
status: legacy
result: with taxonomy masked in the simulated C3 deletion the GeMS species swap makes 6 swaps (2 won, 2 lost), uniform dRR 0, native judge +.000011 [-.000881,+.000887]; supersedes unmasked +.002832
topics: c3-absent-truth, shortcut-leakage, decision-layer-2q
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18374 at b2b89c7b
---
### Masking auxiliary taxonomy in the simulated C3 deletion (2026-11-20, CPU)

The six initially promoted C3 truths were guided W1 edits without literal catalogue flags. Exact species labels were still retrievable from the unmasked catalogue-derived taxonomy. Requiring literal-catalogue support, deleting the target identity and all its aliases in each C3 query, applying both masks, and deleting those keys globally yielded identical assignments, including all 999 shams. On 2,750 queries the masked policy made six swaps (2W, 2L, two unchanged), giving uniform ΔRR 0 and native-judge ΔRR +.000011 [−.000881,+.000887]. This supersedes the preceding unmasked +.002832 as a deployment estimate on these simulated absences. The CPU replay used 2.22 core-s and no GPU. [Post-hoc mask definitions, hashes and all paired readouts](data/tmp/toys_20261119/astra/challenge_gems/mask_receipt.json) · [All arms and populations](data/tmp/toys_20261119/astra/challenge_gems/mask_outcomes.tsv)

