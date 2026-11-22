---
date: 2026-11-10
line: legacy
arm: substituent-exchange-cost-side-provisional
status: legacy
result: one-exchange reach .451 string/.464 key; with oracle 20 nearest NP seeds median 1,328 distinct products, truth among them .955; both pre-reg bars pass, build (retrieved seeds unmeasured)
topics: analogs, generation
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10020 at b2b89c7b
---
### Substituent exchange (Pre-registration B): cost side, provisional (2026-11-10)

Rule: build if one-exchange reach >= .40 and median distinct products <= 5,000. Reach .451 string / .464 key
(recorded above). Cost, 200 reached targets, 20 nearest world NPs as seeds, vocabulary count >= 5: median
1,328 distinct product SMILES of the target's formula (p90 4,899, max 15,335), truth among them .955; count
>= 20: 662 / 2,269 / .900; count >= 100: 298 / 983 / .860. Both bars pass, so the rule says build.

Limits: the seeds were chosen by Tanimoto to the truth, so this is the cost and reach of an oracle seed
picker (.454 over all 3,000 targets); reach from retrieved seeds is not measured. The count is distinct
SMILES from a scratch script (`data/tmp/mmp_20261109/near_smiles.py`), an upper bound on distinct keys; the
module's keyed cost, the all-seeds-per-core cost and the two-exchange estimate (pre-registered .70) are
queued (19483, 19517-19521). 40 unreached targets read by hand, one annotator: 16 several substituent
changes, 9 ring change, 7 new scaffold, 7 rare substituent, 1 peptide. Reach falls with size (.70 under 16
heavy atoms, .39 over 40) and with distance (.08 at nearest-NP Tanimoto .4-.5, .82 at .8-.9).

Use: the exchange products are a candidate source for the E2S judge (Revision 3), not a separate ranker.

