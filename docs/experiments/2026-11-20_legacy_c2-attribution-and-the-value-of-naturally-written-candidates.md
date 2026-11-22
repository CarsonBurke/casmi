---
date: 2026-11-20
line: legacy
arm: c2-attribution-and-the-value-of-naturally-written-candidates
status: completed
result: W1 plus twice c2 raised issued C2 RR@25 +.0247 (1,428 q) but only .0003 [-.0204,+.0214] under judge weights; release insertion +1 bias recovered 15/43 misses yet offline judge -.02246 [-.0396,-.0080]
topics: shortcut-leakage, eval-protocol, generation
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11880 at b2b89c7b
---
### C2 attribution and the value of naturally written candidates (2026-11-20, completed CPU reads)

W1 + twice c2 improved issued C2 RR@25 by .0247 on 1,428 queries (199 up, 103 down), .0003 [−.0204, +.0214] under the C2 judge weights. Explicit mixtures of 2,749 historical response vectors at fixed .16/.45/.39 class weights reproduce all 23 displayed leaderboard scores, including .484 and .498, with the whole +.014 attributable to either C2 or C3. Independent source/formula-held-out rescoring added .0092 raw C2 before issuance while degrading the historical shadow judge .0197. Protecting reference-supported slots reversed the raw C2 gain. The candidate-side weak-reference veto matched no improvement over its placebo, and the first two issued W1 keys assigned the same carbon count to all 4,251 common NP base-peak observations. Additional hidden C2 headroom is unmeasured. [Issued and controlled comparison](data/tmp/toys_20261119/astra/challenge_c2_witness/RESULT.md) · [Attribution witnesses](data/tmp/toys_20261119/astra/challenge_c2_attribution/RESULT.md) · [Transferred rescoring](data/tmp/toys_20261119/astra/challenge_c2_transfer/RESULT.md) · [Isotopes](data/tmp/toys_20261119/astra/challenge_isotopes/RESULT.md)

On 688 known-formula series-held-out queries, retaining 256 versus 64 of the same writer's proposals gave 18 additional correct structures. Under F the earlier successes lost more RR than the additions gained, net −.0017. Under F + .1 conditional q the net was +.0080 [.0019, .0153]. Combining the first 128 proposals of each of two trained variants reached 143 truths, versus 124 each using up to 256, but cost twice the decoder draws. Alternating at 25 scored .0366 vs A′ alone .0399. On a separate serving panel, at least 43 W1-pool-absent C3 queries had a verified true proposal at rank ≤64 and zero release insertion RR. The only NP-examples opportunity was a hit at rank 2. The observed outcomes leave the gain of a new writer and verifier on mixed private lists open. [Retained budget and insertion receipt](data/tmp/toys_20261119/astra/challenge_write_budget/RESULT.md) · [Paired writers](data/tmp/toys_20261119/astra/challenge_writer_pair/RESULT.md) · [Deadline design](data/tmp/toys_20261119/astra/RETHINK.md)

The release admitted all 43 verified previously uncredited answers. Of these, 29 already ranked past 25 against the incumbent and 14 were displaced by competing inserts. Removing the count cap changed zero outcomes. Raising insertion bias by one recovered 15 of 43, but the complete offline judge lost .02246 [−.03961, −.00798]. [Release gate and rank replay](data/tmp/toys_20261119/astra/challenge_insert_misses/RESULT.md)

