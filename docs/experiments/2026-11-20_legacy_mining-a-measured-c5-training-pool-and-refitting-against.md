---
date: 2026-11-20
line: legacy
arm: mining-a-measured-c5-training-pool-and-refitting-against
status: legacy
result: hard-negative mining vs equal-count random on 208 control bags: RR@25 .76766 base, .76255 mined, .76787 random; mined minus random -.00532 [-.01652,+.00594], null
topics: neural-ranker, training-recipe
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18338 at b2b89c7b
---
### Mining a measured c5 training pool and refitting against equal-count random additions (2026-11-20, complete)

The initial fit used 7,254 rows on 806 TRAIN bags. Among 143,843 scored identities, 1,027 rivals tied or beat their truth on 269 bags. The first eight per bag yielded 861 hard examples, all new to the fitted subset and already recorded in round zero. Two previously unretained keys beat truth and missed the cap. On 208 control bags spanning 195 disjoint TRAIN formulas, RR@25 was .76766 before augmentation, .76255 after mining and .76787 for equal-count random addition. Mined minus random was −.00532 [−.01652,+.00594], 3 wins, 10 losses, 195 ties. Held list loss was 1.9318 for mined and 1.1808 for random. These four c5-score features do not establish the effect of training a richer judge on the same errors. Preserve the base, mined and random arms when evaluating the native head. [Fit, provenance, control and resources](data/tmp/hardneg_20261120/judge/measured/RESULT.md)

