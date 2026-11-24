---
date: 2026-11-20
line: legacy
arm: frozen-c2-training-arms-for-the-measured-hard-negative
status: legacy
result: pre-registration only: matched C2 hard-negative arms (5,184 base rows each, two augmented arms +602 rivals) built on 576 embargoed bags, 6,372 pairs scored in 11.83 GPU-s; read in c2-rank judge fit
topics: training-recipe, neural-ranker
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18354 at b2b89c7b
---
### Frozen C2 training arms for the measured hard-negative control (2026-11-20)

The signed C2 training embargo retains 576 of the scalar cycle's 806 fit bags. Each native C2 arm uses the same 5,184 base rows. The two augmented arms each add 602 rivals, with equal per-bag counts and 16 shared additions. The original 861 per arm and 27 shared additions reproduce before the embargo. All 6,372 union pairs have registered graphs and finite native conditional and prior scores on all 278,626 target tokens. The joint reader reused 1,274 physical pairs across training studies and took 11.83 GPU-seconds in total. The final matched arms are ready for the separate c2-rank Judge fit and native per-cell RR comparison. [Selections, measured costs and consumer binding](data/tmp/hardneg_20261120/judge/curriculum/RESULT.md)

