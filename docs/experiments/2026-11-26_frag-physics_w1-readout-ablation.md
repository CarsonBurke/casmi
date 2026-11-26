---
date: 2026-11-26
line: frag-physics
arm: w1-readout-ablation
status: completed
result: W1 Fwd-v2 replay passed on 2,088 pairs and the 216 endpoint-cleared rescues fell from .722 pair wins to .639 under uniform peak weights and .657 with flat relative density.
topics: forward-model, eval-protocol, architecture
code: scripts/frag_physics/w1_readout.py
scratch: data/tmp/frag_physics_20261126/w1-readout
---

## 2026-11-26

Independently reproduce the archived held-fold Fwd-v2 peak
readout on pairs from the sealed equal-support roster.
Bind the archived shortlist, density cache, acquisitions,
fold schedule, drawing spellings and archived readout scores.
Fit no weights. Require a maximum .002 paired margin error
before interpreting archived inputs and report withheld pairs.
Keep full original shortlist context fixed. Compare its
prespecified counterfactuals of occupancy, abundance,
candidate-list peak context, measured weight and descriptors
while preserving the applicable parts of the original head.
Report which channels contribute to archived incumbent-only
rescues, including the native equal-count stratum. A gain
from full-slate context supports explicit peer peak
competition in a replacement. A gain without context
supports physical abundance forecasting. This is a frozen
head ablation of archived scoring behavior.

CPU staging scans the mapped Fwd-v2 W1 density cache once,
accumulating compact peak offsets and exact full-list
context. Expected .006–.05 CPU-h, minimum .004, forecast
.7–2.6 GiB anon, minimum .5, two slots, 4 GiB cap, zero VRAM.
GPU reads only the two predeclared rows and frozen readout
head per bag, with batched ablations. Expected useful GPU
work below 8 s, floor .4 GPU-s, .006–.03 CPU-h including
loads, peak device 1–2.4 GiB and host .8–2.4 GiB. Use
3 GiB VRAM, 3.5G host, two slots and at most three minutes.
Write exact coverage and the arithmetic check before
interpreting W1 ablation results.

### 2026-11-26 · Frozen-head result

CPU 26819 bound 2,088 pairs and 376,655 original peak
coordinates in 23 wall seconds at 1.39 GiB anonymous.
One rescue pair was withheld because its archive drawing
spelling differs. GPU 26822 replayed every remaining pair
to within .000097 absolute margin error (.00000954 p95,
zero sign changes). Replay took 5 wall seconds at .9 GiB
anonymous and .8 GiB device peak. The brief GPU invocation
was dominated by input and runtime initialization.

The table adds the archived weighted likelihood to each
ablated correction. Fraction of pairs won, ties half.

| W1 cohort | n | Likelihood | Full | Shared-peak correction only | Flat endpoint density | Flat relative-to-best | Flat reach | Uniform measured weights |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All bound | 2,088 | .691 | .720 | .711 | .674 | .655 | .718 | .688 |
| Incumbent rescues | 313 | .671 | .716 | .693 | .684 | .655 | .713 | .626 |
| Rescues, upstream Fwd exposure cleared | 216 | .676 | .722 | .694 | .690 | .657 | .718 | .639 |
| Same, equal native edge counts | 23 | .652 | .739 | .739 | .652 | .696 | .739 | .609 |
| Joint misses | 313 | .498 | .476 | .476 | .492 | .460 | .470 | .486 |

On the 216 upstream-cleared rescues, uniform measured
weights cost .0833 [.0282, .1389] and flat relative
density costs .0648 [.0093, .1209]. Flattening reach
alone costs .0046 [−.0141, .0272]. Flattening only the
intensity descriptor gives .736. Removing the one-sided
peak correction costs .0278 [−.0047, .0616]. On the 23
edge-count-matched cleared rescues the correction from
both-reached peaks gives the same 17 wins as the full
head, and uniform weights leave 14. Exact matching on
count is a small conditional cohort. Intervals are
paired, bootstrapped over the signed family components.

The identifiable W1 contribution is measured peak
weighting and *relative per-peak predicted density*
within the original slate. The support-reach count has
little effect by itself. Each intervention holds the
archived likelihood fixed and tests the frozen head's
use of the inputs. The 224/313 archived wins recover the physical
audit's 224/314 on the rank-sum preference rivals.
The source feature comparison of 231/314 used its
model-specific top rivals. The legacy head held out individual
queries. Its family isolation was not certified. The
rescues were selected using an incumbent that consumes
forward features. Pair wins here measure mechanism and
do not establish independently held issued MRR.

[Prepared receipt](../../data/tmp/frag_physics_20261126/w1-readout/prepared.json) ·
[Replay receipt](../../data/tmp/frag_physics_20261126/w1-readout/replay.json) ·
[Paired ablation report](../../data/tmp/frag_physics_20261126/w1-readout/summary.json)
