---
date: 2026-11-19
line: legacy
arm: d8-t-d-on-the-frozen-f-readable-subset
status: legacy
result: T-D on 110 of the 322 F-readable misses: F-prefix 4 raw keys -> 3 credited vs fresh A 4 -> 1; mean RR@25 .00622 vs .00909; fixed F prefixes stay below their gate
topics: generation, forward-model
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 16767 at b2b89c7b
---
### D8 · T-D on the frozen F-readable subset (2026-11-19)

D4 defines 322/564 F-readable archive misses by forced-truth F RR@25 against
the old writer contestants. T-D's independently frozen 200-query sample contains
110 of the 322, including 45 NP-like. Both F-prefix and fresh A recover four raw
keys in this overlap. After the common 32-new-key cap and F ranking with the
catalogue and original writes, three F-prefix and one fresh-A truth earn top-25
credit. The F wins occur on other chemistry, and the fresh A win is NP-like.
Mean RR@25 in the overlap is .00622 for F-prefix and .00909 for fresh A. Outside
the overlap neither arm obtains credit. The raw and credited counts on all 200
are 4→3 versus 4→1, with mean RR .00342 versus .00500. These are observations on
110 of the 322. Fixed F prefixes remain below their advancement gate.
The join used 1.25 CPU-s, .154 GiB peak process RSS and zero GPU.
[Prediction](data/tmp/td_20261119/PREDICTIONS.md) ·
[Outcome](data/tmp/td_20261119/readable.json) · [Reader](scripts/denovo/td_readable.py).

