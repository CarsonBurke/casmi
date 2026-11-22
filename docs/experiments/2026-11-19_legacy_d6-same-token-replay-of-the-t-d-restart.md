---
date: 2026-11-19
line: legacy
arm: d6-same-token-replay-of-the-t-d-restart
status: legacy
result: D1 nine-path budgets do not describe complete identities: Astra finds 124 correct keys vs 74.4 expected; sampler puts 1.123 nonmodal-path mass within drawings; GPU teacher read (job 21839) pending here
topics: generation
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 16681 at b2b89c7b
---
### D6 · Same-token replay of the T-D restart (2026-11-19)

Astra's independent archive check finds 124 correct keys against 74.4 expected from
D1's nine cached paths. The ≤.01 estimated-P512 cell has 11 hits against .262
expected. Sampled-path log mass is more than one nat higher than the cached subset
on 21 hits. This undermines the interpretation of D1's draw budgets as describing
complete identities. The historical archive discarded raw paths, leaving alternative
traversals and implementation differences unresolved.
[Astra archive check](data/tmp/toys_20261119/astra/challenge_decoder_mass/RESULT.md)

D6 reuses all 102,400 unrestricted T-D restart draws on the 200 old misses, without
new generation. The union includes 90,692 distinct sampled paths and 92,491 paths
when merged with D1. The 221 finite unfinished draws are included in replay parity
and excluded from finished molecule mass. No incremental score varies across repeated
paths. The SHA-bound final preflight used 2.93 CPU-s, .313 GiB process RSS and .160 GiB
anonymous scope peak. GPU job 21839 independently teacher-forces all unique paths
using the original spectral bags, checkpoint and formula law. The mass accounting uses each
path once per query and separates canonical-drawing identity from competition keys.
[Predictions](data/tmp/denovo_mass_20261119/PREDICTIONS.md) ·
[Finite path roster](data/tmp/denovo_mass_20261119/paths.parquet) ·
[Binding and cost](data/tmp/denovo_mass_20261119/prepare.json).

CPU pre-read: 49,642 exact-formula completed paths give 47,202 query/drawing
classes and 47,060 query/metric-key classes, including 138 multi-drawing keys.
Only 930 distinct drawings required explicit metric-key lookup. The registered
skeleton invariant resolves the membership of the remaining singleton classes.
Summed over queries, the sampler assigns 1.123 observed mass to nonmodal paths
within drawings and .178 to nonmodal drawings within keys. Among the 1,303
multipath drawings, the median nonmodal path share is .112. Three of four restart
truths, including the single NP-like hit, use paths absent from D1. These results
use incremental probabilities. Same-law truth union and parity await the separate
teacher read.

The first all-drawings normalization was stopped after 606 CPU-s and 196.5 s wall
when throughput missed forecast. Systemd reported 1.3 GiB total memory peak and
661.5 MiB swap peak. There is no process RSS receipt from that interrupted run.
The exact membership redesign reduced the number of canonical key requests
from 47,196 to 930 and used 17.71 CPU-s, .757 GiB process RSS and .613 GiB peak
anonymous across workers. The sampled only aggregation used 1.27 CPU-s and .307
GiB process RSS. The CPU publisher waits on successful completion of job 21839.
[Key coverage and resources](data/tmp/denovo_mass_20261119/key.json) ·
[Sampled-only mass](data/tmp/denovo_mass_20261119/sampled.json).

