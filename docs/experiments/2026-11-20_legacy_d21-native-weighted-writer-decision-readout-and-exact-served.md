---
date: 2026-11-20
line: legacy
arm: d21-native-weighted-writer-decision-readout-and-exact-served
status: legacy
result: unknown
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 17303 at b2b89c7b
---
### D21 · Native-weighted writer decision readout and exact served baseline (2026-11-20)

Recomputed Astra's full-roster W1 and .510 baseline on the 524 C3
queries below .7 and matched the registered per-source ranks, weights
and effective sample sizes. The exact served lists are a separate
baseline from the independent F0 writer contest.

| Source | Queries | Uniform W1 → .510 RR | Native judge mass | Newly present | Full native RR credit on newly present |
|---|---:|---:|---:|---:|---:|
| Public | 225 | .25003 → .33614 | .20583 | 33 | .00939 |
| NP | 27 | .36127 → .47693 | .09838 | 1 | .00075 |
| Enveda-180 | 272 | .11482 → .44032 | 0 | 186 | 0 |
| All | 524 | .18558 → .39747 | .30421 | 220 | .01014 |

Native-weighted conditional RR for the 524 goes from .19986 to
.29118 at effective sample size 87.31. The .18365 uniform credit on
newly present truths is averaged over the 524. The .01014 weighted
credit is a contribution to the entire native judge. Public accounts
for .00939 of that contribution. These are gross new-truth amounts.
A paired release decision also accounts for changed ranks of all
already-present truths.

The first writer readout is now native-weighted public C3 below .7,
with uniform and source sensitivities beside it. On that cell,
archived c2's independent F0 baseline is .43772 reach at 512 and
.29474 mixed top-25, compared with .55556 and .39111 uniform.
Secondary C3 .7–.85 remains in both weightings. Enveda-180 remains a
uniform/source read with zero contribution to native totals. The
report differentiates source-conditional rates from full-judge
contributions and handles zero-weight source rows explicitly.
The sealed rank ledgers were reused at .051 scoped CPU-s, .159 GiB
RSS and .052 GiB anonymous, without model scoring.
[Astra ranks](data/tmp/toys_20261119/astra/challenge_native_sim/binding/joint_incumbents_2750/ranks.tsv) ·
[Decision readout and served replay](data/tmp/writer_yardstick_20261120/release512.json).
**Frontier admission on verified compile.** The first-bucket Dynamo package
21838 stopped on a thread-count guard. Proceed with the numerically qualified
compile backend used by 21834, at the same 15.17 GPU-s lower bound and roughly
16–22 GPU-s of service. The prepared graph/scan mix and possible cold shape
lowering support a 120–340 s wall estimate and a 390 s lease for the launched
scorer. Worker, package, and live buffers give a minimum near .9 GiB anon
and 1.1 GiB device. Expect up to .11 CPU-h, 3.0 GiB anon and 1.4 GiB device.
The compiled path changes only the scoring backend. Frontier and background
requests are fixed. Require the .001 median and .006 maximum parity gates.

