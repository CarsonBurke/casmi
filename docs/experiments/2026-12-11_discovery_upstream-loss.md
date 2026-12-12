---
date: 2026-12-11
line: discovery
arm: upstream-loss
status: completed
result: "The 607 members retain all 589 eligible declared keys. The 45 missed masked C3 already have formula support, 39 lack guided slots. All 167 extras are catalogued and 58 repeat NP. Only IsoRefine changes key sets on 57/58 repeats."
topics: retrieval-recall, dev-panels, eval-protocol, formula-adduct, metric-key, c3-absent-truth, shortlist
code: scripts/discovery/upstream_loss.py
scratch: data/tmp/discovery_upstream_loss_20261211/
---

## 2026-12-11: upstream-loss (discovery)

What does an intervention before ranking actually recover in the comparison with v13?
Separate the 48 C1, 559 C2, 238 artificially hidden C3 and 167 extra C3
owners. Only the first three cells have a registered raw v33 run policy.
Search and read the [C2 decomposition](2026-12-11_v32_c2-decomp-and-c3-arbitration.md),
[anchor](2026-12-11_v32_full-5fold-eval-and-anchor.md),
[acquisitions](2026-12-11_v33_augment-acquisitions.md),
and `data/tmp/reach_vs_order_20261211/{analyze,v13_stages,v32_stages}.py`.
Treat v13 raw as the historical filter and rescore of oracle proposals. It
retains oracle features and cannot add proposals from a raw rerun.

Before reading the joint per-query evidence I expect at most three C2
misses inside an enabled declared catalogue window. The broader C3 problem
should survive fixing raw mass windows and mask handling. I expect most
extra 167 owners to be physically absent from the catalogue, and expect
the 238 deliberate masks to explain most apparent missing catalogue keys
inside the core. Compare the production clustered windows to primary,
all individual scans, unrounded versus quantised mass, and alternates with
element filters. Count competing rows in any relaxed windows. Match observed
Stage 1, final proposals, scored and issued keys by the metric identity.
Use ranking-free opportunity bounds where a rerun would require inference.
Compare final-slate truth formula availability separately from identity.

CPU only. Lower bound one pass over the store's direct identity and skeleton
columns (1.9 GiB read), signed candidate columns and raw acquisitions.
Predict 0.01–0.04 CPU-h including imports, joins, query grouping and cache
reads, 0 GPU-s. Resident floor around 0.6 GiB (Python, native imports and active
columns), expected 1.5–3 GiB anonymous plus read-only mapped pages, 5 GiB cap
and two threads. Fixture checks and input inspection combined under 0.01
CPU-h and 2 GiB anon. Restrict all panels to the signed development roster.

### 2026-12-11 · Paired catalogue intervention and capacity check

Inspection 36354 and 36360 falsified my prior about the 167. They include 58
NP owners repeated across arms. The native and conditioned base archives
already show 165 versus 99 labelled rows. Physical audit 36391 finds 167
canonical database owners and 165 declared-window hits here. The archive
is sorted by stored metric key. Its prefixes have no recruitment meaning.
Test fixed-support pruning by actually sorting retained declared DB rows
by Spec2FP score, report capacity before the last guided generator and
compare native versus conditioned final proposals on canonical identities.
I expect retained-DB pruning to 128 to cost at least one member key, and
the final generator to have no capacity on a quarter of the 45 missing C3.
Compute from the archived scores, route counts and existing physical ledger.
Predict under 0.01 CPU-h, 0 GPU-s and 2 GiB anon on two CPUs, floor one
pass over needed columns and a grouped sort of declared database proposals.

### 2026-12-11 · Repeat negative control

36420 finds equal Pass 1 stored-key sets but different final sets in
57 of 58 paired owners. The 238 already masked both ways also change,
197 to 193 keys, with nine removals and five additions. I predict the
largest source of divergence is IsoRefine, whose shared RNG depends on
batch composition. Check exact key sets before and after each generator,
and Pass 1 seed features in the archive. One pass through selected columns,
under 0.005 CPU-h and 1 GiB anon, 0 GPU-s. Reuse the existing signed inputs.

### 2026-12-11 · Read

Run `python -m scripts.discovery.upstream_loss` then
`python -m scripts.discovery.upstream_loss_repeats` in CPU admissions. See
[report](../../data/tmp/discovery_upstream_loss_20261211/report.json),
[per-owner rows](../../data/tmp/discovery_upstream_loss_20261211/owners.parquet)
and [repeats](../../data/tmp/discovery_upstream_loss_20261211/repeats.json).
36391 measured the raw windows, 36420 reused those 954 owners' fields
and replaced the meaningless archive prefixes with a sorted-score probe.
36436 located repeat differences. Respectively 33.25 and 12.15 CPU-s
in scope then 3.45 process CPU-s, 1.55, 1.01, 0.61 GiB peak anonymous,
3.00, 2.28, 1.29 GiB process RSS. Eight fixtures passed 36418. Zero GPU.

| Development cases | Pre-mask DB + curated | Declared key window before mask | Conditioned base | v32 all hypotheses | Scored | Issued | v13 raw proxy scored |
|---|---:|---:|---:|---:|---:|---:|---:|
| C1 48 | 48 | 47 | 47 | 47 | 47 | 47 | 47 |
| C2 559 | 551 + 6 | 542 | 544 | 546 | 544 | 523 | 526 |
| Masked C3 238 | 231 | 231 | 99 | 193 | 193 | 183 | 219 |
| Extra 167, separate | 167 | 165 | 99 | 125 | 125 | 106 | 141 |

Base is the archived pre-v32 assembly, including earlier generators. Pass 1
strips their outputs before generating again. Canonical metric keys recover
one C2 tautomer missed by the stored key. Comparing a neutral formula mass
instead of the charge-adjusted curated route misses three eligible cations.
Two C2 genuinely absent from the indexed and curated catalogues are generated
by IsoRefine and beam search respectively. Both rank first. All 229 measured
C2 have final support. The 16 missed members all come from PUB and none
scores in v13's raw-window proxy. Fourteen are out of window and two
are dropped alternate-only hits (Na/H and halogen isotope). This identifies
the observable bound. A particular wrong adduct or isotope cannot be inferred
from every large mass residual.

Using actual v33 input cleaning, pinned offset and all clusters rescues two
member formulas over the primary scan adduct. Individual scans recover no
additional masked or member formula. Four-decimal rounding changes zero
formula hits. Widening member windows from 20 to 50 to 100 ppm makes
589, 591, 593 keys physically eligible while searching 6.73, 16.92,
32.73 million rows. Truncating the retained declared DB by Spec2FP score
alone from all to 256 or 128 loses 25 or 60 of 583 keys. This is a
fixed-slate prune, not the fitted multi-feature retrieval policy. Across
845, 37 exceed four packed acquisitions. First-four drops an adduct on 17,
coverage-v1 on one. Neither loses the only mass-supporting channel. This
cap is downstream of retrieval.

The signed v33 global mask leaves zero of the 231 catalogued C3 identities,
as intended. All 238 have declared and scored formula support. The 45 misses
include two older generated proposals lost on regeneration and 43 absent
from both. v13's raw proxy reaches 29 of the 45 (12.11808 RR sum).
Among the 45, 39 have zero new guided slots, 43 fill the shared cap and
29 fill IsoRefine. Holding all earlier acceptances fixed, there are 152 of
2,160 guided slots, 1,500 with 608 shared slots instead of 576, 2,121
if alternate slots alone are returned. These are upper bounds on
additional capacity. New acceptances and ranking require an actual replay.

The extra 167 contain 109 unique PUB and 58 repeated NP. Native to v13
conditioning changes their base support 165→99 and scored support 165→125.
The former is a direct mask intervention. Interpret the latter cautiously.
On the 238 already masked both ways the eight inspected Pass 1 features
and candidate sets are identical. Pre-IsoRefine sets differ on 10 and
IsoRefine on 237, with 9 losses and 5 gains in final support. The cleaner
58 within-condition repeats have zero pre-IsoRefine differences yet 57
different IsoRefine and final sets. Six RRs differ. v32 reuse skipped
recomputing the 607 members. The discovery is consistent with a shared
decoder RNG and cross-query stopping. Unarchived seed scores can also differ.
These are development support counts, with fitted retrieval weights on
this population and no estimate of independent leaderboard performance.
