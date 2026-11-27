---
date: 2026-11-26
line: codex-4eng-regime
arm: physics-fusion
status: completed
result: Regime gating was flat against a linear blend on all panels, failed NP500 swap (.11055), and cut H1 Stage 2 fusion .52077 to .51439. Global blend lifted H1 Stage 2 by .01919.
topics: neural-ranker, eval-protocol, metric-key, shortcut-leakage, forward-model
code: scripts/four_engine_regime/fusion.py
scratch: data/tmp/codex_4eng_regime_20261126
---

## 2026-11-26 · Query-gated fusion on fixed candidate shelves

[Ideas 10, 11 and 29](../ideas.md) propose a judge
that can adapt to the observed evidence. The earlier
[frontier fusion](2026-11-26_codex-frontier-autopsy_frozen-frontier.md)
added .01295 to H1 stage 2 and .02241 to W1 noprov,
was flat on W1 full_2q and failed the .100 NP500
permutation gate. [TreeCross slice 2](2026-11-26_gemini_treecross-v4-dualbi.md)
reports a reversal at weak fragment coverage.
The [submission readiness audit](2026-11-26_kaggle-anchor_v7v4-readiness.md)
found that an acquisition-calibrated v7 layer lost on
the full W1 shelf while shortlist surrogates looked better.

Compare a linear four-engine ensemble with a one-split
regime ensemble in the same five whole-family held folds.
Bind E2E v7, TreeCross-v4, Forward-v3.1 peak-mono and
analog_v4_24k canonical at exact candidate and acquisition
IDs. Reuse the audited TreeCross copy and writer
eligibility vetoes in both lanes. Masked head values
cannot enter gate statistics. Treat archival Omni Kin2
as a comparator wherever signed, given the historical
fit-role overlaps. The historical NP500 K64 slates have
no exact served Stage-2 comparator. Use Kin2 there.

Normalize per query over finite drawings and blend
before the competition-key maximum. Each head's
missing contribution is zero. Abstain on rows with
no finite positive-weight head. On NP500 stabilize
the spread with a per-engine floor equal to the median
right-training query standard deviation, shared between
right and swap. This preserves deliberately flattened
scores under permutation. W1 and H1 use unit query
spread. Both arms choose from the union of the
nonnegative quarter-simplex and the earlier positive
eighth-simplex.

One gate may replace the global mixture on a predeclared
regime. Regimes are physical neutral mass >=550 Da, Na
or Cl carrier, any negative scan, absent recorded CE,
low best Forward explained intensity (<.80; a scan
and candidate prediction, no truth drawing), top-key
disagreement between E2E and Forward, and high mean
normalized entropy (> .85) between those two heads.
Require both branches to have at least 12 training
queries in at least eight structural families. Require
the training MRR-sum gain to exceed twice the total
variation distance between the global and local weight
vectors. Ties choose the global mixture. No gate reads
library, catalogue membership, candidate metadata,
dataset family, or model eligibility flags at inference.
The two-head agreement restriction avoids encoding the
writer or TreeCross audit masks in the gate. A physical
swap uses that lane's issued spectra and score summary.
Record when the two-cut stat has no safe archive.

Keep complete outer held NP500 denominators. In
training exclude any query on either lane whose
physical scans intersect an outer held scan list on
either lane. Fit entropy, weights and regime without
held query labels. Both the global mixture and any
regime must meet training swap <= .100 MRR@25 and
median right-to-swap rho <= .25 on finite common
metric keys. If the global has no feasible choice,
keep the lowest swap MRR and disclose the fold.
Test both gates again on the untouched outer predictions
without modifying the chosen settings.

Measure expected-tie MRR@25 on every issued query.
For W1, read the copy/identity-disjoint 1,713 queries
of the sealed 1.37M-row shelf at their exact candidate
support. Only the native scored window supplies residual
updates. Replay raw Stage 2, full_2q and noprov with
the rest of the shelf intact. On H1 use matched K128
Stage 2. Report a pure ensemble as well as incremental
overlays against incumbent. Fit overlay coefficient
from 0, .125, .25, .5 and 1 on the same outer training
folds. Apply it in original incumbent units using an
observed per-query standard deviation.

Predict H1 improvement over global from the heavy or
adduct gate, unlikely to exceed +.015. Expect W1 noprov
to gain more from residuals than full_2q, whose global
and gated residuals may both reduce to zero. For NP500
expect the training-scale floor to help the perm gate
while some right gains disappear. Set promotion to
positive held MRR vs global plus a positive Stage-2
increment wherever a matched Stage 2 exists, with
strict NP500 guard compliance.

All work is CPU only. The minimum reads the signed
candidate/head and acquisition tapes, factorizes each
native and parent key layout once, evaluates the fixed
weight grid, and compares common-key NP500 ranks for
the chosen lane-dependent policies. Estimate 60–180
CPU-s (minimum 25), 1.5–2.8 GiB peak anon, at most
5 GiB inclusive. Declare 6 GiB, two cores, 410 wall-s
and 0 VRAM. Correctness fixtures use <=20 CPU-s,
two cores, 3 GiB and 60 wall-s.

### 2026-11-26 · Two-cut feature binding

The [competitive-peaks geometry](2026-11-26_codex-compset-align_competitive-peaks.md)
already contains independently recomputed tight two-cut
hit fractions for all four lanes, including the swapped
acquisitions. Use maximum `tight_raw` across the
unchanged scored candidate window for the <.80 regime,
in place of the Forward explained-intensity proxy.
This is the fraction of retained sqrt-weighted product
signal matched by the 5 ppm/1 mDa envelope. The maximum
depends on the candidate window, so it is an observed
query-to-slate statistic. It uses no truth drawing,
candidate origin, or model eligibility flags.

### 2026-11-26 · W1 comparison binding correction

Job 27369 read NP500, then stopped at W1. The
signed W1 Kin2 nomination tape includes scores
that the native frontier reader does not copy.
Verify its exact drawing and formula rows, then
join scores as the archived comparator. The fit
does not use Kin2. Retry within the same caps and
policy. The preliminary NP500 means are .64912
global and .64983 gated. Both pass rho and both
exceed .100 swap on the outer folds. Keep the
original rule and report both failures.

### 2026-11-26 · Exact held read

CPU 27371 completes the fixed slates with TreeCross
v4 at step 21,328. W1 replays all 853,685 rows of
the disjoint query subset, with head scores on
218,896 native rows. H1 replays all 19,703 rows.
NP500 uses 24,787 drawings in each lane.

| Expected-tie MRR@25 | Queries | Incumbent | Global | Gated |
|---|---:|---:|---:|---:|
| NP500 K64 standalone, archived Kin2 comparator | 500 | .60045 | .64912 | .64983 |
| NP500 swap | 500 | .09043 | .10151 | .11055 |
| H1 standalone, archived Kin2 comparator | 154 | .16450 | .23629 | .23748 |
| H1 Stage 2 with residual | 154 | .50158 | .52077 | .51439 |
| W1 disjoint standalone, archived Kin2 comparator | 1,713 | .34772 | .44169 | .44094 |
| W1 disjoint full with residual | 1,713 | .59447 | .59686 | .59686 |
| W1 disjoint full_2q with residual | 1,713 | .61066 | .61002 | .61001 |
| W1 disjoint noprov with residual | 1,713 | .47875 | .49814 | .49826 |

Gated minus global standalone was +.00071
[−.01571,+.01670] on NP500, +.00119
[−.00543,+.00794] on H1, and −.00076
[−.00517,+.00342] on W1 disjoint. These are paired
family-bootstrap intervals on fixed held scores.
With H1 Stage 2, gating loses .00638 vs the global
residual [−.01692,+.00047]. The gated W1 noprov lift
over its incumbent is +.01951 [+.01193,+.02788],
essentially identical to the global +.01939. The
full_2q gated delta is −.00065 [−.00207,+.00058].

The gating policy changes mixture on 144 NP500,
43 H1 and 445 W1 disjoint held queries. H1 >=550 Da
gains .00714 standalone across 49 queries, but loses
.0200 against the global Stage-2 overlay. W1 heavy
gains .01563 standalone, while the exact full_2q
overlay loses .00397 against its incumbent on that
slice. Improvement in native heavy discrimination
does not establish stronger incremental evidence
against the full incumbent. On W1 the .80 tight-hit
gate includes 1,571/1,713 queries, and on NP500
474/500. No selected policy used this cutoff.

All gated policies pass their five NP500 training
shortcut screens. The global fallback is needed in
one fold with no feasible arm, where its training
swap is .10070. Physical overlap exclusions retain
263–275 training queries per outer fold. Held median
rho is .11905 global and .13287 gated, under .25,
but held swap MRR exceeds .100 in both arms.
Thus the tested calibration cannot authorize either
NP500 policy. This is a failure of the combination
and held calibration, not a direct measurement of
which engine or feature produced any particular
swapped ranking.

The job used 35.88 CPU-s, 1.39 GiB peak anonymous
and 5.31 GiB with cache. Source verification and
cache account for the inclusive peak. No GPU ran.
The seven input and fusion fixtures passed in
27370. The incomplete 27369 read selected the same
NP500 settings as the complete corrected run.
[Fusion receipt](../../data/tmp/codex_4eng_regime_20261126/fusion.json).
[Per-query read](../../data/tmp/codex_4eng_regime_20261126/fusion-query-rr.parquet).
