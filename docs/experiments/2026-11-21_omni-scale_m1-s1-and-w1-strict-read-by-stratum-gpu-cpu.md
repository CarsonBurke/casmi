---
date: 2026-11-21
line: omni-scale
arm: m1-s1-and-w1-strict-read-by-stratum-gpu-cpu
status: legacy
result: m1 vs omni-kin2 top1: np/C3 -.063 [-.126,-.011], pub/C2 +.031 [+.010,+.053], all +.008 [-.005,+.020]; S1 sel +.0085 unresolved; split decision, not a win
topics: omni, np-chemistry, eval-protocol
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
moved_from: ABLATIONS.md line 23024 at b2b89c7b
---
### 2026-11-21 · omni-scale m1: S1 and W1 strict read by stratum · GPU + CPU, against the registered prediction

**Run.** omni-m1, the phase-2 round-1 arm, unaugmented. It trains on
lists drawn from the cascade's top K with origin carrying no label,
warm from kin2's ema_16400. The regime is strict HELD_EXCLUDE (exclude
51). It ran 2,832 steps and read ema_2832.
- Training was jobs 22567 (slice a, to step 708) and 22608 (708 to 2832,
  675 s, anonymous peak 10.9 GiB, VRAM 11.4 GiB).
- W1 scoring was job 22615: 218 s, anonymous peak 3.2 GiB, VRAM about
  5.7 GiB.
- The reference is omni-kin2 (ema_2822), the same recipe on kgroups'
  lists.

**S1** (held-free, 882 queries, paired against omni-kin2's ema_2822 read
over the same index):
- sel .7266 against .7181: +.0085 ± .0068 (z 1.24), unresolved.
  Predicted +.005, range -.010 to +.020.
- Generated-row gain (dep_generated) +.0145 ± .0066.
- Swap top1 +.0064 ± .0032.
- Spectrum NLL is +.055 per spectrum worse than omni-kin2, and +.086
  over kin2. The run's own guard (tol .03) fails. The prediction
  expected the training CE to rise; this much rise in NLL was not
  stated.

**W1, same-formula, known-only against all rows** (2,215 truth-present
queries). Two spellings:
- best-of-spellings: as issued, any truth drawing credited;
- one representative: the canonical drawing, with the other truth
  drawings removed.

Each difference is m1 minus omni-kin2 with a 90% query bootstrap. Script
`data/tmp/omniscale_20261120/m1_reads.py` (RR@25) and `m1_top1.py`
(expected top1). Outputs: `data/e2s/omni/w1/m1_reads_omni-m1_kin2_omni-kin2.json`,
`m1_top1.json`.

Top1 (the registered metric):

| stratum | n | m1 | omni-kin2 | kin2 | m1 - omni-kin2, best-of-spellings | one representative |
|---|---|---|---|---|---|---|
| np/C2 (= bench v3 np, NP-db members) | 113 | .150 | .177 | .115 | -.027 [-.089, +.035] | -.009 [-.062, +.044] |
| np/C3 (NP series, non-members) | 95 | .095 | .158 | .116 | **-.063 [-.126, -.011]** | -.053 [-.116, .000] |
| pub/C2 (NP-db members) | 769 | .205 | .174 | .166 | **+.031 [+.010, +.053]** | +.026 [+.005, +.047] |
| pub/C3 (non-members) | 434 | .212 | .212 | .189 | .000 [-.028, +.028] | .000 [-.025, +.025] |
| e180/C2 | 517 | .652 | .660 | .590 | -.008 [-.035, +.019] | same |
| e180/C3 | 111 | .613 | .622 | .568 | -.009 [-.081, +.063] | same |
| (all, for the registered test only) | 2,215 | .324 | .316 | .285 | +.008 [-.005, +.020] | +.005 [-.007, +.018] |

RR@25 tells the same story:
- pub/C2 +.018 [+.003, +.034];
- np/C3 -.063 [-.106, -.022];
- np/C2 -.014 [-.056, +.029];
- e180 -.007;
- all +.004 [-.005, +.012].

In W1, truth NP-database membership is the class split: 881 of 882 C2
truths are COCONUT or LOTUS members, and no C3 truth is. So the C2 and
C3 cells are the membership stratum (common.md d119b47).

**Provenance (the drawn-flag cue, AUC .458).** The fair test compares
the same 1,160 queries (those whose truth has a catalogue copy) with and
without generated-only rows:
- with them (truth_cat): m1 - omni-kin2 +.0077 RR@25;
- without them (catalogue): +.0081.

Removing generated rivals barely changes the difference. On the queries
whose truth is generated-only (1,055), m1 - omni-kin2 is -.001. So
there is no sign that m1 down-weights generated rows by provenance. The
np/C3 loss is the same with catalogue truths (-.068) and generated-only
truths (-.061).

**Against the prediction** (W1 same-formula top1 +.015, range -.005 to
+.04, falsified below +.005; S1 +.005; panels same sign as W1):
- top1 +.008 is not falsified, but its interval includes 0.
- S1 +.0085 is inside its range.
- Panels: mixed, and not the same sign as W1 overall (below).

**Panels** (RR, m1 minus omni-kin2, 90% query bootstrap; jobs 22618,
22619, np-roster 262 s / 2.83 GiB anonymous, enveda-roster 316 s /
2.51 GiB). Split by the series v1 query's truth NP-database membership.
Script `data/tmp/omniscale_20261120/panel_strata.py`, output
`panel_strata.json`.

| panel | stratum | n | m1 | omni-kin2 | m1 - omni-kin2 |
|---|---|---|---|---|---|
| np-roster (NP-series QTOF) | NP-db members | 1,384 | .6872 | .6910 | -.0038 [-.0127, +.0050] |
| np-roster | non-members | 616 | .6511 | .6623 | -.0112 [-.0246, +.0023] |
| enveda-roster | non-members (all) | 2,000 | .9874 | .9844 | **+.0030 [+.0008, +.0053]** |

The NP-series panel leans the same way as W1's np cells, negative and
largest on non-members, though neither stratum resolves. The enveda
roster gains a little.

But m1 does not win as a whole. It gains on pub NP-member truths and
loses on the NP series. The np/C3 loss excludes 0 at 90%, out of seven
cells read; np/C2 is negative but unresolved. Under the lead's stratum
rule this is a split decision, not a win. The likely mechanism is
untested. kmine's lists come from the cascade's top K, whose negatives
are pub-like catalogue and reach structures. That would sharpen
pub/C2's rivals and leave NP-series rivals (larger, glycosylated, many
isomers) underrepresented. The NLL rise is consistent with that too.
That is a hypothesis for round 2, not a finding.

