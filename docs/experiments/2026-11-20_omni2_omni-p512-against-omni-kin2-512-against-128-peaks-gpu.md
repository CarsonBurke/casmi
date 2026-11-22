---
date: 2026-11-20
line: omni2
arm: omni-p512-against-omni-kin2-512-against-128-peaks-gpu
status: legacy
result: omni-p512 vs omni-kin2 (128 peaks): W1 +.0002 [-.007,+.007]; Enveda block -.007 [-.026,+.012]; no dose response (Spearman -.050); one warm-started epoch does not refit the detection floor
topics: omni, spectrum-density, instrument-shift
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 21638 at b2b89c7b
---
### 2026-11-20 · omni2: omni-p512 against omni-kin2, 512 against 128 peaks · GPU scores, CPU reads

Scope: **series-guard-v2**. Regime: both arms start warm from kin2's ema_16400 (trained at 128), run one unit epoch
at the warm-start rates (lr scale .05: AdamW 2e-5, Muon 2.5e-4), and are read at their final EMA. omni-kin2 is
`runs/omni/ladder/omni-kin2/ema_2822.pt` (packs at 128). omni-p512 is `runs/omni/ladder/omni-p512/ema_2827.pt`
(packs at the store's 512; jobs 22419 and 22420, 22422 W1, 22423 Enveda). Single run per arm; the CIs are 90% query
bootstraps without run-to-run variance. The W1 512 build has the same 825,277 rows (808,591 scored) and the same
keys as the 128 build, and Enveda-s1-512 the same 64,000. The 128 scores are read on those identical rows.

| Read | omni-p512 | omni-kin2 | p512 minus omni-kin2 |
|---|---|---|---|
| W1 same-formula RR@25 (2,215 q) | .4283 | .4282 | +.0002 [-.007, +.007] |
| Enveda block, formula rows (128 q) | .792 | .798 | -.007 [-.026, +.012] |
| Enveda block, shortlist (128 q) | .788 | .795 | -.006 [-.026, +.012] |
| S1 sel, full (882) | .724 | .718 | +.006 (kin2 base .690 at both caps) |

Reports: `data/e2s/omni/w1-512/report_omni-p512_omni-kin2_kin2-p128_same_formula.json` and
`data/e2s/omni/enveda-s1-512/panelread_omni-p512_omni-kin2_kin2-p128_omni-inv-kin2.json`.

Graded against the registered predictions ("what omni-p512 must show", above):
- 2, trained at 512, +.010 to +.030 on W1: **missed**. +.0002 is below the +.005 falsification line.
- 3, placebo: uncut queries +.004 [-.006, +.014] (1,140), cut queries with less than .15 of the sqrt weight past the
  128th peak +.003 [-.014, +.019] (473), the most-cut queries -.009 [-.023, +.004] (554). The placebo holds, but the
  cut queries gain nothing, let alone twice the placebo.
- 4, dose: Spearman of the per-query gain on the share past the 128th peak, -.050 [-.103, +.007] over 1,027 cut
  queries. **Missed**; if anything the sign is wrong.
- 5, Enveda gain over kin2 beyond omni-kin2's: p512 +.010 against omni-kin2's +.016. **Missed**.
- 6, the fitted floor: `floor[domain, cut] - floor[domain, uncut]` barely moves from the warm start. Domain 0 is 3.10
  in kin2, 3.14 in omni-kin2 and 3.08 in omni-p512; domains 1 and 2 move by under .04. log_detect moves by under .02.
  The cut/uncut gap did not shrink in any meaningful way. **Missed**, and this is the informative miss.
- 1, the kin2@512 graft (22378 and 22379): cancelled before running. It scores kin2 at 512 with no training at all, so
  its floor is fitted at 128 too, and it cannot answer anything this run did not.

*What it means.* At these rates one epoch from a 128-trained start does not refit the detection floor: the
parameters that would make the lower 512 floor into evidence stay where kin2 left them. Recorded as: a briefly fine-tuned
128 emission gains nothing from 512 peaks; the detection floor was not refit. Not as: peaks past 128 are empty. The
question stays open (lead), to be priced after the clean 128 retrain and omni-scale's m1.
The registered branch "1 and 2 both near 0, 3 flat" points to an emission without the floor's sigmoid. The floor
read adds a step before that: a 512 arm whose acquisition parameters train at full rate (or a model trained at 512
from the start) is the test that was intended, and this run was not it.

Where omni's gain sits, on the same rows: omni-kin2 minus kin2 is +.019 [+.004, +.034] on uncut queries, +.072
[+.046, +.096] on lightly cut ones and +.067 [+.044, +.089] on the most cut. omni's training gain is three to four
times larger on spectra that 128 peaks truncate. That gain comes without reading the extra peaks.

Decision: the clean retrain uses omni-kin2's recipe at 128 (lead, 2026-11-20: "at 512 if p512 wins"; it did not).

