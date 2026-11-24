---
date: 2026-11-18
line: legacy
arm: writer-a-bs-by-anneal-ablation-read-noise-a-from-scratch-wsd
status: legacy
result: writer A/B protocol: identical branches differ +-.02 so only paired reads count; deterministic batch stream; WSD 6k decay from trunk 21k S1 sel .770, vs served c2 +.021 (SE .009); np rows trade e180 for other (sel -.017 without, z 1.7)
topics: training-recipe, writer, eval-protocol
parent: 2026-11-17: unlabelled spectra (GeMS) as supervision for the writer: feasibility (CPU only; nothing trained)
moved_from: ABLATIONS.md line 14238 at b2b89c7b
---
### Writer A/Bs by anneal ablation: read noise, a from-scratch WSD trunk, and one validation (2026-11-18, agent protocol; jobs 21194, 21197-21210; `data/tmp/aligned_20261116/predictions.md` "protocol")

Why: every writer A/B since c5 continued c5/last.pt at 1e-4 with warmup 0 after c5's schedule had ended at 1e-5.
Ops' restart diagnostics (jobs 21167-21168) located the cost: c5's raw weights read 5.94 / .7523 (dev nll / S1 sel)
at a rate near zero, ~7.8 / .738 at 1e-4 on the batches they had fitted (the old stream seeded workers by start
step, so a fresh `init` run replayed its parent's batches; c4 and c5 replayed c2's), ~6.2-6.4 on fresh batches;
optimiser moments made no difference. Identical controls spread by about +-.02.

Changes (branch `protocol`): batch n of the writer stream is a function of (recipe `seed`, n) alone, any worker
count, with separate generators per source (queries, synthesised rows, formula-only rows); runs carry the stream
position (`cursor`) apart from the schedule step; prewarm's warm-up updates are rewound in place
(`training.Rewind`), so each update is one stream batch, in order, fresh or resumed; `schedule` "wsd" (1 - sqrt
over the last `decay` steps); `keep_every` keeps whole run states; `branch` continues one under the trunk's recipe
plus the treatment; reads/<step>.npz keep every per-query read; `python -m casmi.aligned.paired` compares two.

S1 own RR@25, paired over n = 300 e180 + 582 other; SE over queries; MDE = 2.8 SE.

| comparison | sel diff | SE | other diff | SE | e180 diff | SE |
|---|---|---|---|---|---|---|
| c5 best read twice | 0 (bitwise) | 0 | 0 | 0 | 0 | 0 |
| c5 - c2 (best) | +.0087 | .0059 | +.0173 | .0088 | +.0002 | .0079 |
| c5 - c4 (last, EMA) | +.0067 | .0066 | +.0031 | .0086 | +.0102 | .0101 |
| ctl2 - ctl (identical branches) | +.0009 | .0038 | -.0001 | .0052 | +.0019 | .0055 |
| seed1 - ctl (branch on seed 1) | -.0081 | .0076 | -.0095 | .0099 | -.0067 | .0114 |
| np0 anneal - ctl | -.0258 | .0074 | -.0504 | .0106 | -.0012 | .0104 |
| np0 from scratch - ctl | -.0166 | .0097 | -.0694 | .0137 | +.0363 | .0137 |

- Trunk (runs/aligned/trunk): c5's data recipe and writer at 3e-4 / .005, warmup 500, constant rate, EMA 1,000,
  4 workers, seed 0; 7.7-7.9 updates/s, loader wait < .3%, ~5,200 updates a 15-minute slice, no jump at slice
  boundaries. S1 sel at 3k/6k/9k/12k/15k/18k/21k: .396/.593/.650/.696/.719/.725/.743 (ws0 to 12k .368/.576/.643/.691;
  w0 at 15k/18k/21k .666/.694/.694). At 21k e180 .836 (w0 .850), other .650 (w0 .538). States every 3,000 steps.
- Branches (runs/aligned/ab/t12-*): trunk step12000 + 3,000 steps decaying to 0, EMA 300; 7.5-12.5 min each.
  Control sel .732 (trunk at 12k .696, the trunk's own 15k .719).
- Training is not bitwise reproducible (identical branches start equal and end apart); reading is. The paired SE
  holds the per-query training noise. Arms on one stream disagree half as much as arms on different seeds.
- Validity (np_share .85 vs 0): the anneal arm and the from-scratch pair agree on other (same sign, .72 of the
  size). On e180 the from-scratch pair gains +.036 (z 2.7) and the anneal arm shows nothing: effects that build
  over all of training are not seen in a 3,000-step decay, and the anneal's sel verdict (-.026) overstates the
  from-scratch one (-.017, z 1.7).
- A 6,000-step decay from the trunk's 21k state (runs/aligned/ab/t21-d6k, two jobs): S1 sel .770 / other .681 /
  e180 .859; against the served c2 sel +.021 (SE .009), other +.056 (SE .012), e180 -.013 (SE .013), dev nll -.55.
  Against t12-ctl +.038 (SE .009). Not read on W1's lists.
- The np rows, from scratch: they cost e180 (likelihood and rank) and buy other; over 15k steps the net on sel is
  -.017 for removing them (z 1.7, not resolved).
- Measured: everything in the table and lists. Inferred: that the e180 gap between designs is a slow capacity
  effect rather than noise (z 3.0 on the scratch-minus-anneal difference, one pair). Not verified: a run-level
  shift shared by all queries (one null pair of each kind: none at ~1 SE); validity for objective or other data
  changes; anneal length beyond 3,000; ops' suggestion that NorMuon's fixed-size updates are what turns replayed
  batches into a hole (update coherence on replayed vs fresh batches, not measured).

