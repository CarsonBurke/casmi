---
date: 2026-11-12
line: legacy
arm: e3-discriminative-fine-tune-of-fwd-v2
status: legacy
result: E3 rank fine-tune of fwd-v2: np/pub generated RR rank-mle +.108+-.013 but spectrum-dependent part only +.009+-.023 (swap control), e180 .759 -> .612, all .322 fwd_readout vs .302; gain is a structure-only cue, premise not supported
topics: neural-ranker, shortcut-leakage
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10830 at b2b89c7b
---
### E3: discriminative fine-tune of fwd-v2 (2026-11-12; agent e2s-build; `casmi.e2s.fwdrank`, `scripts/e2s/e3_read.py`; jobs 19770, 19776-19779; `data/tmp/e2s_20261109/e3/{build.json,read/read.json}`; predictions `data/tmp/e2s_20261109/train_predictions.txt`)

Leak re-check: generated rows filtered by held-out keys only: 158,283 rows (86,350 keys) equal an A3 non-truth
key (earlier count 127,119 / 68,503, same leak, difference not reconciled); under current masks 0 of 3,463,533.
E3 pools (940,413 rows): 0 A3 keys, 0 held-out keys, 0 blocked rows; 1,576 database rows sharing a blocked
skeleton dropped.
Setup: fwd-v2 EMA weights, 23,916 training molecules, 40-rival pools (12 nearest, 16 generated, 4 NP, rest
uniform), 9,000 steps at 0.25x lr. Rank arm: truth + 31 rivals, loss NLL + CE (pools ~39, so near-whole-pool;
"self-mining" decided only ~8 rows). Control: same queries, truth NLL only. ~1.4 GPU-h total.
A3 identical rows (839,436), RR@25 within formula, np/pub C2/C3 macro, base / mle / rank / fwd_readout:
generated .301/.260/.368/.381; database .504/.486/.528/.566; near64 .524/.510/.554/.586; all
.250/.214/.302/.322. e180: generated .740/.689/.669/.816; all .688/.643/.612/.759.
Paired, np/pub generated: rank-mle +.108 +- .013; rank-base +.067 +- .014; mle-base -.041 +- .010.
Swap control (320 np/pub queries with a same-formula donor): rank-mle vs generated +.068 own spectra, +.030
+- .008 donor spectra; rank-base +.035 own, +.026 donor => spectrum-dependent part +.009 +- .023. Rank-arm NLL
+0.19 nats/spectrum over control; training-list top-1 .81 -> .975 (memorised pools). Without 134 skeleton-
overlap queries: rank-mle +.080, rank-base +.046.
Reading (lead): formally above the kill line (+.05), but the gain over the untouched model is mostly a
structure-only cue (generated rows look generated), it does not reach fwd_readout, and e180 drops -.07. The
hard-negative premise as tested is NOT supported as spectrum evidence. A ranking loss over structures learns
any per-candidate prior it can; the objective must make structure-only terms cancel.
Fragment cost (40 val queries): enumeration 1.45 ms/row (predicted .2-.6), median 585 fragments (p90 1,539),
GPU warm 1.7k rows/s (31k row-spectrum pairs/s, 3.2 GiB), wall 529 rows/s: loader-bound.

