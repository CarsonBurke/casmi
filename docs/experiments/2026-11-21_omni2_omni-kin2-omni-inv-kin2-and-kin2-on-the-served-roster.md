---
date: 2026-11-21
line: omni2
arm: omni-kin2-omni-inv-kin2-and-kin2-on-the-served-roster
status: completed
result: uniform-127 catalogue-only roster panels (series-guard-v2, 2,000 queries each): omni-kin2 - kin2 +.041 [+.030,+.051] np (.616 -> .656), +.017 [+.011,+.023] enveda (.963 -> .980); omni-inv-kin2 adds nothing over omni-kin2 (.003)
topics: omni, dev-panels, inverse
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 21889 at b2b89c7b
---
### 2026-11-21 · omni2: omni-kin2, omni-inv-kin2 and kin2 on the served-roster panels · GPU scores, CPU reads

Scope: **series-guard-v2**. Networks unchanged: omni-kin2 and omni-inv-kin2 `ema_2822`, kin2 `ema_16400`, all
read at the fp16 default. Rows: `data/e2s/omni/{np,enveda}-roster`, built with roster v1 (`evaluate build --roster
--sample 127`). Each query has its truth and a uniform 127 of its formula's other catalogue identities, seeded per
query. **Pool: catalogue only (known rows), uniform-127 sample, not served-comparable.** Most sampled rivals are
obscure catalogue isomers, far easier than a served list's. The read is `panelread.roster_rr`: RR@25 over the
formula's whole roster, with each uniform row standing for N_rest / m' identities, under the 1e-5 tie rule.

| Panel | Queries | n_formula median | Sample covers the roster | kin2 | omni-kin2 (minus kin2) | omni-inv-kin2 (minus kin2) |
|---|---|---|---|---|---|---|
| np | 2,000 | 167 | 46% | .616 | .656 +.041 [+.030, +.051] | .653 +.038 [+.027, +.049] |
| enveda | 2,000 | 1,410 | 6% | .963 | .980 +.017 [+.011, +.023] | .983 +.020 [+.014, +.026] |

Intervals are 90% query bootstraps of the per-query difference against kin2.

What it shows:
- **omni beats its warm start on both panels at n=2,000.** The NP gain (+.041) is about the size of W1's
  all-rows gain (+.042). The 128-query Enveda shortlist block could not resolve its +.016; here +.017 is resolved.
- **omni-inv adds nothing over omni-kin2 here.** Their difference is .003 either way, inside the inconclusive band.
- **The absolute values are not served numbers.** Enveda's .96 to .98 comes from easy uniform rivals, not small
  rosters: only 6% of its rosters fit inside the sample. Read these values only against each other.

Reports: `data/e2s/omni/{np,enveda}-roster/panelread_kin2_omni-kin2_omni-inv-kin2.json`. Per-row scores, which the
judge joins by isomer_row through `table.parquet`: `data/e2s/omni/{np,enveda}-roster/scores/`.

Cost: job 22536, 585 s wall for both builds and three networks. The edge count took 62 s and is done once. Graph
compiles took 98 to 146 s per network, cold on these new shapes. The reads took 18 to 37 s each; omni-inv-kin2 waited
18 s on its loader at the 6 GB cap. The analytic minimum was about 190 s; the cold compiles are most of the rest. Host:
638 CPU-s, anon peak 4.2 GiB, memory.peak 6.0 GiB including page cache. An earlier submission, 22533, failed in 13 s
on the wrong interpreter, with no GPU time.

