---
date: 2026-11-21
line: omni2
arm: unknown-rows-dilute-omni-on-w1-as-much-as-every-other
status: completed
result: W1 same-formula RR@25: unknown rivals cost every spectral score .24-.26 on known truths (omni-kin2 .442 all rows -> .680 known, +.238 [.225,.251]); omni-kin2 - kin2 +.038 all, +.025 known; 34.5% of rows known
topics: omni, eval-protocol, dev-panels
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 21852 at b2b89c7b
---
### 2026-11-21 · omni2: unknown rows dilute omni on W1 as much as every other spectral score · CPU read

Scope: series-guard-v2, archived W1 scores, unchanged. Under the lead's rule (common.md adccd88), every read now
reports two pools. This entry splits omni2's W1 same-formula read (`fgate_standalone.per_query`, 2,215 queries) by
pool:
- **all rows:** every row of the truth formula, the read every earlier omni2 W1 entry reports;
- **known rows:** the truths plus only the rivals in PubChem, COCONUT, LOTUS or the library. Known is recall's
  definition, from `data/eval_v2g/pool.parquet`.

Every W1 row carries the pool flags. 34.5% of rows are known and 41.3% are generated (edit or guided products). Of
the truths, 58.4% are known and 50.1% are generated; a row can be both. Script and output:
`data/tmp/omni2_20261121/w1_known.{py,log,json}`.

Queries with a known truth (1,573), the fair contrast (90% query bootstrap on known minus all):

| Score | All rows | Known rows | Known minus all |
|---|---|---|---|
| fwd_readout | .473 | .711 | +.238 [.225, .251] |
| omni-kin2 | .442 | .680 | +.238 [.225, .251] |
| omni-inv-kin2 | .442 | .677 | +.235 [.223, .248] |
| fwd_ll | .413 | .672 | +.259 [.246, .272] |
| kin2 | .404 | .656 | +.251 [.239, .264] |

Over all 2,215 queries, omni-kin2 goes from .428 to .659, kin2 from .386 to .628 and fwd_readout from .460 to .685.
Queries with an unknown truth (642) gain .19 to .22, but a known-only pool flatters such a truth.

What it shows:
- **omni is diluted as much as every other spectral score.** Unknown rivals cost each score .24 to .26 on known
  truths. omni loses no less than fwd_readout and only slightly less than kin2. Its evidence reading does not tell a
  generated isomer from a catalogued one, and nothing in a spectrum should.
- **The order of the scores holds in both pools.** omni-kin2 minus kin2 is +.038 on all rows and +.025 on known rows;
  omni-kin2 minus fwd_readout is -.031 and -.031. Earlier omni2 W1 comparisons stand as comparisons on identical
  rows, but their absolute values are all-rows values.
- **Design.** omni reaches serve only through stage 2, beside non-spectral features. Its standalone W1 RR is a
  measure of evidence reading, not of a served ranking. From here, omni2 reads give the known-rows and all-rows
  numbers separately. This read does not test whether stage 2 sees provenance in the S2o hook.

