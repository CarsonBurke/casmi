---
date: 2026-12-12
line: discovery
arm: series-placement
status: completed
result: "41991 exact position direction W1 .688, H1 .453, NP500 .651. General placement .25 head swap −.02024, −.02435 and −.02291. Gap-matched concordance W1 .505 NP500 .503."
topics: generation, catalogue-prior, dev-panels, np-chemistry
code: scripts/discovery/series_placement*.py
scratch: data/tmp/discovery_series_20261212/
---

## 2026-12-12: series-placement (discovery)

Search for bio-position and substituent placement found [41604–06](2026-12-12_discovery_bio-position.md). Exact branch position oracle +.00766 W1, +.00519 H1 and +.02291 NP500, zero prior rescues and 1/0/2 spoils. Independent public neighbours are weak at assigning which site is decorated. [41949–52](2026-12-12_discovery_series-site.md) degree pressure hurts. Test an actual conditional location law on [41540](2026-12-12_discovery_head-contest.md) same-formula same-source matched contests.

Every legal cut exposes an occupied site on the core. For each of the 23 common non-H tokens and H, count observed attachments by rooted local graph context of radius one, two and three. Estimate competing B vs H decoration log odds from a hierarchical beta-binomial rule. For a new drawing remove the proposed substituent and cap with H. Compare the occupied site to all accessible H positions on the exact same residual scaffold with the same root element under the same attachment. Normalize against uniform sites. Also compare directly when both candidates share the same capped scaffold and substituent. No full molecule or specific owner supplied. Score only from other public molecules using removal by whole elemental formula hash fold. A drawing and all same-formula isomers always share a fold. Keep donor exclusions from 41912 and only previous 41540 head lists. No fitting on query outcomes.

Expect direction .59 on hard exact location comparisons, .53 across general same-formula rivals. Swap top only if calibrated incumbent log-score gap is overcome by .25 times the log conditional prior difference. Diagnostics .5, 1 and direct same-scaffold contrast. Report losses to correct heads and opportunities in both formula and source fixed head contests and measure listed-only separately. Transfer to H1/NP500 on identical settings, preserve simultaneous uncertainty and no promotion absent concordance. Alternative-site counts over sites, candidate votes collapse equivalent cuts.

Index 2 threads CPUjob 6 GiB 94s .018 CPU-h 3.3 GiB RSS 1.9 anonymous, floor .004 CPU-h and 1 GiB for 15.9M cut contexts and sorted 64-bit context runs. Score 2 threads CPUjob 5 GiB 89s .015 CPU-h 2.5 GiB RSS 1.6 anonymous versus .003 CPU-h .8 GiB for 22500 frozen positions and alternative probes. Grade 2 threads 4 GiB 58s .007 CPU-h 1.8 GiB RSS 1.1 anonymous versus .002 CPU-h .6 GiB for signed controls and paired bootstrap. No GPU.
### 2026-12-12 results

41984 [rates](../../data/tmp/discovery_series_20261212/placement.json) 13179425 public site events. Distinct local environment × token × formula-fold keys at radii 1/2/3 were 66580/985491/3146910. Use the fixed 41943 public dictionary of the 24 most frequent substituents including H. Remove all exposures in the recipient's additive 32-way formula hash bin for every rate, including the marginal B/H base odds. This holds out all same-composition molecules even across positional alternatives, not a full family embargo. The token vocabulary is public and held fixed. For each radius smooth the new proportion toward the previous with 16 effective trials. Products use log of occupied-site odds relative to mean odds among accessible sites of that element on the identical capped core. Include one vote per distinct decomposition. Shared-core comparisons use the largest common core, suppress unrelated decompositions and use 64-bit digest matching. 5.83 CPU-s, 2.40 GiB RSS and 1.49 anonymous.

41988 [prefix evidence](../../data/tmp/discovery_series_20261212/placement_score.json) 15.31 CPU-s, 1.71 GiB RSS and 1.20 anonymous. 41991 [paired](../../data/tmp/discovery_series_20261212/placement_grade.json) validated v13 slots against the original 41540 heads. .22 scope CPU-s 4.63 process CPU-s 1.04 GiB RSS .58 anonymous. Direction gives ties half credit and averages within then across owners, with eligible correct head or a true challenger. Joint simultaneous family intervals for the tested decision arms per panel.

| exposed | exact pairs, misses | exact direction | general pairs, misses | direction | gap matched | general .25 saved / spoiled | RR and simultaneous band |
|---|---|---|---|---|---|---|---|
| W1 | 504,10 | .688 | 3113,86 | .629 | .505 | 7 / 27 | −.02024 [−.03504,−.00544] |
| H1 | 22,6 | .453 | 275,35 | .584 | .627 | 0 / 6 | −.02435 [−.04900,+.00030] |
| NP500 | 128,12 | .651 | 1296,61 | .541 | .503 | 2 / 19 | −.02291 [−.03822,−.00760] |

The primary exact .25 treatment caused no head changes. Exact .5 saved 0/1/0 heads and spoiled 5/0/3. Restricting general .25 to listed positions still lost −.02014, −.02435 and −.02291. The low exact opportunities (.00568/.02684/.01677) refer to these 24 public tokens and the particular rooted position match, not all positional isomers. Counts are strongest marginally where the incumbent already aligns. No promotion.

### 2026-12-12 fixture verification

42002 `tests/test_series_site.py`, all six passed. Includes same-composition hydrogen redistribution, a high-bit context key with explicit exclusion of first/interior/last folds, agreement between a capped substrate vacancy and the occupied root neighbourhood, and repeated-measurement gating. .64 GiB anonymous.
